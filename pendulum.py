import pybullet as p
import time
import pybullet_data
import math
import scipy.linalg
import numpy as np

dt=1.0/240.0
joints=[0,1]
m1 = m2 = 0.5
L1 = L2 = 1.0
lc1 = lc2 = 0.5
I1 = I2 = 0.0419792
g = 9.81
tau_max=4.0
dq_limit=12.0
dq_clip=12.0
def build_world():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(dt)
    p.loadURDF("plane.urdf")
    pendulum_id=p.loadURDF('double_pendulum.urdf',[0,0,2.2],useFixedBase=True,flags=p.URDF_USE_INERTIA_FROM_FILE)

    for j in joints:
        p.setJointMotorControl2(pendulum_id, j, p.VELOCITY_CONTROL, force=0.0)
        p.changeDynamics(pendulum_id, j, linearDamping=0.0, angularDamping=0.0, jointDamping=0.0)
    return pendulum_id

E_des = 2 * m1 * g * lc1 + 2 * m2 * g * (L1 + lc2)
def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi

def UprightState():
    return [math.pi, 0.0]

def compute_energy(q, dq):
    q1, q2 = q
    dq1, dq2 = dq
    c2 = math.cos(q2)
    M11 = I1 + I2 + m1 * lc1**2 + m2 * (L1**2 + lc2**2 + 2 * L1 * lc2 * c2)
    M12 = I2 + m2 * (lc2**2 + L1 * lc2 * c2)
    M22 = I2 + m2 * lc2**2
    M = np.array([[M11, M12], [M12, M22]])
    dq_vec = np.array([dq1, dq2])
    T = 0.5 * dq_vec @ M @ dq_vec
    V = m1 * g * lc1 * (1 - math.cos(q1)) + m2 * g * (L1 * (1 - math.cos(q1)) + lc2 * (1 - math.cos(q1 + q2)))
    return T + V


def compute_lqr_gain():
    M_up = np.array([
        [I1 + I2 + m1*lc1**2 + m2*(L1 + lc2)**2, I2 + m2*(lc2**2 + L1*lc2)],
        [I2 + m2*(lc2**2 + L1*lc2),              I2 + m2*lc2**2]])
    dG_dq = -g * np.array([
        [m1*lc1 + m2*(L1 + lc2), m2*lc2],
        [m2*lc2,                 m2*lc2]])
    M_inv = np.linalg.inv(M_up)

    A = np.block([
        [np.zeros((2, 2)), np.eye(2)],
        [-M_inv @ dG_dq,   np.zeros((2, 2))]])
    B = np.vstack([np.zeros((2, 2)), M_inv])

    Q = np.diag([20.0, 20.0, 2.0, 2.0])
    R = np.diag([0.1, 0.1])
    P = scipy.linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K
    
K_lqr = compute_lqr_gain()

def swingup_lqr_controller(q, dq, ke=1.5, kd_align=2.0):
    err_q1 = wrap_angle(q[0] - np.pi)
    err_q2 = wrap_angle(q[1])
    x_err = np.array([err_q1, err_q2, dq[0], dq[1]])
    if abs(err_q1) < 0.35 and abs(err_q2) < 0.35 and np.linalg.norm(dq) < 3.0:
        return (-K_lqr @ x_err).tolist()
    E = compute_energy(q, dq)
    E_err = E_des - E
    vel_1 = dq[0] if (abs(dq[0]) > 1e-3 or abs(err_q1) < np.pi - 1e-3) else 0.1
    tau1 = ke * E_err * vel_1
    tau2 = ke * E_err * dq[1] - kd_align * wrap_angle(q[1]) - 0.5 * dq[1]
    return [tau1, tau2]

def apply_torques(pendulum_id, tau):
    cmd = [max(-tau_max, min(tau_max, float(t))) for t in tau]
    p.setJointMotorControlArray(
        bodyIndex=pendulum_id,
        jointIndices=joints,
        controlMode=p.TORQUE_CONTROL,
        forces=cmd,)  
    return cmd

def read_state(pendulum_id):
    s = p.getJointStates(pendulum_id, joints)
    q   = [s[0][0], s[1][0]]
    dq  = [s[0][1], s[1][1]]    
    return q, dq


def run_test(pendulum_id, name, initial_positions, n_steps=2400, print_every=60, nudge=0.03):
    apply_torques(pendulum_id, [0.0, 0.0])
    q0 = list(initial_positions)
    q0[0] += nudge
    for j, q in zip(joints, q0):
        p.resetJointState(pendulum_id, j, targetValue=q, targetVelocity=0.0)

    print(f"\n{name} | q0={q0} | {n_steps * dt:.1f} s")
    print("     t        q1        q2       dq1       dq2         E  tau1_cmd  tau2_cmd")

    hist = {"q": [], "dq": [], "tau": [], "E": []}

    for step in range(n_steps):
        q, dq = read_state(pendulum_id)
        tau = swingup_lqr_controller(q, dq)
        cmd = apply_torques(pendulum_id, tau)
        p.stepSimulation()
        time.sleep(dt)

        q_after, dq_after = read_state(pendulum_id)
        E_after = compute_energy(q_after, dq_after)

        hist["q"].append(q_after)
        hist["dq"].append(dq_after)
        hist["tau"].append(cmd)
        hist["E"].append(E_after)

        if step % print_every == 0:
            # Fix 4: Print actual float cmd[0] and cmd[1] instead of string 'tau1_cmd'
            print(f"{step * dt:6.2f} {q_after[0]:+.3e} {q_after[1]:+.3e} "
                  f"{dq_after[0]:+.3e} {dq_after[1]:+.3e} {E_after:+.3e} "
                  f"{cmd[0]:+.3e} {cmd[1]:+.3e}")
    return hist


pendulum_id=build_world()
run_test(pendulum_id, "Swing-Up + LQR", initial_positions=[0.0, 0.0], n_steps=2400, nudge=0.05)

while p.isConnected():
    q, dq = read_state(pendulum_id)
    tau = swingup_lqr_controller(q, dq)
    apply_torques(pendulum_id, tau)
    p.stepSimulation()
    time.sleep(dt)

if __name__ == "__main__":
    pendulum_id = build_world()
   