import pybullet as p
import pybullet_data
import math
import numpy as np


dt=1.0/240.0
joints=[0,1]
m1 = m2 = 0.5
L1 = L2 = 1.0
lc1 = lc2 = 0.5
I1 = I2 = 0.0419792
g = 9.81
tau_max=30.0

def build_world():
    p.connect(p.DIRECT)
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

def read_state(pendulum_id):
    s = p.getJointStates(pendulum_id, joints)
    q   = [s[0][0], s[1][0]]
    dq  = [s[0][1], s[1][1]]    
    return q, dq
def reset_state(pendulum_id,q,dq):
    for j, q in zip(joints, q0):
            p.resetJointState(pendulum_id, j, targetValue=q, targetVelocity=0.0)



