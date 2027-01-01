from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pendulum_physics import (error, SCALE, UP, wrap, energy, E_UP, balanced,
                              G, DT, SUBSTEPS, DAMPING, TAU_MAX)

def observe(x, task):
    e = error(x)
    if task == "balance":
        return (e/SCALE).astype(np.float32)
    return np.stack((np.sin(e[...,0]), np.cos(e[...,0]), np.sin(e[...,1]), np.cos(e[...,1]), e[...,2]/8, e[...,3]/8), axis=-1).astype(np.float32)

def initial_states(rng, n, task, difficulty):
    if task == "balance":
        return UP + rng.uniform(-1,1,(n,4))*SCALE*difficulty
    x = np.zeros((n,4))
    if difficulty <=0:
        spread=abs(difficulty)
        x[:,:2]=rng.uniform(-spread,spread,(n,2))
    else:
        x[:,0] = rng.uniform(-difficulty,difficulty,n)+np.pi
        x[:,1] = rng.uniform(-min(difficulty,.5),min(difficulty,.5),n)
    return x

def reward_done(x, a, task):
    e = error(x)
    e1, e2 = e[..., 0], wrap(e[..., 0] + e[..., 1])
    w1, w2 = e[..., 2], e[..., 2] + e[..., 3]

    if task == "balance":
        reward = 1 - 0.5*(np.abs(e1)/0.35 + np.abs(e2)/0.55) - 0.2*(np.abs(w1) + np.abs(w2)) - 0.002*a**2
        done = (np.abs(e1) > 0.35) | (np.abs(e2) > 0.55)
        reward = np.where(done, -10.0, reward)
    else:
        pose = 1 - (np.abs(e1) + np.abs(e2)) / (2 * np.pi)
        energy_error = np.abs(energy(x) / E_UP - 1)
        near = (1 + np.cos(e1)) * (1 + np.cos(e2)) / 4
        reward = 2 * pose - 0.5 * energy_error - 0.2 * near * (np.abs(w1) + np.abs(w2)) - 0.002 * a ** 2 + 2 * balanced(x)
        done = np.zeros_like(reward, dtype=bool)

    invalid = ~np.isfinite(x).all(axis=-1)
    return np.where(invalid, -20.0, reward), done | invalid

class DoublePendulumEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, task="balance", difficulty=.25, seconds=None,
                 render_mode=None):
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")
        if task not in ("balance", "swingup"):
            raise ValueError("Unknown task")
        import pybullet as p
        import pybullet_data
        self.p = p
        self.task = task
        self.difficulty = difficulty
        self.render_mode = render_mode
        self.max_steps = round((seconds if seconds is not None else
                                (10 if task == "balance" else 30))/DT)
        self.action_space = spaces.Box(-1, 1, (1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (4 if task == "balance" else 6,), dtype=np.float32)
        self.client = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Cannot connect to PyBullet")
        try:
            p.resetSimulation(physicsClientId=self.client)
            p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
            p.setRealTimeSimulation(0, physicsClientId=self.client)
            p.setGravity(0, 0, -G, physicsClientId=self.client)
            p.setTimeStep(DT/SUBSTEPS, physicsClientId=self.client)
            p.setPhysicsEngineParameter(numSolverIterations=100, physicsClientId=self.client)
            p.loadURDF("plane.urdf", physicsClientId=self.client)
            self.body = p.loadURDF(
                str(Path(__file__).with_name("double_pendulum.urdf")),
                [0, 0, 2.2], useFixedBase=True,
                flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=self.client)
            for j in (0, 1):
                p.changeDynamics(self.body, j, linearDamping=0, angularDamping=0,
                                 jointDamping=float(DAMPING[j]), maxJointVelocity=1000,
                                 physicsClientId=self.client)
            self._disable_motors()
            if render_mode == "human":
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
                p.resetDebugVisualizerCamera(cameraDistance=5.8, cameraYaw=0,
                    cameraPitch=-5, cameraTargetPosition=[0, 0, 2.2], physicsClientId=self.client)
            self.state = self._read_state()
            self.n = 0
        except BaseException:
            self.close()
            raise

    def _disable_motors(self):
        self.p.setJointMotorControlArray(self.body, [0, 1],
            self.p.VELOCITY_CONTROL, targetVelocities=[0, 0], forces=[0, 0],
            physicsClientId=self.client)

    def _read_state(self):
        s = self.p.getJointStates(self.body, [0, 1], physicsClientId=self.client)
        return np.array([s[0][0], s[1][0], s[0][1], s[1][1]], dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.n = 0
        x = (np.array(options["state"], dtype=float) if options and "state" in options
             else initial_states(self.np_random, 1, self.task, self.difficulty)[0])
        if x.shape != (4,) or not np.isfinite(x).all():
            raise ValueError("Invalid initial state")
        self._disable_motors()
        for j in (0, 1):
            self.p.resetJointState(self.body, j, float(x[j]), float(x[j+2]),
                                   physicsClientId=self.client)
        self.state = self._read_state()
        return observe(self.state, self.task), {"state": self.state.copy()}

    def step(self, action):
        a = float(np.clip(np.asarray(action).reshape(1)[0], -1, 1))
        if not np.isfinite(a):
            raise ValueError("Non-finite action")
        self.n += 1
        tau = TAU_MAX*a
        for _ in range(SUBSTEPS):
            self.p.setJointMotorControlArray(self.body, [0, 1],
                self.p.TORQUE_CONTROL, forces=[0.0, tau], physicsClientId=self.client)
            self.p.stepSimulation(physicsClientId=self.client)
        self.state = self._read_state()
        r, d = reward_done(self.state, a, self.task)
        return (observe(self.state, self.task), float(r), bool(d),
                bool(self.n >= self.max_steps and not d),
                {"state": self.state.copy(), "torque": tau,
                 "balanced": bool(balanced(self.state))})

    def render(self):
        return None

    def close(self):
        if getattr(self, "client", None) is not None:
            if self.p.isConnected(self.client):
                self.p.disconnect(self.client)
            self.client = None
