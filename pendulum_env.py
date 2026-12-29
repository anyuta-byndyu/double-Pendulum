import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class DoublePendulumEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None, urdf_path=None,
                 init_center=0.0, init_range=0.2,
                 w_energy=0.0, fall_limit=None):
        super().__init__()
        assert render_mode in (None, "human", "rgb_array"), render_mode
        self.render_mode = render_mode

        self.dt = 1.0 / 240.0
        self.frame_skip = 4
        self.tau_max = 4.0
        self.max_steps = 600
        self.dq_clip = 12.0
        self.dq_limit = 12.0
        self.joints = [0, 1]
        self.step_count = 0
        self.upright_steps = 0

        self.init_center = float(init_center)   
        self.init_range = float(init_range)   
        self.fall_limit = fall_limit            


        self.m1, self.m2 = 0.5, 0.5
        self.L1 = 1.0
        self.lc1, self.lc2 = 0.5, 0.5
        self.I1, self.I2 = 0.0419792, 0.0419792
        self.g = 9.81
        self.pe_offset = self.g * (self.m1 * self.lc1 + self.m2 * self.L1
                                   + self.m2 * self.lc2)
        self.E_des = 2.0 * self.pe_offset       # ≈ 19.62 Дж

        # --- веса награды ---
        self.w_energy = float(w_energy)
        self.NEAR_UPRIGHT = 1.93                # ±15° оба звена
        self.W_NEAR, self.W_FAR = 0.02, 1e-4
        self.UPRIGHT_TH = 1.85
        self.HOLD_START, self.HOLD_SCALE = 30, 0.05

        if urdf_path is None:
            urdf_path = Path(__file__).resolve().parent / "double_pendulum.urdf"
        self.urdf_path = str(urdf_path)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 1.0, self.dq_clip, self.dq_clip], dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        mode = p.GUI if self.render_mode == "human" else p.DIRECT
        self.client = p.connect(mode)
        p.resetSimulation(physicsClientId=self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(self.dt, physicsClientId=self.client)
        p.loadURDF("plane.urdf", physicsClientId=self.client)
        self.pendulum_id = p.loadURDF(
            self.urdf_path, [0, 0, 2.2], useFixedBase=True,
            flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=self.client,
        )
        self._configure_joints()



    def _configure_joints(self):
        for j in self.joints:
            p.changeDynamics(self.pendulum_id, j, linearDamping=0.0,
                             angularDamping=0.0, jointDamping=0.0,
                             physicsClientId=self.client)
        for j in self.joints:
            p.setJointMotorControl2(self.pendulum_id, j, p.VELOCITY_CONTROL,
                                    force=0.0, physicsClientId=self.client)

    def _read_state(self):
        s = p.getJointStates(self.pendulum_id, self.joints, physicsClientId=self.client)
        q = np.array([s[0][0], s[1][0]], dtype=np.float64)
        dq = np.array([s[0][1], s[1][1]], dtype=np.float64)
        return q, dq

    def _energy(self, q, dq):
        q1, q2 = float(q[0]), float(q[1])
        w1 = float(dq[0])
        w2 = float(dq[0]) + float(dq[1])
        th1, th2 = q1, q1 + q2
        m1, m2, L1 = self.m1, self.m2, self.L1
        lc1, lc2, I1, I2, g = self.lc1, self.lc2, self.I1, self.I2, self.g

        v1sq = (lc1 * w1) ** 2
        v2sq = (L1 * w1) ** 2 + (lc2 * w2) ** 2 + 2 * L1 * lc2 * w1 * w2 * math.cos(q2)
        ke = 0.5 * m1 * v1sq + 0.5 * I1 * w1 ** 2 + 0.5 * m2 * v2sq + 0.5 * I2 * w2 ** 2
        pe = -g * (m1 * lc1 + m2 * L1) * math.cos(th1) - m2 * g * lc2 * math.cos(th2)
        return ke + pe + self.pe_offset

    def _make_obs(self, q, dq):
        dq_c = np.clip(dq, -self.dq_clip, self.dq_clip)
        q1, q2 = q
        return np.array([math.sin(q1), math.cos(q1),
                         math.sin(q2), math.cos(q2),
                         dq_c[0], dq_c[1]], dtype=np.float32)

    def _get_obs(self):
        q, dq = self._read_state()
        return self._make_obs(q, dq)

    def set_init_distribution(self, center, rng):
        """Для смены стадии curriculum без пересоздания env."""
        self.init_center, self.init_range = float(center), float(rng)



    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.upright_steps = 0

        q1_init = self.init_center + float(self.np_random.uniform(-self.init_range, self.init_range))
        q2_init = float(self.np_random.uniform(-self.init_range, self.init_range))

        p.resetJointState(self.pendulum_id, 0, q1_init, 0.0, physicsClientId=self.client)
        p.resetJointState(self.pendulum_id, 1, q2_init, 0.0, physicsClientId=self.client)
        self._configure_joints()
        return self._get_obs(), {}

    def step(self, action):
        a = float(np.clip(action[0], -1.0, 1.0))
        forces = [0.0, a * self.tau_max]
        self.step_count += 1

        for _ in range(self.frame_skip):
            p.setJointMotorControlArray(
                bodyIndex=self.pendulum_id, jointIndices=self.joints,
                controlMode=p.TORQUE_CONTROL, forces=forces,
                physicsClientId=self.client,
            )
            p.stepSimulation(physicsClientId=self.client)

        q, dq = self._read_state()
        obs = self._make_obs(q, dq)
        q1, q2 = float(q[0]), float(q[1])
        dq1, dq2 = float(dq[0]), float(dq[1])

        tip_height = -math.cos(q1) - math.cos(q1 + q2)
        upright_reward = (tip_height + 2.0) / 4.0

        w_vel = self.W_NEAR if tip_height > self.NEAR_UPRIGHT else self.W_FAR
        vel_penalty = w_vel * (dq1 ** 2 + dq2 ** 2)
        ctrl_penalty = 0.001 * a ** 2

        if tip_height > self.UPRIGHT_TH:
            self.upright_steps += 1
        else:
            self.upright_steps = 0
        hold_bonus = 0.0
        if self.upright_steps > self.HOLD_START:
            hold_bonus = 1.0 + (self.upright_steps - self.HOLD_START) * self.HOLD_SCALE

        energy_penalty = 0.0
        if self.w_energy > 0.0:
            E = self._energy(q, dq)
            energy_penalty = self.w_energy * abs(E - self.E_des) / self.E_des

        reward = upright_reward - vel_penalty - ctrl_penalty + hold_bonus - energy_penalty

        terminated = bool(abs(dq1) > self.dq_limit or abs(dq2) > self.dq_limit)
        if self.fall_limit is not None and abs(wrap(q1 - math.pi)) > self.fall_limit:
            terminated = True
        truncated = (not terminated) and (self.step_count >= self.max_steps)

        info = {}
        if truncated:
            info["TimeLimit.truncated"] = True
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            return None
        raise NotImplementedError("rgb_array не реализован")

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)