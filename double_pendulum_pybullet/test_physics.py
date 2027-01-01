
import unittest
import numpy as np
from pendulum_env import DoublePendulumEnv
from pendulum_physics import derivative, advance, UP, DT, TAU_MAX, energy, DAMPING, wrap

class Physics(unittest.TestCase):
    def test_energy_identity(self):
        rng=np.random.default_rng(42)
        for _ in range(30):
            x=rng.uniform(-2,2,4);tau=rng.uniform(-4,4);d=derivative(x,tau);h=1e-6
            numeric=(energy(x+h*d)-energy(x-h*d))/(2*h)
            np.testing.assert_allclose(numeric,tau*x[3]-DAMPING[1]*x[3]**2,atol=1e-7)

    def test_urdf_inertia(self):
        env=DoublePendulumEnv()
        try:
            for j in (0,1):
                d=env.p.getDynamicsInfo(env.body,j,physicsClientId=env.client)
                self.assertAlmostEqual(d[0],.5)
                self.assertAlmostEqual(d[2][1],.0419791666667)
        finally:env.close()

    def test_bullet_equilibrium(self):
        env=DoublePendulumEnv()
        try:
            env.reset(options={"state": UP})
            for _ in range(10): env.step([0])
            np.testing.assert_allclose(env.state,UP,atol=1e-8)
        finally: env.close()

    def test_bullet_saturation_and_seed(self):
        env=DoublePendulumEnv()
        try:
            obs,_=env.reset(seed=42)
            _,_,_,_,info=env.step([10])
            self.assertEqual(info["torque"],TAU_MAX)
            x=env.state.copy()
            obs2,_=env.reset(seed=42)
            _,_,_,_,info=env.step([1])
            np.testing.assert_array_equal(obs,obs2)
            np.testing.assert_allclose(env.state,x,atol=1e-12)
        finally:env.close()

    def test_clients_independent(self):
        e1=DoublePendulumEnv();e2=DoublePendulumEnv()
        try:
            e1.reset(seed=42);e2.reset(seed=43)
            old=e2.state.copy()
            e1.step([1])
            np.testing.assert_allclose(e2._read_state(),old)
        finally:e1.close();e2.close()

    def test_bullet_vs_rk4(self):
        env=DoublePendulumEnv(task="swingup")
        try:
            rng=np.random.default_rng(42)
            dif=[]
            for _ in range(30):
                x=rng.uniform(-.7,.7,4);a=rng.uniform(-1,1)
                env.reset(options={"state":x})
                env.step([a])
                d=env.state-advance(x,TAU_MAX*a);d[:2]=wrap(d[:2])
                dif.append(d)
            err=np.max(np.abs(dif),axis=0)
            print("Max one-step Bullet vs RK4 difference:",err)
            self.assertLess(max(err[:2]),.02)
            self.assertLess(max(err[2:]),.08)
        finally:env.close()

if __name__=="__main__":unittest.main()
