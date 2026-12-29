
import argparse
import math

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from pendulum_env import DoublePendulumEnv

STAGES = {
    "s1": dict(init_center=math.pi, init_range=0.17, w_energy=0.5, fall_limit=0.6),
    "s2": dict(init_center=math.pi, init_range=0.52, w_energy=0.5, fall_limit=1.0),
    "s3": dict(init_center=math.pi, init_range=1.57, w_energy=0.5, fall_limit=None),
    "s3b": dict(init_center=math.pi, init_range=3.0,  w_energy=0.5, fall_limit=None),
    "s4": dict(init_center=0.0,     init_range=0.20, w_energy=0.5, fall_limit=None),
}


def train(stage, prev, steps):
    vec_env = make_vec_env(
        DoublePendulumEnv, n_envs=4, seed=42,
        env_kwargs=STAGES[stage],
    )

    if prev:
        print(f"стадия {stage}: продолжаю с {prev}")
        model = PPO.load(prev, env=vec_env)
    else:
        print(f"стадия {stage}: новая модель")
        model = PPO(
            "MlpPolicy", vec_env,
            learning_rate=3e-4, n_steps=2048, batch_size=64,
            n_epochs=10, gamma=0.995, gae_lambda=0.95, clip_range=0.2,
            verbose=1, tensorboard_log="./ppo_pendulum_tensorboard/",
            seed=42, device="cpu",
        )

    try:
        model.learn(total_timesteps=steps, reset_num_timesteps=(prev is None))
    except KeyboardInterrupt:
        print("прервано пользователем")
    finally:
        model.save(f"ppo_{stage}")
        vec_env.close()
        print(f"сохранено: ppo_{stage}.zip")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="s1", choices=list(STAGES))
    ap.add_argument("--prev", default=None, help="имя модели предыдущей стадии")
    ap.add_argument("--steps", type=int, default=300_000)
    args = ap.parse_args()
    train(args.stage, args.prev, args.steps)