"""Оценка политики: метрики по стадии или на целевой задаче."""
import argparse
import math
import time

import numpy as np
from stable_baselines3 import PPO

from pendulum_env import DoublePendulumEnv
from train_ppo import STAGES

UPRIGHT_TH = 1.85
TARGET_KWARGS = dict(init_center=0.0, init_range=0.2, w_energy=0.5, fall_limit=None)


def main(stage, on_stage, visual, n_ep):
    model_path = f"ppo_{stage}"
    env_kwargs = STAGES[stage] if on_stage else TARGET_KWARGS
    protocol = f"стадия {stage}" if on_stage else "ЦЕЛЕВАЯ (снизу)"
    print(f"модель: {model_path} | протокол: {protocol} | эпизодов: {n_ep}")
    print(f"начальное распределение: {env_kwargs}\n")

    model = PPO.load(model_path)
    env = DoublePendulumEnv(render_mode="human" if visual else None, **env_kwargs)
    dt_env = env.frame_skip * env.dt
    ep_stats = []

    for ep in range(n_ep):
        obs, _ = env.reset(seed=1000 + ep)
        heights, taus, rewards = [], [], []
        first_up = None
        max_dq1 = max_dq2 = max_tau = 0.0
        q1 = 0.0

        for step in range(env.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            q, dq = env._read_state()
            q1, q2 = float(q[0]), float(q[1])
            dq1, dq2 = float(dq[0]), float(dq[1])
            tip_height = -math.cos(q1) - math.cos(q1 + q2)
            tau = float(action[0]) * env.tau_max

            max_dq1 = max(max_dq1, abs(dq1))
            max_dq2 = max(max_dq2, abs(dq2))
            max_tau = max(max_tau, abs(tau))

            heights.append(tip_height)
            taus.append(abs(tau))
            rewards.append(reward)

            if first_up is None and tip_height > UPRIGHT_TH:
                first_up = step

            if ep == 0 and step % 30 == 0:
                print(f"{step*dt_env:5.2f}  {q1:+.3f}  {q2:+.3f}  {tip_height:+.3f}  {tau:+.2f}")

            if visual:
                time.sleep(dt_env)

            if terminated or truncated:
                break

        h = np.array(heights)
        tail = h[int(len(h) * 2 / 3):]
        ep_stats.append({
            "max_h": float(h.max()),
            "frac_up": float((h > UPRIGHT_TH).mean()),
            "t_up": first_up * dt_env if first_up is not None else None,
            "tail_h": float(tail.mean()),
            "effort": float(np.sum(taus) * dt_env),
            "reward": float(np.sum(rewards)),
            "outcome": "term" if terminated else "trunc",
            "max_dq1": max_dq1, "max_dq2": max_dq2, "max_tau": max_tau,
            "final_q1": q1, "n_steps": len(heights),
        })

    env.close()

    print(f"\n=== {model_path} | {protocol} | {n_ep} эпизодов ===")
    for key in ["max_h", "frac_up", "tail_h", "effort", "reward"]:
        v = [d[key] for d in ep_stats]
        print(f"{key:9s} mean={np.mean(v):8.3f}  min={np.min(v):8.3f}  max={np.max(v):8.3f}")
    for key in ["max_dq1", "max_dq2", "max_tau"]:
        v = [d[key] for d in ep_stats]
        print(f"{key:9s} mean={np.mean(v):8.2f}  max={np.max(v):8.2f}")

    finals = [d["final_q1"] for d in ep_stats]
    print(f"final_q1  mean={np.mean(finals):+.2f}  (цель ≈ {math.pi:+.2f})")

    ups = [d["t_up"] for d in ep_stats if d["t_up"] is not None]
    print(f"достигли верха: {len(ups)}/{n_ep}")
    if ups:
        print(f"время до верха: mean={np.mean(ups):.2f}s  min={np.min(ups):.2f}s  max={np.max(ups):.2f}s")

    print("исходы:", {o: sum(d["outcome"] == o for d in ep_stats) for o in ("term", "trunc")})
    print("длина эпизодов:", np.mean([d["n_steps"] for d in ep_stats]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="s1", choices=list(STAGES))
    ap.add_argument("--target", action="store_true", help="оценка на целевой задаче снизу")
    ap.add_argument("--visual", action="store_true")
    ap.add_argument("--ep", type=int, default=None)
    a = ap.parse_args()
    n_ep = a.ep if a.ep else (2 if a.visual else 20)
    main(a.stage, not a.target, a.visual, n_ep)