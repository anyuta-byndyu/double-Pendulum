import argparse
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from pendulum_env import DoublePendulumEnv, observe, initial_states
from rollouts import rollout

def trial(model, task, difficulty, seed=888, n=16):
    starts = initial_states(
        np.random.default_rng(seed),n,task,
        -0.05 if task == "swingup" and difficulty <= 0
        else difficulty)

    if task == "swingup" and difficulty <= 0:
        starts[0] = 0.0

    def policy(x):
        return model.predict(
            observe(x, task),
            deterministic=True
        )[0][:, 0]

    stats, _ = rollout(
        policy,
        starts,
        task,
        seconds=10 if task == "balance" else 30)

    if task == "balance":
        score = (
            stats["success_5s"],
            stats["survival"],
            stats["mean_longest_hold_s"],
            -stats["mean_rms_angle_deg"])
    else:
        score = (
            stats["success_5s"],
            stats["mean_longest_hold_s"],
            -stats["mean_min_capture_error"],
            stats["mean_max_tip_height_m"])

    return score, stats

class Best(BaseCallback):
    def __init__(self,path,task,difficulty,interval=16384,n=16):
        super().__init__()
        self.path=path
        self.task=task
        self.difficulty=difficulty
        self.interval=interval
        self.n=n
        self.next=interval
        self.best=None

    def check(self):
        score,stats=trial(self.model,self.task,self.difficulty,n=self.n)
        print("validation",self.num_timesteps,stats,flush=True)
        if self.best is None or score>self.best:
            self.best=score
            self.model.save(self.path)
        self.next=self.num_timesteps+self.interval

    def _on_rollout_start(self):
        if self.num_timesteps>=self.next:
            self.check()

    def _on_step(self):
        return True

    def _on_training_end(self):
        if self.num_timesteps > 0:
            self.check()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=["balance","swingup"],default="balance")
    p.add_argument("--difficulty",type=float,default=.25)
    p.add_argument("--steps",type=int,default=131072)
    p.add_argument("--envs",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",default="ppo_bullet")
    p.add_argument("--prev",help="Continue a saved policy, including PPO trained in RK4")
    p.add_argument("--search-weights",help="Initialize with a saved simulation-search .npy (not pure PPO)")
    p.add_argument("--validation-episodes",type=int,default=16)
    p.add_argument("--validation-interval",type=int,default=16384)
    a=p.parse_args()
    if a.envs<1 or a.steps<1 or a.validation_episodes<1 or a.validation_interval<1:
        p.error("Positive envs, steps and validation parameters required")
    if a.task=="balance" and a.difficulty<=0: p.error("Positive balance difficulty required")
    if a.prev and a.search_weights: p.error("Choose --prev or --search-weights, not both")
    if a.search_weights and a.task!="balance": p.error("Search weights only support balance")
    torch.set_num_threads(1)
    env=make_vec_env(DoublePendulumEnv,n_envs=a.envs,seed=a.seed,
                     env_kwargs=dict(task=a.task,difficulty=a.difficulty))
    try:
        if a.prev:
            model=PPO.load(a.prev,env=env,device="cpu",seed=a.seed,
                           learning_rate=1e-4 if a.task=="balance" else 3e-4)
        else:
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=3e-4,
                n_steps=512,
                batch_size=256,
                n_epochs=10,
                gamma=0.995 if a.task == "balance" else 0.999,
                gae_lambda=0.98,
                clip_range=0.2,
                ent_coef=0.0,
                seed=a.seed,
                device="cpu",
                verbose=1,
                policy_kwargs=dict(
                    net_arch=dict(
                        pi=[] if a.search_weights else [64, 64],
                        vf=[64, 64]
                    ),
                    log_std_init=-1.5 if a.task == "balance" else -0.5
                )
            )
            if a.search_weights:
                w=np.load(a.search_weights)
                if w.shape!=(4,) or not np.isfinite(w).all(): raise ValueError("Invalid weights")
                with torch.no_grad():
                    model.policy.action_net.weight.copy_(torch.tensor(w[None,:],dtype=torch.float32))
                    model.policy.action_net.bias.zero_()
                    model.policy.log_std.fill_(-3.5)
        initial_score, initial_stats = trial(model, a.task, a.difficulty, n=a.validation_episodes)
        print("initial validation", initial_stats, flush=True)
        Path(a.out+".json").write_text(json.dumps({**vars(a),"backend":"pybullet"},indent=2))
        cb=Best(a.out+"_best",a.task,a.difficulty,a.validation_interval,a.validation_episodes)
        cb.best = initial_score
        model.save(a.out + "_best")
        try:
            model.learn(total_timesteps=a.steps,callback=cb,reset_num_timesteps=True)
        finally:
            model.save(a.out+"_last")
    finally:
        env.close()

if __name__=="__main__":
    main()
