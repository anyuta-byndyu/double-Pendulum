"""Evaluate and visualize the same Bullet physics with PPO or LQR."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from pendulum_physics import DT, TAU_MAX, lqr_action
from pendulum_env import DoublePendulumEnv, observe, initial_states
from rollouts import rollout

def show(policy, name, start, task, seconds):
    env=DoublePendulumEnv(task=task,seconds=seconds,render_mode="human")
    print("GUI:",name,flush=True)
    try:
        env.reset(options={"state":start})
        deadline=time.perf_counter()
        for _ in range(round(seconds/DT)):
            if not env.p.isConnected(env.client): break
            a=np.asarray(policy(env.state[None,:])).reshape(-1)[0]
            _,_,term,trunc,info=env.step([a])
            deadline+=DT
            time.sleep(max(0,deadline-time.perf_counter()))
            if term:
                print("GUI: lost balance",flush=True)
                break
            if trunc: break
    finally:
        env.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",nargs="+",default=["ppo_analytic.zip"])
    p.add_argument("--controller",choices=["ppo","lqr","both"],default="ppo")
    p.add_argument("--task",choices=["balance","swingup"],default="balance")
    p.add_argument("--difficulty",type=float,default=.25)
    p.add_argument("--episodes",type=int,default=128)
    p.add_argument("--seed",type=int,default=20261230)
    p.add_argument("--seconds",type=float,default=10)
    p.add_argument("--out",default="bullet_evaluation")
    p.add_argument("--visual",action="store_true",help="Run physical PyBullet GUI, not replay")
    p.add_argument("--bottom",action="store_true")
    p.add_argument("--search-baseline",action="store_true")
    a=p.parse_args()
    if a.episodes<1 or a.seconds<5: p.error("Need positive episodes and at least 5 seconds")
    if a.task=="balance" and a.difficulty<=0: p.error("Positive balance difficulty required")
    if a.task=="swingup" and a.controller!="ppo": p.error("Local LQR does not swing up")
    if a.bottom and a.task!="swingup": p.error("--bottom needs --task swingup")
    import torch
    torch.set_num_threads(1)
    rng=np.random.default_rng(a.seed)
    starts=initial_states(rng,a.episodes,a.task,-.05 if a.bottom else a.difficulty)
    policies={}
    if a.controller in ("lqr","both"):
        policies["LQR"]=lqr_action
    if a.search_baseline:
        if a.task!="balance": p.error("Search baseline only supports balance")
        w=np.load("search_weights.npy")
        policies["Search_init"]=lambda x: np.clip(observe(x,"balance")@w,-1,1)
    if a.controller in ("ppo","both"):
        for path in a.model:
            model=PPO.load(path,device="cpu")
            policies[Path(path).stem]=lambda x,m=model: m.predict(observe(x,a.task),deterministic=True)[0][:,0]
    results={}
    for name,policy in policies.items():
        stats,tr=rollout(policy,starts,a.task,a.seconds)
        results[name]=stats
        print(name,json.dumps(stats,ensure_ascii=False),flush=True)
        np.savetxt(a.out+"_"+name+".csv",tr,delimiter=",",comments="",
                   header="t,err_q1,err_q2,dq1,dq2,tau,not_failed")
    Path(a.out+".json").write_text(json.dumps({**vars(a),"backend":"pybullet","results":results},indent=2))
    if a.visual:
        for name,policy in policies.items():
            show(policy,name,starts[0],a.task,a.seconds)

if __name__=="__main__":
    main()
