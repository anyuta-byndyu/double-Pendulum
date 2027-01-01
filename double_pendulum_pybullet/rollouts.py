import numpy as np
from pendulum_env import DoublePendulumEnv, observe
from pendulum_physics import DT, TAU_MAX, error, wrap

def rollout(policy, starts, task="balance", seconds=10, batch_size=8):
    n = len(starts)
    rows, trace = [], []
    for offset in range(0,n,batch_size):
        batch = starts[offset:offset+batch_size]
        envs = []
        try:
            for x in batch:
                env = DoublePendulumEnv(task=task, seconds=seconds)
                envs.append(env)
                env.reset(options={"state": x})
            size = len(envs)
            alive = np.ones(size,bool)
            failed = np.zeros(size,bool)
            streak = np.zeros(size,int)
            longest = np.zeros(size,int)
            steps = np.zeros(size,int)
            torque2 = np.zeros(size)
            angle2 = np.zeros(size)
            work = np.zeros(size)
            max_tau = np.zeros(size)
            max_h = np.full(size,-2.)
            min_capture = np.full(size, np.inf)
            for t in range(round(seconds/DT)):
                ids = np.flatnonzero(alive)
                if not len(ids): break
                x = np.stack([envs[i].state for i in ids])
                actions = np.asarray(policy(x)).reshape(-1)
                for k, i in enumerate(ids):
                    env = envs[i]
                    old = env.state.copy()
                    _, _, term, trunc, info = env.step([actions[k]])
                    q = info["state"]
                    e = error(q)
                    capture = np.sqrt(
                        (e[0] / 0.35) ** 2
                        + (wrap(e[0] + e[1]) / 0.35) ** 2
                        + (e[2] / 1.5) ** 2
                        + ((e[2] + e[3]) / 1.5) ** 2)
                    min_capture[i] = min(min_capture[i], capture)
                    tau = info["torque"]
                    steps[i] += 1
                    torque2[i] += tau*tau*DT
                    work[i] += abs(tau*wrap(q[1]-old[1]))
                    max_tau[i] = max(max_tau[i],abs(tau))
                    angle2[i] += (e[0]**2+wrap(e[0]+e[1])**2)/2
                    max_h[i] = max(max_h[i],-np.cos(q[0])-np.cos(q[0]+q[1]))
                    streak[i] = streak[i]+1 if info["balanced"] and not term else 0
                    longest[i] = max(longest[i],streak[i])
                    failed[i] = bool(term)
                    alive[i] = not (term or trunc)
                    if offset==0 and i==0:
                        trace.append([(t+1)*DT,*e,tau,int(not term)])
            for i in range(size):
                rows.append(dict(success=longest[i]>=round(5/DT),hold=longest[i]*DT,
                    survived=not failed[i] and steps[i]>=round(seconds/DT),time=steps[i]*DT,
                    rms=np.rad2deg(np.sqrt(angle2[i]/max(1,steps[i]))),
                    torque2=torque2[i],work=work[i],max_tau=max_tau[i],max_h=max_h[i],min_capture=min_capture[i]))
        finally:
            for env in envs: env.close()
    result = dict(episodes=n,success_5s=float(np.mean([r["success"] for r in rows])),
                  survival=float(np.mean([r["survived"] for r in rows])),
                  mean_longest_hold_s=float(np.mean([r["hold"] for r in rows])),
                  mean_survival_s=float(np.mean([r["time"] for r in rows])),
                  mean_rms_angle_deg=float(np.mean([r["rms"] for r in rows])),
                  mean_torque_squared_integral=float(np.mean([r["torque2"] for r in rows])),
                  mean_abs_work_J=float(np.mean([r["work"] for r in rows])),
                  max_abs_torque_Nm=float(max(r["max_tau"] for r in rows)),
                  mean_max_tip_height_m=float(np.mean([r["max_h"] for r in rows])),
                  mean_min_capture_error=float(np.mean([r["min_capture"] for r in rows])))
    return result, np.asarray(trace)
