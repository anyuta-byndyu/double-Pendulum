"""Generate a comparison from actual recorded Bullet traces."""
import argparse,json
import numpy as np
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--prefix",default="comparison_30s")
    p.add_argument("--out",default="bullet_comparison.png")
    a=p.parse_args()
    data=json.load(open(a.prefix+".json"))["results"]
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    for name in data:
        tr=np.loadtxt(a.prefix+"_"+name+".csv",delimiter=",",skiprows=1)
        e1=tr[:,1]*180/np.pi
        e2=(tr[:,1]+tr[:,2]+np.pi)%(2*np.pi)-np.pi
        e2=e2*180/np.pi
        rms=np.sqrt((e1**2+e2**2)/2)
        ax[0].plot(tr[:,0],rms,label=name)
        ax[1].plot(tr[:,0],tr[:,5],label=name)
    ax[0].set(xlabel="Time (s)",ylabel="Angle RMS (deg)",title="Angle errors — same initial state",xlim=(0,5))
    ax[1].set(xlabel="Time (s)",ylabel="Torque (N m)",title="Elbow torque",xlim=(0,5),ylim=(-4.4,4.4))
    for axes in ax: axes.grid(alpha=.22); axes.legend()
    fig.tight_layout()
    fig.savefig(a.out,dpi=180)
if __name__=="__main__":main()
