import numpy as np
from scipy.linalg import expm, solve_discrete_are
from functools import lru_cache

M1 = M2 = 0.5
L1 = L2 = 1.0
LC1 = LC2 = 0.5
RADIUS = 0.05
I1 = I2 = M1 * (3 * RADIUS**2 + L1**2) / 12
G = 9.81
DAMPING = np.array([0., .002])
TAU_MAX = 4.
DT = 1/60
SUBSTEPS = 4
E_UP = 2 * G * (M1*LC1 + M2*(L1+LC2))
UP = np.array([np.pi, 0., 0., 0.])
SCALE = np.array([.02, .06, .1, .3])


def wrap(q):
    return (q + np.pi) % (2*np.pi) - np.pi
def error(state):
    x = np.asarray(state).copy()
    x[..., :2] = wrap(x[..., :2] - UP[:2])
    return x


def terms(x):
    q1, q2, w1, w2 = np.moveaxis(np.asarray(x), -1, 0)
    h = M2*L1*LC2
    a = I1+I2+M1*LC1**2+M2*(L1**2+LC2**2)+2*h*np.cos(q2)
    b = I2+M2*LC2**2+h*np.cos(q2)
    c = I2+M2*LC2**2
    g2 = G*M2*LC2*np.sin(q1+q2)
    g1 = G*(M1*LC1+M2*L1)*np.sin(q1)+g2
    s = h*np.sin(q2)
    return a,b,c,-s*(2*w1*w2+w2*w2)+g1+DAMPING[0]*w1, s*w1*w1+g2+DAMPING[1]*w2


def derivative(x, tau):
    a,b,c,n1,n2 = terms(x)
    f1 = -n1
    f2 = np.clip(tau, -TAU_MAX, TAU_MAX)-n2
    det = a*c-b*b
    return np.stack((x[...,2],x[...,3],(c*f1-b*f2)/det,(a*f2-b*f1)/det),axis=-1)


def advance(x, tau):
    x = np.asarray(x, dtype=np.float64).copy()
    h = DT/SUBSTEPS
    for _ in range(SUBSTEPS):
        k1 = derivative(x,tau)
        k2 = derivative(x+h*k1/2,tau)
        k3 = derivative(x+h*k2/2,tau)
        k4 = derivative(x+h*k3,tau)
        x += h*(k1+2*k2+2*k3+k4)/6
    x[..., :2] = wrap(x[..., :2])
    return x


def energy(x):
    q1,q2,w1,w2 = np.moveaxis(np.asarray(x),-1,0)
    a,b,c,_,_ = terms(x)
    kinetic = .5*(a*w1*w1+2*b*w1*w2+c*w2*w2)
    potential = G*((M1*LC1+M2*L1)*(1-np.cos(q1))+M2*LC2*(1-np.cos(q1+q2)))
    return kinetic+potential


def linear_model():
    a,b,c,_,_ = terms(UP)
    mass = np.array([[a,b],[b,c]])
    dg = -G*np.array([[M1*LC1+M2*(L1+LC2),M2*LC2],[M2*LC2,M2*LC2]])
    A = np.block([[np.zeros((2,2)),np.eye(2)],[-np.linalg.solve(mass,dg),-np.linalg.solve(mass,np.diag(DAMPING))]])
    B = np.vstack((np.zeros((2,1)),np.linalg.solve(mass,[[0.],[1.]])))
    aug = expm(np.block([[A,B],[np.zeros((1,5))]])*DT)
    return A,B,aug[:4,:4],aug[:4,4:]


@lru_cache(maxsize=1)
def lqr_gain():
    A,B,Ad,Bd = linear_model()
    assert np.linalg.matrix_rank(np.column_stack([np.linalg.matrix_power(A,k)@B for k in range(4)])) == 4
    Q = np.diag([20.,20.,2.,2.])
    R = np.array([[.1]])
    P = solve_discrete_are(Ad,Bd,Q,R)
    return np.linalg.solve(R+Bd.T@P@Bd,Bd.T@P@Ad).ravel()


def lqr_action(x):
    return np.clip(-error(x)@lqr_gain()/TAU_MAX,-1,1)


def balanced(x):
    e = error(x)
    return ((np.abs(e[...,0]) < np.deg2rad(5)) &
            (np.abs(wrap(e[...,0]+e[...,1])) < np.deg2rad(5)) &
            (np.abs(e[...,2]) < .3) &
            (np.abs(e[...,2]+e[...,3]) < .3))
