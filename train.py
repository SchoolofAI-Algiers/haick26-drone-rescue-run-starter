"""Cross-entropy policy search on randomized short training environments."""
import numpy as np
from pathlib import Path
rng=np.random.default_rng(26)

def search(scale,objective,rounds=24):
    mu=np.zeros(len(scale))
    sd=np.array(scale)
    for step in range(rounds):
        W=rng.normal(mu,sd,(80,len(mu)))
        scores=objective(W)
        elite=W[scores.argsort()[-12:]]
        mu=elite.mean(0)
        sd=.8*elite.std(0)+.2*sd+.012
    print(objective.__name__,mu,flush=True)
    return mu

def routing(W):
    # Six-site tours with random prize, position and two mandatory sites.
    n=96
    sites=rng.random((n,6,2))*[220,160]
    priority=rng.integers(1,6,(n,6))/5
    mandatory=np.arange(6)<2
    pos=np.full((len(W),n,2),[110.,80.])
    yaw=np.zeros(pos.shape[:2])
    visited=np.zeros((*yaw.shape,6),bool)
    time=np.zeros_like(yaw)
    cost=np.zeros_like(time)
    a,b,c,d,e,hold=W.T[:,:,None,None]
    for step in range(6):
        dx,dy=np.moveaxis(sites-pos[:,:,None,:],-1,0)
        dist=np.hypot(dx,dy)
        ang=np.arctan2(dy,dx)
        align=np.cos(ang-yaw[:,:,None])
        logits=a*dist/250+b*priority+c*mandatory+e*align
        logits[visited]=-np.inf
        slot=logits.argmax(-1)
        def take(arr):
            return np.take_along_axis(arr,slot[...,None],axis=-1)[...,0]
        cost+=100*(take(logits)<hold[...,0])
        dt=take(dist)/10+np.arccos(take(align))
        time+=dt
        prize=priority[np.arange(n),slot]
        cost+=dt*.4+time*prize*(.12+(slot<2))
        # Reward consistent selection between consecutive decisions.
        cost+=10*(take(logits)+d[...,0]<np.partition(logits,-2,axis=-1)[...,-2]+.08)
        np.put_along_axis(visited,slot[...,None],True,axis=-1)
        pos=sites[np.arange(n),slot]
        yaw=take(ang)
    return -cost.mean(1)

def flying(W):
    # Vectorized rollout, one goal and one randomly placed cylindrical obstacle.
    a,b,c,d,e,f,g,h,i,j,k=W.T[:,:,None]
    n=38
    shape=(len(W),n)
    x,y,omega,last,vz=[np.zeros(shape) for _ in range(5)]
    z=np.full(shape,5.)
    yaw=rng.uniform(-3.14,3.14,n)
    v=rng.uniform(0,11,n)
    goal=rng.uniform(12,76,n)
    ox=goal*rng.uniform(.32,.72,n)
    oy=rng.uniform(-6,6,n)
    height=rng.uniform(5,29,n)
    active=np.ones(shape,bool)
    reward=np.zeros(shape)
    for t in range(104):
        angle=np.arctan2(-y,goal-x)-yaw
        angle=(angle+np.pi)%(2*np.pi)-np.pi
        dist=np.hypot(goal-x,y)
        dx,dy=ox-x,oy-y
        co,si=np.cos(yaw),np.sin(yaw)
        X,Y=co*dx+si*dy,co*dy-si*dx
        def ray(u,w):
            delta=9-w*w
            r=u-np.sqrt(np.maximum(delta,0))
            return np.where((delta>=0)&(r>0)&(z<height),np.maximum(1-r/30,0)**2,0)
        front=ray(X,Y)
        left=ray(.9808*X+.1951*Y,.9808*Y-.1951*X)
        right=ray(.9808*X-.1951*Y,.9808*Y+.1951*X)
        speed=np.clip(a+b*abs(angle)+c*front+d*np.minimum(dist/30,1),-1,1)
        last=np.clip(e*angle+f*last+g*(left-right)+h*front,-1,1)
        climb=np.clip(i+j*np.clip((z-5)/5,-1,1)+k*front,-1,1)
        v=v+np.clip(6*(speed+1)-v,-.4,.4)
        omega+=.306*(1.571*last-omega)
        vz+=.306*(3*climb-vz)
        yaw=yaw+.1*omega
        z=np.clip(z+.1*vz,0,25)
        x+=.1*v*np.cos(yaw)
        y+=.1*v*np.sin(yaw)
        new=np.hypot(goal-x,y)
        hit=(np.hypot(ox-x,oy-y)<3.6)&(z<height+.5)
        reward+=active*((dist-new)+50*(new<=5)-85*hit-.45+.12*vz-.18*(v/12)**2)
        active&=(new>5)&~hit
    return reward.mean(1)

if __name__=='__main__':
    route=search([2,1,1,1,.3,2],routing,16)
    flight=search([1,1,1,1,2,.4,2,1,1,1,1],flying,34)
    from export_policy import export
    export('runs/initial',np.r_[route,flight])
