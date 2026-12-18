import numpy as np

class Policy:
    def __init__(self, route, flight):
        self.route = route
        self.flight = flight

    def __call__(self,x):
        tasks=x[43:109].reshape(6,11)
        scores=tasks[:,[2,4,5,7,0]] @ self.route[:5]
        logits=np.append(np.where(tasks[:,6]>.5,scores,-np.inf),self.route[5])
        slot=logits.argmax()
        task=np.vstack((tasks,np.zeros(11)))[slot]
        angle=np.arctan2(task[1],task[0])
        front,left,right=(1-x[[0,1,31]])**2
        a,b,c,d,e,f,g,h,i,j,k=self.flight
        commands=[a+b*abs(angle)+c*front+d*task[3],
                  e*angle+f*x[110]+g*(left-right)+h*front,
                  i+j*x[35]+k*front]
        return np.r_[np.eye(7)[slot],np.clip(commands,-1,1)].astype(np.float32)

