"""Optional slower evolution on real public training maps. Never writes baseline."""
import numpy as np
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from bench import test, ev
from export_policy import export

def main(rounds):
    rng=np.random.default_rng(42)
    pool=ev.public_seeds('train')
    center=np.fromfile("runs/initial/best_weights/model.bin",dtype="<f8")
    with ProcessPoolExecutor(6) as workers:
        for iteration in range(rounds):
            ids=[25*d+int(rng.integers(25)) for d in range(3)]
            new=center+rng.normal(size=(6,len(center)))*.14
            new[0]=center
            jobs=[]
            for idx,w in enumerate(new):
                folder=Path('runs')/str(iteration)/str(idx)
                folder.mkdir(exist_ok=True,parents=True)
                export(folder,w)
                jobs.extend((folder,*pool[s]) for s in ids)
            costs=np.array([r[3] for r in workers.map(test,jobs)]).reshape(6,3).mean(1)
            winner=costs.argmin()
            center=new[winner]
            print('Training seeds',[pool[s] for s in ids],'mean costs',costs,'chosen folder',jobs[3*winner][0],flush=True)
if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 3)
