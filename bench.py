import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from concurrent.futures import ProcessPoolExecutor
import evaluate_local as ev
from pathlib import Path
import sys,csv
def test(args):
    folder,seed,diff=args
    return seed,diff,*ev.evaluate_one(ev.load_agent(Path(folder)/'agent.py'),*ev.read_config(),seed,diff)
if __name__=='__main__':
    folder,split=sys.argv[1:3]
    seeds=ev.public_seeds(split)[::int(sys.argv[3]) if len(sys.argv)>3 else 1]
    with ProcessPoolExecutor(7) as pool:
        results=[]
        for row in pool.map(test,[(folder,*s) for s in seeds]):
            print(row,flush=True)
            results.append(row)
    print('Feasible',sum(r[2] for r in results),'/',len(results),'Mean J',sum(r[3] for r in results)/len(results))
    with open(split+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','difficulty','feasible','J','status'])
        w.writerows(results)
