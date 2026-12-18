# Rescue Run baseline

Run commands from the extracted folder. The starter's root agent.py is a template. Our selected agent lives in baseline/. The enclosed submission.zip is the exact four-file competition archive. Keep your team repository private.

## Quick start on Windows
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 gymnasium==1.4.0 PyYAML==6.0.2
.\.venv\Scripts\python.exe evaluate_local.py --agent-file baseline/agent.py --seed-set sample --max-seeds 1
.\.venv\Scripts\python.exe evaluate_local.py --agent-file baseline/agent.py --seed-set val
.\.venv\Scripts\python.exe package.py --output rebuilt.zip
```

## How it works
Six learned parameters score checkpoint choices and HOLD. Eleven control speed, steering and climb using engineered features including three forward LiDAR rays. Cross-entropy search samples 80 candidates per generation and updates its distribution from the top 12. Initial training uses simplified random routes and obstacle approaches. One refinement round evaluated six policies on official training maps 1002, 2019 and 3016. Candidate 3 was selected. The organizers decide learned-only compliance.

## Reproduction
Use the virtual environment's Python for each command. Run in order. Repeating training overwrites generated runs at matching paths. The selected baseline stays separate.

1. python train.py creates runs/initial.
2. python refine.py 1 generates six candidates in runs/0 and prints the winner.
3. python bench.py runs/0/3 val evaluates the originally selected candidate index in parallel. Check actual results before packaging a new run.
4. python package.py runs/0/3 --output candidate.zip packages that candidate. Without a folder argument, package.py uses baseline/.

The original training used Python 3.12 and NumPy 2.3.5. Numerical versions can affect retraining. Historical reports show 27/30 feasible on validation (mean J 0.3619) and 22/25 on sample (0.3900). These are local scores. The original.csv report is for the earlier policy before refinement.
