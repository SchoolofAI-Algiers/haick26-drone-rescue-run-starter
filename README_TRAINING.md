# Rescue Run training kit (drop into the starter repo root)

Copy `train/` and `submission/` into the cloned starter repo (next to `agent.py`).

1. `python train/ppo.py --minutes 600 --workers 8 --batch 16384 --out runs/a --eval-every 10`
   - resumable (re-run same command continues from runs/a/ckpt.pkl); pure NumPy, no torch needed
  
2. `python evaluate_local.py --agent-file submission/agent.py --seed-set val`  (after packaging)
3. `train/package.sh runs/a/latest.npz` -> submission.zip (agent.py at zip root) -> upload as new Kaggle dataset version

Pick the checkpoint by mean J on `val` (30 maps), not by train reward.
