# HAICK26 - Drone Rescue Run (Starter Kit)

Autonomous drone task-allocation and navigation challenge. Your agent receives local telemetry, 32-ray LiDAR distances, and active delivery task metadata, and outputs low-level flight commands (`[speed, turn, climb]`) to serve all delivery tasks safely and quickly.

![demo](drone_demo.gif)
---

## Repository Structure

```text
├── agent.py                 # Your autonomous agent implementation (edit this file)
├── evaluate_local.py        # Local evaluation harness across sample validation seeds
├── config/
│   ├── public_eval.yaml     # Simulation physics, mission rules, and scoring weights
│   ├── sample_seeds.json    # Disjoint local validation seeds (easy / medium / hard)
│   └── splits.yaml          # Deterministic train (1000/2000/3000) & val (9000/9100/9200) seed ranges
└── rescue_run/              # Simulation environment, dynamics, sensors, and evaluator
```

---

## Quickstart

### 1. Run the Starter Agent Locally
Evaluate the baseline policy in `agent.py` against the sample validation scenarios in `config/sample_seeds.json`:

```bash
python3 evaluate_local.py
```

Useful options:
```bash
python3 evaluate_local.py --seeds-file config/sample_seeds.json
python3 evaluate_local.py --difficulty easy --max-seeds 5
python3 evaluate_local.py --safe
```

---

## Action Contract (`direct_control`)

At each decision interval (`0.1s` simulation time), `Agent.act(observation)` must return a dictionary matching one of the following forms:

* **Flight & Task Control:**
  ```python
  {
      "type": "control",
      "task_id": int | None,               # Currently pursued pending task ID (or None)
      "command": [speed, turn, climb],     # 3 floats clipped to [-1.0, 1.0]
  }
  ```
  * `speed` ∈ [-1, 1]: normalized forward thrust/velocity command.
  * `turn` ∈ [-1, 1]: normalized yaw-rate command (`+1` counter-clockwise / left, `-1` clockwise / right).
  * `climb` ∈ [-1, 1]: normalized vertical velocity command (`+1` ascend, `-1` descend).

* **Abort Mission:**
  ```python
  {"type": "abort"}
  ```

---

## Rules & Scoring

* **Completion Criteria:** An episode finishes with `SUCCESS` as soon as all delivery tasks are served. There is **no return-to-base or landing requirement**.
* **Failure Modes:** Colliding until critical drone damage is reached (`DRONE_DESTROYED`), leaving the map bounds (`OUT_OF_BOUNDS`), exhausting the battery (`BATTERY_DEPLETED`), or exceeding the `120.0s` horizon (`TIME_LIMIT`).
* **Objective:** Lower composite score **$J$** is better (see `config/public_eval.yaml` for exact simulation parameters and scoring weights).

---

## Training & Benchmarking Splits

Use the seed ranges defined in `config/splits.yaml` when developing and tuning your planner so you do not overfit to the sample validation seeds:

* **`train`:** `1000–1024` (easy), `2000–2024` (medium), `3000–3024` (hard)
* **`val`:** `9000–9009` (easy), `9100–9109` (medium), `9200–9209` (hard)

---

## Submission Guidelines

1. Keep your entry point class named `Agent` inside `agent.py` with `reset(self)` and `act(self, observation)` methods.
2. Ensure `act()` executes well within the per-step timeout (`2.0s` hard limit; aim for `< 50 ms`).
3. Do not hardcode seed IDs or rely on external network access during evaluation.