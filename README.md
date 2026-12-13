# HAICK26 - Drone Rescue Run Challenge (Starter Kit)

Official competitor starter repository for the **HAICK26 Drone Rescue Run** autonomous navigation and task-allocation challenge.

## 1. Local Setup

Requires **Python 3.10+**.

```bash
git clone https://github.com/SchoolofAI-Algiers/haick26-drone-rescue-run-starter.git
cd haick26-drone-rescue-run-starter

python -m venv .venv
source .venv/bin/activate       

pip install --upgrade pip
pip install -e .
```

## 2. Running Local Evaluation

Edit `agent.py` to implement your policy, then evaluate it against the sample validation scenarios in `sample_seeds.json`:

```bash
python evaluate_local.py
```

You can also pass a custom seed file if you generate additional local test scenarios:

```bash
python evaluate_local.py --seeds-file sample_seeds.json
```

## 3. Agent Interface & Action Space

Your submission must define an `Agent` class inside `agent.py` at the root of your submission with the following methods:

* `__init__(self) -> None`: initialize your policy and load any optional local weights.
* `reset(self) -> None`: called once at the start of every episode.
* `act(self, observation: dict) -> dict`: called at each decision step (`0.5 s` simulation interval).

### Valid Actions
* `{"type": "select", "task_id": int}` — select or maintain a pending delivery task as the active target for the onboard waypoint controller.
* `{"type": "hold"}` — hold current position and wait.

## 4. Scoring Rules & Feasibility

Each episode is evaluated independently on trajectory physics, collisions, battery limits, and task completion (**lower score $J$ is better**):

* **Feasible Episode** *(all mandatory tasks served and zero hard physical failures, collisions, or battery depletion)*:
  $$J = w_c (1 - C_p) + w_t T + w_e E + w_d D + w_u U \in [0, 1]$$
  where $(w_c, w_t, w_e, w_d, w_u) = (0.40, 0.30, 0.20, 0.10, 0.00)$ weight:
  * $C_p$: priority-weighted task coverage
  * $T$: normalized mean response time of mandatory tasks
  * $E$: normalized battery consumption
  * $D$: normalized 3D path length
  * $U$: accumulated urgency cost

* **Infeasible Episode** *(missed mandatory task, collision/destruction, or battery depletion)*:
  $$J = 1 + \text{fail\_gap} + (1 - \text{fail\_gap})(1 - \text{mandatory\_progress}) \in [1.25, 2.00]$$
  Every infeasible run scores strictly worse than any feasible run, ranked by the priority-weighted share of mandatory tasks completed ($\text{mandatory\_progress} \in [0, 1]$).

* **Final Leaderboard Ranking**: Computed as the mean of $J$ across all hidden evaluation seeds (with feasibility rate reported alongside).

## 5. Submission Format

Package your solution as a `.zip` archive with **`agent.py` at the root level of the archive** (do **not** wrap your files inside a nested subfolder):

```text
submission.zip
├── agent.py              # Required: must define class Agent
├── model_weights.pt      # Optional: trained model checkpoints
└── utils/                # Optional: helper modules imported by agent.py
```

When loading model checkpoints or auxiliary files inside `agent.py`, always resolve paths relative to `agent.py`:

```python
from pathlib import Path

WEIGHTS_PATH = Path(__file__).resolve().parent / "model_weights.pt"
```

## 6. Evaluation Sandbox Limits

During official grading, your `.zip` archive is executed inside an isolated evaluation container with strict security and runtime constraints:

* **No Network Access**: Runs inside a `--network=none` Linux container. Do not attempt to download pretrained weights, packages, or external assets at runtime.
* **Read-Only Simulator (`rescue_run/`)**: The grading harness uses its own authoritative copy of `rescue_run/`. Including a modified `rescue_run/` directory in your `.zip` or attempting to monkey-patch simulator internals is prohibited and will fail validation.
* **Strict Wall-Clock Timeouts**: Both individual episodes and total evaluation runs are enforced with strict wall-clock timeouts. Keep `Agent.act()` inference lightweight and deterministic.