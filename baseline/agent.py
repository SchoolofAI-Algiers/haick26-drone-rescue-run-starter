from pathlib import Path
import json
import numpy as np
from helpers import Policy
from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter

class Agent:
    def __init__(self, config):
        self.policy = self.load_policy(config)
        self.adapter = TrainingV2ActionAdapter(self.policy, config)

    def load_policy(self, config):
        root = Path(__file__).resolve().parent / "best_weights"
        meta = json.loads((root / "config.json").read_text(encoding="utf-8"))
        weights = np.fromfile(root / "model.bin", dtype=meta["dtype"])
        if weights.size != meta["route"] + meta["flight"]:
            raise ValueError("Unexpected model size")
        return Policy(*np.split(weights, [meta["route"]]))

    def reset(self):
        self.adapter.reset()

    def act(self, observation):
        return self.adapter.act(observation)
