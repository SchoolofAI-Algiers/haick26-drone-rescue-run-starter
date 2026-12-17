"""
Official scoring objective J for the Rescue Run challenge (lower is better).

One episode (one drone flying one scenario) gets one number J:

  Feasible episode (all mandatory tasks served, no hard physical failure):
      J = w_c*(1-Cp) + w_t*T + w_e*E + w_d*D + w_u*U
      Every term is normalized into [0, 1], so J itself lies in [0, 1].

  Infeasible episode:
      J = 1 + fail_gap + (1 - fail_gap) * (1 - mandatory_progress)
      This lies in [1 + fail_gap, 2], strictly above any feasible J, and
      among failures the one that served more mandatory tasks ranks better.

An agent's final score is the mean of J over its seeds 
The feasibility rate is reported separately and is not part of J.

Design rule: reference scales (t_ref, e_ref, d_ref, u_ref) are FIXED by physics
and scenario settings. They are never estimated from the agents being evaluated,
otherwise adding one new agent could change everybody else's score.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from rescue_run.common.config import SimulationConfig
from rescue_run.eval.records import EpisodeRecord, EvaluationResult

# Scenario scales read once from the default simulation config, so the scoring code never keeps its own copy of the physics numbers.
_DEFAULT_SIM = SimulationConfig()
DEFAULT_T_MAX: float = float(_DEFAULT_SIM.max_episode_time)   # s, mission horizon
DEFAULT_V_MAX: float = float(_DEFAULT_SIM.drone.max_speed)    # m/s, top speed

# THE one place to change the weights after calibration. Order: (coverage, time, energy, distance, urgency). 
# They must be >= 0 and sum to 1.
DEFAULT_WEIGHTS = (0.40, 0.25, 0.15, 0.10, 0.10)

# Names of the five cost terms, in the same order as the weights.
TERMS = ("coverage", "time", "energy", "distance", "urgency")

# Core data structures

@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    """The numbers about one episode that the scoring formula needs.
    This is the only thing score() reads, so the formula can be tested with
    hand-made values, independently of how the metrics were computed.
    """

    feasible: bool  # F: True if every mandatory task was served and no hard failure occurred
    cp: float   # priority-weighted coverage, in [0, 1] (higher is better)
    t_m: float | None   # mean response time of mandatory tasks (s); must be set when feasible
    e: float    # battery fraction used (normalized depletion, not joules)
    d3d: float  # flown 3D path length (m)
    u: float    # accumulated urgency cost (0 under default tension settings)
    mandatory_progress: float      # priority-weighted share of mandatory tasks served, in [0, 1]

@dataclass(frozen=True, slots=True)
class ScoreConfig:
    """Weights plus the fixed scales used to normalize each metric"""

    # Weights of the five terms
    w_c: float = DEFAULT_WEIGHTS[0]
    w_t: float = DEFAULT_WEIGHTS[1]
    w_e: float = DEFAULT_WEIGHTS[2]
    w_d: float = DEFAULT_WEIGHTS[3]
    w_u: float = DEFAULT_WEIGHTS[4]

    # Reference scales: a metric equal to its reference counts as the worst value (1.0).
    t_ref: float = DEFAULT_T_MAX                   # s: the whole mission horizon
    e_ref: float = 1.0                             # a full battery
    d_ref: float = DEFAULT_V_MAX * DEFAULT_T_MAX   # m: farthest the drone can physically travel

    # Used only to build the urgency reference scale u_ref.
    n_tasks: int = 6                               # standard scenario
    tau_max: float = 100.0                         # maximum task tension

    # Gap that keeps every infeasible score strictly above every feasible one:
    # feasible J lies in [0, 1], infeasible J in [1 + fail_gap, 2].
    fail_gap: float = 0.25

    def __post_init__(self) -> None:
        """Reject invalid settings immediately, so a typo cannot silently change the ranking."""
        weights = (self.w_c, self.w_t, self.w_e, self.w_d, self.w_u)
        if any(not math.isfinite(w) or w < 0.0 for w in weights) or abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError(f"weights must be finite, >= 0, and sum to 1, got {weights}")
        if self.t_ref <= 0.0 or self.e_ref <= 0.0 or self.d_ref <= 0.0:
            raise ValueError("Reference scales t_ref, e_ref, d_ref must be positive.")
        if self.n_tasks < 1 or self.tau_max <= 0.0:
            raise ValueError("n_tasks must be >= 1 and tau_max must be positive.")
        if not 0.0 < self.fail_gap < 1.0:
            raise ValueError("fail_gap must lie strictly in (0, 1).")

    @classmethod
    def from_record(
        cls,
        record: EpisodeRecord,
        *,
        weights: tuple[float, float, float, float, float] = DEFAULT_WEIGHTS,
        fail_gap: float = 0.25,
    ) -> ScoreConfig:
        """Build a config from the scenario's own settings (horizon, top speed, tasks)."""
        t_max = float(record.config.max_episode_time)
        v_max = float(record.config.drone.max_speed)
        n_tasks = max(1, len(record.tasks))
        tau_max = max((float(t.max_tension) for t in record.tasks), default=100.0)
        return cls(
            w_c=weights[0], w_t=weights[1], w_e=weights[2], w_d=weights[3], w_u=weights[4],
            t_ref=t_max,
            e_ref=1.0,
            d_ref=v_max * t_max,
            n_tasks=n_tasks,
            tau_max=tau_max,
            fail_gap=fail_gap,
        )

    @property
    def u_ref(self) -> float:
        """Urgency scale: the largest possible waiting cost."""
        return float(self.n_tasks * self.tau_max * self.t_ref)

    @property
    def weights(self) -> tuple[float, float, float, float, float]:
        """Weights in the same order as TERMS."""
        return (self.w_c, self.w_t, self.w_e, self.w_d, self.w_u)


DEFAULT = ScoreConfig()

# Scoring functions

def clip01(x: float) -> float:
    x = float(x)
    if math.isnan(x):
        raise ValueError("metric is NaN")
    return max(0.0, min(1.0, x))


def metrics_from_evaluation(
    record: EpisodeRecord,
    result: EvaluationResult,
) -> EpisodeMetrics:
    """Adapt EpisodeRecord + EvaluationResult (from evaluation's task1 ) into the EpisodeMetrics used here."""
    served_ids = set(result.served_task_ids)
    mandatory_tasks = [t for t in record.tasks if t.mandatory]

    if not mandatory_tasks:
        #a scenario without mandatory tasks. There is nothing to be late
        # on, so response time counts as 0 for feasible runs, and every crash
        # gets the same infeasible score. 
        mandatory_progress = 1.0
        t_m = 0.0 if result.feasible else None
    else:
        # Progress is weighted by task priority, so serving an important mandatory
        # task counts for more. If priorities are all zero, fall back to a plain count.
        total_m_priority = sum(t.priority for t in mandatory_tasks)
        if total_m_priority > 0.0:
            served_m_priority = sum(
                t.priority for t in mandatory_tasks if t.task_id in served_ids
            )
            mandatory_progress = float(served_m_priority / total_m_priority)
        else:
            served_m_count = sum(1 for t in mandatory_tasks if t.task_id in served_ids)
            mandatory_progress = float(served_m_count / len(mandatory_tasks))
        t_m = result.soft_metrics.mandatory_mean_response
    
    # Safety net: "feasible" must mean every mandatory task was served. If the evaluator ever disagrees with itself, fail loudly instead of scoring a wrong run.
    if result.feasible and mandatory_progress < 1.0:
        raise ValueError("feasible result with unserved mandatory tasks")

    sm = result.soft_metrics
    return EpisodeMetrics(
        feasible=result.feasible,
        cp=sm.coverage_p,
        t_m=t_m,
        e=sm.energy_consumed,
        d3d=sm.distance_3d,
        u=sm.urgency_cost,
        mandatory_progress=mandatory_progress,
    )


def normalized_terms(
    m: EpisodeMetrics,
    cfg: ScoreConfig = DEFAULT,
) -> tuple[float, float, float, float, float]:
    """Return the five normalized cost terms, each clipped to [0, 1]."""
    if m.t_m is None:
        raise ValueError("t_m is required for a feasible run")
    return (
        1.0 - clip01(m.cp),            # coverage: a cost, so 1 - coverage
        clip01(m.t_m / cfg.t_ref),     # time relative to the mission horizon
        clip01(m.e / cfg.e_ref),       # fraction of the battery used
        clip01(m.d3d / cfg.d_ref),     # distance relative to the farthest possible flight
        clip01(m.u / cfg.u_ref),       # urgency relative to its maximum possible value
    )


def score(m: EpisodeMetrics, cfg: ScoreConfig = DEFAULT) -> float:
    """Compute J for one episode (lower is better)."""
    if not m.feasible:
        # Failed run: always worse than any feasible run, ordered by how far it got.
        progress = clip01(m.mandatory_progress)
        return 1.0 + cfg.fail_gap + (1.0 - cfg.fail_gap) * (1.0 - progress)
    # Feasible run: weighted sum of the five normalized terms.
    return float(sum(w * t for w, t in zip(cfg.weights, normalized_terms(m, cfg))))


def score_episode(
    record: EpisodeRecord,
    result: EvaluationResult,
    cfg: ScoreConfig | None = None,
) -> float:
    """Score directly from EpisodeRecord and EvaluationResult."""
    effective_cfg = cfg if cfg is not None else ScoreConfig.from_record(record)
    return score(metrics_from_evaluation(record, result), effective_cfg)


def aggregate(scores: Sequence[float]) -> float:
    """Compute agent score over a sequence of seeds."""
    if not scores:
        raise ValueError("Cannot aggregate an empty sequence of scores.")
    return float(sum(scores) / len(scores))
