"""Evaluation package: independent evaluator and official scoring."""

from rescue_run.eval.checks import (
    EVENT_TIME_TOLERANCE,
    HARD_FAILURE_PRECEDENCE,
    SweepResult,
    sweep_episode_trajectory,
)
from rescue_run.eval.evaluator import DEFAULT_ABORT_IS_INFEASIBLE, evaluate_episode
from rescue_run.eval.metrics import (
    compute_soft_metrics,
    compute_trajectory_lengths,
    integrate_task_urgency,
)
from rescue_run.eval.records import (
    DeliveryEvent,
    EpisodeRecord,
    EvaluationResult,
    FailureType,
    SoftMetrics,
    TaskSpec,
    TrajectorySample,
    ViolationEvent,
    episode_record_from_info,
)
from rescue_run.eval.scoring import (
    DEFAULT as DEFAULT_SCORE_CONFIG,
    TERMS as SCORE_TERMS,
    EpisodeMetrics,
    ScoreConfig,
    aggregate,
    metrics_from_evaluation,
    normalized_terms,
    score,
    score_episode,
)
__all__ = [
    "DEFAULT_ABORT_IS_INFEASIBLE",
    "DEFAULT_SCORE_CONFIG",
    "EVENT_TIME_TOLERANCE",
    "HARD_FAILURE_PRECEDENCE",
    "SCORE_TERMS",
    "DeliveryEvent",
    "EpisodeMetrics",
    "EpisodeRecord",
    "EvaluationResult",
    "FailureType",
    "ScoreConfig",
    "SoftMetrics",
    "SweepResult",
    "TaskSpec",
    "TrajectorySample",
    "ViolationEvent",
    "aggregate",
    "compute_soft_metrics",
    "compute_trajectory_lengths",
    "episode_record_from_info",
    "evaluate_episode",
    "integrate_task_urgency",
    "metrics_from_evaluation",
    "normalized_terms",
    "score",
    "score_episode",
    "sweep_episode_trajectory",
]