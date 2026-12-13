"""Independent episode evaluator orchestration and discrepancy warnings."""

from __future__ import annotations

import warnings

from rescue_run.eval.checks import EVENT_TIME_TOLERANCE, sweep_episode_trajectory
from rescue_run.eval.metrics import compute_soft_metrics
from rescue_run.eval.records import EpisodeRecord, EvaluationResult

# Open challenge decision (see docs/HAICK26_Mathematical_Challenge_Design.md §5.9):
# Under the current simulator baseline, ABORT is not classified as a hard physical
# failure, so an aborted run with all mandatory tasks served is marked feasible.
# Set abort_is_infeasible=True if the challenge rules are updated to reject ABORT.
DEFAULT_ABORT_IS_INFEASIBLE: bool = False


def _statuses_compatible(independent_status: str, reported_status: str) -> bool:
    """Compare evaluator status against simulator status, allowing DRONE_DESTROYED ~ COLLISION."""
    if independent_status == reported_status:
        return True
    if independent_status == "COLLISION" and reported_status == "DRONE_DESTROYED":
        return True
    return False


def evaluate_episode(
    record: EpisodeRecord,
    *,
    abort_is_infeasible: bool = DEFAULT_ABORT_IS_INFEASIBLE,
    warn_on_discrepancy: bool = True,
) -> EvaluationResult:
    """Independently evaluate an episode from raw trajectory, tasks, and world.

    Never trusts ``record.reported_feasible`` or ``record.reported_status`` as
    ground truth; instead logs a ``RuntimeWarning`` (and records the mismatch in
    ``EvaluationResult.discrepancies``) whenever the simulator's flags disagree
    with the independent verdict.
    """
    sweep = sweep_episode_trajectory(record)
    hard_failure = len(sweep.violations) > 0

    served_ids = {d.task_id for d in sweep.deliveries}
    served_task_ids = tuple(d.task_id for d in sweep.deliveries)
    unserved_mandatory_ids = tuple(
        t.task_id for t in record.tasks if t.mandatory and t.task_id not in served_ids
    )

    feasible = (len(unserved_mandatory_ids) == 0) and (not hard_failure)
    if abort_is_infeasible and record.reported_status == "ABORTED":
        feasible = False

    if sweep.violations:
        status = sweep.violations[0].event_type.value
    elif record.tasks and len(served_ids) == len(record.tasks):
        status = "SUCCESS"
    elif sweep.t_end >= record.config.max_episode_time - EVENT_TIME_TOLERANCE:
        status = "TIME_LIMIT"
    elif record.reported_status == "ABORTED":
        status = "ABORTED"
    else:
        status = "INCOMPLETE"

    soft_metrics = compute_soft_metrics(record.tasks, sweep)

    discrepancies: list[str] = []
    if record.reported_feasible is not None and record.reported_feasible != feasible:
        discrepancies.append(
            f"Feasibility mismatch: evaluator={feasible}, "
            f"reported={record.reported_feasible}"
        )
    if (
        record.reported_status is not None
        and not _statuses_compatible(status, record.reported_status)
    ):
        discrepancies.append(
            f"Status mismatch: evaluator={status}, "
            f"reported={record.reported_status}"
        )

    if discrepancies and warn_on_discrepancy:
        for msg in discrepancies:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    return EvaluationResult(
        feasible=feasible,
        hard_failure=hard_failure,
        status=status,
        t_end=sweep.t_end,
        terminal_battery=sweep.terminal_battery,
        served_task_ids=served_task_ids,
        unserved_mandatory_ids=unserved_mandatory_ids,
        deliveries=sweep.deliveries,
        violations=sweep.violations,
        soft_metrics=soft_metrics,
        discrepancies=tuple(discrepancies),
    )
