"""Independent soft-metric calculations for evaluated episodes."""

from __future__ import annotations

import math
from typing import Sequence

from rescue_run.eval.checks import SweepResult
from rescue_run.eval.records import SoftMetrics, TaskSpec, TrajectorySample


def integrate_task_urgency(task: TaskSpec, end_time: float) -> float:
    """Compute exact piecewise integral of capped linear tension over [t_0i, end_time].

    Uses:
        tau_i(t) = min(tau_max, tau_i0 + rho_i * max(0, t - t_0i))
    splitting at delta_cap = (tau_max - tau_i0) / rho_i when rho_i > 0.
    """
    if end_time <= task.activation_time:
        return 0.0

    elapsed = float(end_time) - float(task.activation_time)
    tau_0 = float(task.initial_tension)
    rho = float(task.escalation_rate)
    tau_max = float(task.max_tension)

    if rho <= 0.0 or tau_0 >= tau_max:
        return min(tau_max, tau_0) * elapsed

    delta_cap = (tau_max - tau_0) / rho
    linear_duration = min(elapsed, delta_cap)
    capped_duration = max(0.0, elapsed - delta_cap)

    linear_area = tau_0 * linear_duration + 0.5 * rho * (linear_duration * linear_duration)
    capped_area = tau_max * capped_duration
    return float(linear_area + capped_area)


def compute_trajectory_lengths(
    trajectory: Sequence[TrajectorySample],
) -> tuple[float, float]:
    """Compute (D_2D, D_3D) along the effective trajectory up to T_end."""
    d_2d = 0.0
    d_3d = 0.0
    for s0, s1 in zip(trajectory, trajectory[1:]):
        dx = s1.x - s0.x
        dy = s1.y - s0.y
        dz = s1.z - s0.z
        d_2d += math.hypot(dx, dy)
        d_3d += math.sqrt(dx * dx + dy * dy + dz * dz)
    return float(d_2d), float(d_3d)


def compute_soft_metrics(
    tasks: Sequence[TaskSpec],
    sweep: SweepResult,
) -> SoftMetrics:
    """Compute all episode soft metrics independently from sweep results."""
    delivery_by_id = {d.task_id: d for d in sweep.deliveries}

    # 1. Priority-weighted coverage C_p (safe when total priority is 0).
    total_priority = sum(t.priority for t in tasks)
    served_priority = sum(t.priority for t in tasks if t.task_id in delivery_by_id)
    coverage_p = float(served_priority / total_priority) if total_priority > 0.0 else 0.0

    # 2. Mandatory response times T_M and T_M^max.
    mandatory_tasks = [t for t in tasks if t.mandatory]
    if mandatory_tasks and all(t.task_id in delivery_by_id for t in mandatory_tasks):
        responses = [
            delivery_by_id[t.task_id].time - t.activation_time
            for t in mandatory_tasks
        ]
        mandatory_max_response: float | None = float(max(responses))
        mandatory_priority_sum = sum(t.priority for t in mandatory_tasks)
        if mandatory_priority_sum > 0.0:
            weighted_sum = sum(
                t.priority * resp for t, resp in zip(mandatory_tasks, responses)
            )
            mandatory_mean_response: float | None = float(weighted_sum / mandatory_priority_sum)
        else:
            mandatory_mean_response = float(sum(responses) / len(responses))
    else:
        mandatory_mean_response = None
        mandatory_max_response = None

    # 3. Normalized energy E = 1 - B(T_end).
    energy_consumed = float(max(0.0, 1.0 - sweep.terminal_battery))

    # 4. Trajectory lengths D_2D and D_3D.
    distance_2d, distance_3d = compute_trajectory_lengths(sweep.effective_trajectory)

    # 5. Accumulated urgency cost U = sum_i integral_{t_0i}^{theta_i} tau_i(s) ds.
    urgency_cost = 0.0
    for task in tasks:
        theta_i = (
            delivery_by_id[task.task_id].time
            if task.task_id in delivery_by_id
            else sweep.t_end
        )
        urgency_cost += integrate_task_urgency(task, theta_i)

    return SoftMetrics(
        coverage_p=coverage_p,
        mandatory_mean_response=mandatory_mean_response,
        mandatory_max_response=mandatory_max_response,
        energy_consumed=energy_consumed,
        distance_2d=distance_2d,
        distance_3d=distance_3d,
        urgency_cost=float(urgency_cost),
    )
