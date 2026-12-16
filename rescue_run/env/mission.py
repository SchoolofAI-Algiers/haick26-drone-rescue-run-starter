"""Mission task models and configurable task initialization.

A delivery point belongs to World and describes geometry. A DeliveryTask is
an episode-level mission object linked to that geometry by delivery_point_id.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class TaskStatus(str, Enum):
    PENDING = "pending"
    SERVED = "served"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class MissionConfig:
    """Configurable task-generation defaults.

    The number of mandatory tasks is sampled uniformly without replacement
    from the available delivery locations during each episode reset. Priorities
    are sampled independently and do not determine mandatory status.

    The default of two mandatory tasks is a challenge-design starting choice;
    it remains configurable for other scenario sizes and difficulty levels.
    The non-zero tension and activation-time defaults are provisional
    challenge settings, not calibrated values. Revisit them after
    collecting episodes with urgency enabled.
    """

    priority_min: int = 1
    priority_max: int = 5
    mandatory_task_count: int = 2
    initial_tension_range: tuple[float, float] = (0.0, 10.0)
    escalation_rate_range: tuple[float, float] = (0.5, 1.5)
    activation_time_range: tuple[float, float] = (5.0, 20.0)
    max_tension: float = 100.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.priority_min, bool)
            or not isinstance(self.priority_min, int)
            or isinstance(self.priority_max, bool)
            or not isinstance(self.priority_max, int)
            or self.priority_min < 1
            or self.priority_max < self.priority_min
        ):
            raise ValueError("Priority bounds must be integers with 1 <= min <= max.")

        if (
            isinstance(self.mandatory_task_count, bool)
            or not isinstance(self.mandatory_task_count, int)
            or self.mandatory_task_count < 0
        ):
            raise ValueError("mandatory_task_count must be a non-negative integer.")

        self._validate_range("initial_tension_range", self.initial_tension_range)
        self._validate_range("escalation_rate_range", self.escalation_rate_range)
        self._validate_range("activation_time_range", self.activation_time_range)

        if not math.isfinite(self.max_tension) or self.max_tension <= 0:
            raise ValueError("max_tension must be positive and finite.")
        if self.initial_tension_range[1] > self.max_tension:
            raise ValueError("Initial tension cannot exceed max_tension.")

    @staticmethod
    def _validate_range(name: str, value: tuple[float, float]) -> None:
        if (
            not isinstance(value, tuple)
            or len(value) != 2
            or not all(math.isfinite(float(x)) for x in value)
            or value[0] < 0
            or value[1] < value[0]
        ):
            raise ValueError(f"{name} must be a finite non-negative (min, max) tuple.")


@dataclass(slots=True)
class DeliveryTask:
    """Episode-level request associated with a World delivery point."""

    task_id: int
    delivery_point_id: int
    mandatory: bool
    priority: int
    initial_tension: float = 0.0
    escalation_rate: float = 0.0
    max_tension: float = 100.0
    activation_time: float = 0.0
    status: TaskStatus = TaskStatus.PENDING
    service_time: float | None = None
    accumulated_waiting_cost: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (("task_id", self.task_id), ("delivery_point_id", self.delivery_point_id)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int) or self.priority < 1:
            raise ValueError("priority must be a positive integer.")
        numeric = (
            self.initial_tension,
            self.escalation_rate,
            self.max_tension,
            self.activation_time,
            self.accumulated_waiting_cost,
        )
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("Task numeric fields must be finite.")
        if self.initial_tension < 0 or self.escalation_rate < 0:
            raise ValueError("Tension and escalation rate cannot be negative.")
        if self.max_tension <= 0 or self.initial_tension > self.max_tension:
            raise ValueError("max_tension must be positive and at least initial_tension.")
        if self.activation_time < 0 or self.accumulated_waiting_cost < 0:
            raise ValueError("Activation time and waiting cost cannot be negative.")
        if not isinstance(self.status, TaskStatus):
            self.status = TaskStatus(self.status)
        if self.service_time is not None:
            if not math.isfinite(float(self.service_time)) or self.service_time < 0.0:
                raise ValueError("service_time must be finite and non-negative.")

    @property
    def id(self) -> int:
        """Convenience alias matching the design document's task ``id`` field."""
        return self.task_id

    def tension_at(self, elapsed_time: float) -> float:
        """Return capped tension, frozen at service time after successful service."""
        now = float(elapsed_time)
        if not math.isfinite(now) or now < 0:
            raise ValueError("elapsed_time must be finite and non-negative.")
        effective_time = now
        if self.status is TaskStatus.SERVED and self.service_time is not None:
            effective_time = min(now, self.service_time)
        active_duration = max(0.0, effective_time - self.activation_time)
        return min(
            self.max_tension,
            self.initial_tension + self.escalation_rate * active_duration,
        )

    def mark_served(self, elapsed_time: float) -> None:
        """Mark this task served once; repeated service attempts are rejected."""
        now = float(elapsed_time)
        if not math.isfinite(now) or now < 0.0:
            raise ValueError("Service time must be finite and non-negative.")
        if self.status is not TaskStatus.PENDING:
            raise ValueError(f"Task {self.task_id} is not pending.")
        self.status = TaskStatus.SERVED
        self.service_time = now
