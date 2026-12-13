"""Point-by-point LiDAR and collision probing for generated worlds.

The probe deliberately does not simulate drone dynamics or continuous motion.
It evaluates the existing sensing and collision implementations at each
position supplied by the caller.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Sequence, TypeAlias

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.mplot3d.axes3d import Axes3D

from rescue_run.common.geometry import Point3D
from rescue_run.world.collisions import CollisionDetector, CollisionInfo
from rescue_run.world.models import WorldMap
from rescue_run.common.config import DroneConfig
from rescue_run.world.sensing import LidarConfig, LidarSensor
from rescue_run.world.tools.visualization import plot_world_3d

ProbePosition: TypeAlias = Point3D | tuple[float, float, float] | list[float]


@dataclass(frozen=True, slots=True)
class ProbeSample:
    """LiDAR and collision results at one sampled drone position."""

    index: int
    position: Point3D
    yaw: float
    ray_angles: tuple[float, ...]
    lidar_distances: tuple[float, ...]
    collision: CollisionInfo


@dataclass(frozen=True, slots=True)
class ProbeReport:
    """Results and configuration metadata from one probe run."""

    world_seed: int
    world_difficulty: str
    world_max_altitude: float
    lidar_num_rays: int
    lidar_max_range: float
    lidar_noise_std: float
    drone_radius: float
    samples: tuple[ProbeSample, ...]

    @property
    def collision_count(self) -> int:
        """Number of sampled positions at which a collision was detected."""
        return sum(sample.collision.collided for sample in self.samples)

    def to_dict(self) -> dict[str, object]:
        """Convert the report to JSON-compatible built-in Python values."""
        sample_items: list[dict[str, object]] = []
        for sample in self.samples:
            collision = sample.collision
            sample_items.append(
                {
                    "index": sample.index,
                    "position_m": {
                        "x": sample.position.x,
                        "y": sample.position.y,
                        "z": sample.position.z,
                    },
                    "yaw_rad": sample.yaw,
                    "ray_angles_rad": list(sample.ray_angles),
                    "lidar_distances_m": list(sample.lidar_distances),
                    "collision": {
                        "collided": collision.collided,
                        "side": collision.side.value if collision.side is not None else None,
                        "normal": list(collision.normal) if collision.normal is not None else None,
                        "penetration_depth_m": collision.penetration_depth,
                        "obstacle_id": collision.obstacle_id,
                    },
                }
            )

        return {
            "world": {
                "seed": self.world_seed,
                "difficulty": self.world_difficulty,
                "max_altitude_m": self.world_max_altitude,
            },
            "sensor": {
                "num_rays": self.lidar_num_rays,
                "max_range_m": self.lidar_max_range,
                "noise_std_m": self.lidar_noise_std,
            },
            "drone": {"collision_radius_m": self.drone_radius},
            "summary": {
                "sample_count": len(self.samples),
                "collision_count": self.collision_count,
            },
            "samples": sample_items,
        }

    def save_json(self, output_path: str | Path, *, indent: int = 2) -> Path:
        """Write the report as JSON, creating parent directories as needed."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=indent, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return destination


class WorldProbe:
    """Evaluate LiDAR measurements and collisions along a sampled 3D path.

    Collision checks are instantaneous at each supplied point. Collisions
    between adjacent points are not inferred; callers should sample paths
    densely enough for their intended inspection.
    """

    def __init__(
        self,
        world: WorldMap,
        *,
        lidar_config: LidarConfig | None = None,
        drone_radius: float | None = None,
        seed: int | None = None,
        drone_config: DroneConfig | None = None,
    ) -> None:
        self.world = world
        self.lidar_sensor = LidarSensor(config=lidar_config, seed=seed)
        self.collision_detector = CollisionDetector(drone_radius=drone_radius, drone_config=drone_config)

    def run(
        self,
        path: Sequence[ProbePosition],
        yaws: float | Sequence[float] = 0.0,
    ) -> ProbeReport:
        """Measure every position in ``path`` using the supplied yaw angles.

        A single yaw value is broadcast to all positions. Alternatively,
        provide one yaw per position. Angles are in radians, with zero pointing
        east (+X) and pi/2 pointing north (+Y).
        """
        positions = tuple(_coerce_position(point) for point in path)
        if not positions:
            raise ValueError("Probe path must contain at least one position")

        yaw_values = _coerce_yaws(yaws, len(positions))
        samples: list[ProbeSample] = []

        for index, (position, yaw) in enumerate(zip(positions, yaw_values)):
            angles = self.lidar_sensor.get_ray_angles(yaw)
            distances = self.lidar_sensor.measure(self.world, position, yaw)
            collision = self.collision_detector.check_collision(self.world, position, yaw)
            samples.append(
                ProbeSample(
                    index=index,
                    position=position,
                    yaw=yaw,
                    ray_angles=tuple(float(value) for value in angles),
                    lidar_distances=tuple(float(value) for value in distances),
                    collision=collision,
                )
            )

        config = self.lidar_sensor.config
        return ProbeReport(
            world_seed=self.world.seed,
            world_difficulty=self.world.difficulty,
            world_max_altitude=float(self.world.max_altitude),
            lidar_num_rays=int(config.num_rays),
            lidar_max_range=float(config.max_range),
            lidar_noise_std=float(config.noise_std),
            drone_radius=float(self.collision_detector.drone_radius),
            samples=tuple(samples),
        )


def _coerce_position(value: ProbePosition) -> Point3D:
    if isinstance(value, Point3D):
        return value
    try:
        coordinates = tuple(value)
    except TypeError as exc:
        raise TypeError("Each probe position must be Point3D or an (x, y, z) sequence") from exc
    if len(coordinates) != 3:
        raise ValueError("Each probe position must contain exactly (x, y, z)")
    try:
        x, y, z = (float(coordinate) for coordinate in coordinates)
    except (TypeError, ValueError) as exc:
        raise ValueError("Probe position coordinates must be finite numbers") from exc
    if not all(math.isfinite(coordinate) for coordinate in (x, y, z)):
        raise ValueError("Probe position coordinates must be finite numbers")
    return Point3D(x, y, z)


def _coerce_yaws(yaws: float | Sequence[float], count: int) -> tuple[float, ...]:
    if isinstance(yaws, bool):
        raise TypeError("Yaw values must be real numbers, not booleans")
    if isinstance(yaws, Real):
        values = (float(yaws),) * count
    else:
        try:
            values = tuple(float(value) for value in yaws)
        except (TypeError, ValueError) as exc:
            raise ValueError("Yaws must be a number or a sequence of numbers") from exc
        if len(values) != count:
            raise ValueError("Provide either one yaw or exactly one yaw per path position")

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Yaw values must be finite numbers")
    return values


def plot_probe(
    world: WorldMap,
    report: ProbeReport,
    *,
    sample_index: int = -1,
    ax: Axes3D | None = None,
    show_lidar: bool = True,
    show_collision_markers: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (18.0, 8.0),
    focus_radius: float | None = 22.0,
) -> tuple[object, Axes3D]:
    """Create a two-panel diagnostic plot for one probe run.

    Left: a full-map 3D overview showing the complete XYZ trajectory from
    the route's first sample to its final (crash) sample. Obstacles use a
    restrained transparent treatment so open space and the route remain
    visible. The flight ceiling is shown as a thin reference frame.

    Right: a local top-down XY diagnostic view showing nearby obstacle
    footprints, the local route segment, collision positions, and planar
    LiDAR rays. This preserves the sensor view's useful local scale even when
    the full route crosses the map.

    The function returns ``(figure, axes_3d)`` for compatibility with the
    original API. The top-down axes is available as ``figure.axes[1]``.
    The LiDAR sensor remains planar; no vertical rays are implied.

    Set ``focus_radius=None`` to show the complete world in the LiDAR panel.
    """
    if not report.samples:
        raise ValueError("Cannot plot a probe report without samples")
    if sample_index < -len(report.samples) or sample_index >= len(report.samples):
        raise IndexError(f"sample_index {sample_index} is outside the report")
    if len(figsize) != 2 or any(
        not math.isfinite(float(value)) or float(value) <= 0 for value in figsize
    ):
        raise ValueError("figsize must contain two finite positive values")
    if focus_radius is not None:
        focus_radius = float(focus_radius)
        if not math.isfinite(focus_radius) or focus_radius <= 0.0:
            raise ValueError("focus_radius must be a finite positive number or None")

    selected = report.samples[sample_index]
    positions = [sample.position for sample in report.samples]
    xs = [point.x for point in positions]
    ys = [point.y for point in positions]
    zs = [point.z for point in positions]

    if ax is None:
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        ax3d = fig.add_subplot(1, 2, 1, projection="3d")
        ax2d = fig.add_subplot(1, 2, 2)
    else:
        if getattr(ax, "name", None) != "3d":
            raise ValueError("ax must be a Matplotlib 3D axes")
        fig = ax.figure
        ax3d = ax
        # Keep the existing 3D axes and add a dedicated top-down panel.
        ax2d = fig.add_axes([0.57, 0.12, 0.38, 0.76])
        fig.set_size_inches(float(figsize[0]), float(figsize[1]), forward=True)

    # The right panel is a local sensor inspection window around the selected
    # sample. Do not include the entire route in these limits: a long route
    # would otherwise shrink the LiDAR rays to a few pixels.
    if focus_radius is None:
        x_lower, x_upper = 0.0, float(world.size_x)
        y_lower, y_upper = 0.0, float(world.size_y)
    else:
        ray_extent = float(report.lidar_max_range) if show_lidar else 0.0
        margin = max(focus_radius, ray_extent) + 2.0
        x_lower = max(0.0, selected.position.x - margin)
        x_upper = min(float(world.size_x), selected.position.x + margin)
        y_lower = max(0.0, selected.position.y - margin)
        y_upper = min(float(world.size_y), selected.position.y + margin)

    # 3D environment panel. Disable the built-in delivery-zone rings and
    # colorbar here; the diagnostic view should prioritize the probe.
    from rescue_run.world.tools.visualization import plot_world_3d

    plot_world_3d(
        world,
        ax=ax3d,
        show_delivery_zones=True,
        show_colorbar=False,
        show_max_altitude=False,
        title="Full-map environment and drone route",
        elev=30.0,
        azim=-56.0,
    )
    existing_legend = ax3d.get_legend()
    if existing_legend is not None:
        existing_legend.remove()
    # The shared world renderer places the altitude label at the far map corner.
    # In a cropped local view that text can project outside the 3D panel, so
    # replace it with a fixed in-panel annotation while retaining the plane.
    for text_artist in tuple(ax3d.texts):
        if text_artist.get_text().startswith("Z limit:"):
            text_artist.remove()

    # The full-map overview should reveal the overall obstacle distribution
    # and open corridors. Use transparent solids with fine muted outlines.
    for collection in ax3d.collections:
        gid = collection.get_gid()
        if isinstance(gid, str) and gid.startswith("obstacle-"):
            collection.set_alpha(0.48)
            collection.set_linewidth(0.35)
            collection.set_edgecolor((0.20, 0.27, 0.34, 0.42))

    ax3d.computed_zorder = False
    ax3d.set_xlim(0.0, float(world.size_x))
    ax3d.set_ylim(0.0, float(world.size_y))
    obstacle_top = max((float(o.top_z) for o in world.obstacles), default=0.0)
    z_top = max(float(world.max_altitude), obstacle_top, max(zs, default=0.0), 1.0) * 1.08
    ax3d.set_zlim(0.0, z_top)
    ax3d.set_box_aspect((float(world.size_x), float(world.size_y), z_top))
    ax3d.view_init(elev=30.0, azim=-56.0)
    ax3d.set_title("Full-map environment and drone route", pad=12)
    obstacle_heights = [float(obstacle.height) for obstacle in world.obstacles]
    height_summary = (
        f"Obstacle heights: {min(obstacle_heights):.1f}–{max(obstacle_heights):.1f} m"
        if obstacle_heights else "No obstacles"
    )
    ax3d.text2D(
        0.98, 0.96,
        f"{world.size_x:g} × {world.size_y:g} m   |   "
        f"{len(world.obstacles)} obstacles   |   "
        f"Flight ceiling: {world.max_altitude:g} m\n{height_summary}",
        transform=ax3d.transAxes, color="#334155", fontsize=8, ha="right",
        bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.88, "pad": 3.0},
    )

    # A thin altitude frame communicates the ceiling without the large
    # translucent plane that obscured the map in earlier versions.
    ceiling = float(world.max_altitude)
    ceiling_edges = (
        ([0.0, world.size_x], [0.0, 0.0]),
        ([0.0, world.size_x], [world.size_y, world.size_y]),
        ([0.0, 0.0], [0.0, world.size_y]),
        ([world.size_x, world.size_x], [0.0, world.size_y]),
    )
    for edge_index, (edge_x, edge_y) in enumerate(ceiling_edges):
        ax3d.plot(
            edge_x, edge_y, [ceiling, ceiling],
            color="#d97706", linewidth=0.9, linestyle=(0, (3, 3)),
            alpha=0.65, label="Flight ceiling" if edge_index == 0 else None,
            zorder=80,
        )

    if len(positions) >= 2:
        # White underlay separates the route from height-colored buildings;
        # the cyan line is the actual sampled XYZ path.
        ax3d.plot(
            xs, ys, zs, color="white", linewidth=7.0, alpha=0.95,
            solid_capstyle="round", zorder=130,
        )
        ax3d.plot(
            xs, ys, zs, color="#06a6c8", linewidth=3.2,
            solid_capstyle="round", label="3D trajectory", zorder=140,
        )
        ax3d.scatter(
            [xs[0]], [ys[0]], [zs[0]], marker="^", s=115,
            c="#16a34a", edgecolors="white", linewidths=1.2,
            label="Drone start", depthshade=False, zorder=150,
        )
        # Add a small direction arrow around the middle of the route.
        arrow_index = max(0, min(len(positions) - 2, len(positions) // 2))
        dx = xs[arrow_index + 1] - xs[arrow_index]
        dy = ys[arrow_index + 1] - ys[arrow_index]
        dz = zs[arrow_index + 1] - zs[arrow_index]
        if math.sqrt(dx * dx + dy * dy + dz * dz) > 1e-9:
            ax3d.quiver(
                xs[arrow_index], ys[arrow_index], zs[arrow_index],
                dx, dy, dz, length=2.5, normalize=True,
                arrow_length_ratio=0.65, color="#075985",
                linewidth=1.8, zorder=155,
            )
    else:
        ax3d.scatter(
            xs, ys, zs, marker="o", s=100, c="#06a6c8",
            edgecolors="white", linewidths=1.2,
            label="Probe position", depthshade=False, zorder=140,
        )

    if show_collision_markers:
        collision_samples = [sample for sample in report.samples if sample.collision.collided]
        if collision_samples:
            ax3d.scatter(
                [sample.position.x for sample in collision_samples],
                [sample.position.y for sample in collision_samples],
                [sample.position.z for sample in collision_samples],
                marker="X", s=190, c="#e11d48", edgecolors="white",
                linewidths=1.2, label="Collision",
                depthshade=False, zorder=170,
            )

    ax3d.scatter(
        [selected.position.x], [selected.position.y], [selected.position.z],
        marker="o", s=105, facecolors="#facc15", edgecolors="#713f12",
        linewidths=1.3, label=f"LiDAR sample {selected.index}",
        depthshade=False, zorder=180,
    )
    ax3d.legend(loc="upper left", fontsize=8, framealpha=0.94)

    # Top-down panel: draw nearby obstacle footprints first, then sensor and
    # route overlays. The sensor rays belong here because LiDAR is 2D/planar.
    max_obstacle_height = max((float(o.height) for o in world.obstacles), default=1.0)
    norm = Normalize(vmin=0.0, vmax=max(max_obstacle_height, 1e-9))
    cmap = plt.get_cmap("viridis")
    obstacle_label_added = False
    for obstacle in world.obstacles:
        if (
            obstacle.x_max < x_lower or obstacle.x_min > x_upper
            or obstacle.y_max < y_lower or obstacle.y_min > y_upper
        ):
            continue
        patch = Rectangle(
            (obstacle.x_min, obstacle.y_min),
            obstacle.width,
            obstacle.length,
            facecolor=cmap(norm(float(obstacle.height))),
            edgecolor="#334155",
            linewidth=0.9,
            alpha=0.34,
            label="Nearby obstacles" if not obstacle_label_added else None,
            zorder=1,
        )
        patch.set_gid(f"obstacle-{obstacle.id}")
        ax2d.add_patch(patch)
        obstacle_label_added = True

    if show_lidar:
        origin = selected.position
        hit_label_added = False
        clear_label_added = False
        for ray_index, (angle, distance) in enumerate(
            zip(selected.ray_angles, selected.lidar_distances)
        ):
            is_hit = distance < report.lidar_max_range - 1e-9
            end_x = origin.x + distance * math.cos(angle)
            end_y = origin.y + distance * math.sin(angle)
            ray_color = "#ea580c" if is_hit else "#94a3b8"
            ray_line = ax2d.plot(
                [origin.x, end_x], [origin.y, end_y],
                color=ray_color,
                alpha=0.90 if is_hit else 0.65,
                linewidth=1.65 if is_hit else 0.95,
                linestyle="-" if is_hit else "--",
                label=("LiDAR return" if is_hit else "Max-range ray")
                if (is_hit and not hit_label_added) or (not is_hit and not clear_label_added)
                else None,
                zorder=4,
            )[0]
            ray_line.set_gid(f"lidar-ray-{ray_index}")
            if is_hit:
                hit_label_added = True
                ax2d.scatter(
                    [end_x], [end_y], s=13, c="#ea580c",
                    edgecolors="white", linewidths=0.45, zorder=5,
                )
            else:
                clear_label_added = True

    if len(positions) >= 2:
        ax2d.plot(
            xs, ys,
            color="#0891b2", linewidth=3.2, linestyle="-",
            marker="o", markersize=6.5, markerfacecolor="#22d3ee",
            markeredgecolor="#083344", markeredgewidth=1.0,
            label="Probe path (XY)", zorder=8,
        )
        ax2d.scatter(
            [xs[0]], [ys[0]], marker="s", s=55, facecolors="white",
            edgecolors="#0e7490", linewidths=1.2,
            label="Initial position", zorder=9,
        )
        ax2d.scatter(
            [xs[-1]], [ys[-1]], marker="D", s=50, c="#0e7490",
            edgecolors="white", linewidths=0.8,
            label="Final position", zorder=9,
        )
    else:
        ax2d.scatter(
            xs, ys, marker="o", s=85, c="#22d3ee", edgecolors="#083344",
            label="Probe position", zorder=8,
        )

    if show_collision_markers:
        collision_samples = [sample for sample in report.samples if sample.collision.collided]
        if collision_samples:
            ax2d.scatter(
                [sample.position.x for sample in collision_samples],
                [sample.position.y for sample in collision_samples],
                marker="X", s=150, c="#e11d48", edgecolors="white",
                linewidths=1.0, label="Collision", zorder=10,
            )

    ax2d.add_patch(Circle(
        (selected.position.x, selected.position.y),
        report.drone_radius,
        facecolor="#facc15", edgecolor="#713f12",
        linewidth=1.0, alpha=0.95, label="Selected probe", zorder=11,
    ))
    heading_length = max(2.0, min(4.0, report.drone_radius * 8.0))
    ax2d.annotate(
        "",
        xy=(selected.position.x + heading_length * math.cos(selected.yaw),
            selected.position.y + heading_length * math.sin(selected.yaw)),
        xytext=(selected.position.x, selected.position.y),
        arrowprops={"arrowstyle": "-|>", "color": "#713f12", "lw": 1.5},
        zorder=12,
    )

    ax2d.set_xlim(x_lower, x_upper)
    ax2d.set_ylim(y_lower, y_upper)
    ax2d.set_aspect("equal", adjustable="box")
    ax2d.set_xlabel("X (m)")
    ax2d.set_ylabel("Y (m)")
    ax2d.set_title(
        f"Top-down LiDAR view — sample {selected.index} | z={selected.position.z:.1f} m",
        pad=10,
    )
    ax2d.grid(True, linestyle=":", linewidth=0.65, alpha=0.55)
    ax2d.legend(loc="upper right", fontsize=8, framealpha=0.94)

    fig.suptitle(
        title or f"World probe — {world.difficulty} | seed {world.seed}",
        fontsize=14,
        fontweight="bold",
    )
    return fig, ax3d


def save_probe_report(
    report: ProbeReport,
    output_path: str | Path,
    *,
    indent: int = 2,
) -> Path:
    """Convenience function to save a probe report as JSON."""
    return report.save_json(output_path, indent=indent)
