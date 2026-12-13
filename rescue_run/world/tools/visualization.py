"""Matplotlib 2D and 2.5D visualization for Rescue Run world maps."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence, TypeAlias

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.mplot3d.axes3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from rescue_run.common.geometry import Point3D
from rescue_run.world.models import Point2D, WorldMap

PathPoint: TypeAlias = Point2D | Point3D | tuple[float, float] | tuple[float, float, float]


def _xy(point: PathPoint) -> tuple[float, float]:
    """Return the horizontal coordinates of a path point."""
    if isinstance(point, (Point2D, Point3D)):
        return float(point.x), float(point.y)
    if len(point) not in (2, 3):
        raise ValueError("Path points must contain either (x, y) or (x, y, z)")
    return float(point[0]), float(point[1])


def _xyz(point: PathPoint) -> tuple[float, float, float]:
    """Return XYZ coordinates; 2D points are placed on the ground plane."""
    if isinstance(point, Point3D):
        return float(point.x), float(point.y), float(point.z)
    if isinstance(point, Point2D):
        return float(point.x), float(point.y), 0.0
    if len(point) == 2:
        return float(point[0]), float(point[1]), 0.0
    if len(point) == 3:
        return float(point[0]), float(point[1]), float(point[2])
    raise ValueError("Path points must contain either (x, y) or (x, y, z)")


def _validated_path(path: Sequence[PathPoint] | None) -> list[PathPoint] | None:
    if path is None:
        return None
    points = list(path)
    if len(points) < 2:
        raise ValueError("A path must contain at least two points")
    # Validate coordinate shape/types before constructing a figure.
    for point in points:
        _xyz(point)
    return points


def _height_mapping(world: WorldMap):
    heights = [float(obstacle.height) for obstacle in world.obstacles]
    max_height = max(heights, default=1.0)
    norm = Normalize(vmin=0.0, vmax=max(max_height, 1e-9))
    cmap = plt.get_cmap("viridis")
    return heights, norm, cmap


def plot_world(
    world: WorldMap,
    path: Sequence[PathPoint] | None = None,
    *,
    ax: Axes | None = None,
    show_delivery_zones: bool = True,
    show_colorbar: bool = True,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Draw a top-down 2D view of ``world`` and optionally a route.

    This original 2D API is retained for compatibility. A supplied 3D path is
    projected onto the XY plane. Use :func:`plot_world_3d` to show altitude.
    """
    points = _validated_path(path)
    xy_points = [_xy(point) for point in points] if points is not None else None

    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
    else:
        fig = ax.figure

    heights, norm, cmap = _height_mapping(world)

    for obstacle in world.obstacles:
        patch = Rectangle(
            (obstacle.x_min, obstacle.y_min),
            obstacle.width,
            obstacle.length,
            facecolor=cmap(norm(obstacle.height)),
            edgecolor="#263238",
            linewidth=0.65,
            alpha=0.88,
            zorder=2,
        )
        patch.set_gid(f"obstacle-{obstacle.id}")
        ax.add_patch(patch)

    ax.scatter(
        [world.start.x], [world.start.y], marker="*", s=180,
        c="#16803c", edgecolors="white", linewidths=0.9,
        label="Start", zorder=5,
    )

    for index, site in enumerate(world.delivery_points):
        if show_delivery_zones:
            ax.add_patch(Circle(
                (site.position.x, site.position.y), site.radius,
                facecolor="#e53935", edgecolor="#b71c1c",
                linewidth=0.8, alpha=0.12, zorder=1,
            ))
        ax.scatter(
            [site.position.x], [site.position.y], marker="D", s=48,
            c="#d32f2f", edgecolors="white", linewidths=0.7,
            label="Delivery site" if index == 0 else None, zorder=5,
        )
        ax.annotate(
            str(site.id), (site.position.x, site.position.y),
            xytext=(4, 4), textcoords="offset points",
            fontsize=7, color="#7f1d1d", zorder=6,
        )

    if xy_points is not None:
        xs, ys = zip(*xy_points)
        ax.plot(
            xs, ys, color="#1565c0", linewidth=2.0, linestyle="--",
            marker="o", markersize=3.5, label="Path", zorder=4,
        )

    ax.set_xlim(0.0, world.size_x)
    ax.set_ylim(0.0, world.size_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.45, zorder=0)
    ax.set_title(title or f"World map — {world.difficulty} | seed {world.seed}")

    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", framealpha=0.92)

    if show_colorbar and heights:
        mappable = ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array(heights)
        fig.colorbar(mappable, ax=ax, label="Obstacle height (m)", shrink=0.82)

    return fig, ax


def _cuboid_faces(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
) -> list[list[tuple[float, float, float]]]:
    """Return the six rectangular faces of an axis-aligned cuboid."""
    v = [
        (x_min, y_min, z_min),
        (x_max, y_min, z_min),
        (x_max, y_max, z_min),
        (x_min, y_max, z_min),
        (x_min, y_min, z_max),
        (x_max, y_min, z_max),
        (x_max, y_max, z_max),
        (x_min, y_max, z_max),
    ]
    return [
        [v[0], v[1], v[2], v[3]],  # bottom
        [v[4], v[5], v[6], v[7]],  # top
        [v[0], v[1], v[5], v[4]],  # front
        [v[1], v[2], v[6], v[5]],  # right
        [v[2], v[3], v[7], v[6]],  # back
        [v[3], v[0], v[4], v[7]],  # left
    ]


def plot_world_3d(
    world: WorldMap,
    path: Sequence[PathPoint] | None = None,
    *,
    ax: Axes3D | None = None,
    show_delivery_zones: bool = True,
    show_colorbar: bool = True,
    show_max_altitude: bool = True,
    title: str | None = None,
    elev: float = 27.0,
    azim: float = -58.0,
) -> tuple[Figure, Axes3D]:
    """Draw a 2.5D view with extruded obstacles and true path altitude.

    The maximum-altitude reference is read from ``world.max_altitude``; it is
    not hardcoded. Obstacle geometry is represented by axis-aligned cuboids.
    """
    points = _validated_path(path)
    xyz_points = [_xyz(point) for point in points] if points is not None else None

    if ax is None:
        fig = plt.figure(figsize=(12, 8), constrained_layout=True)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    heights, norm, cmap = _height_mapping(world)

    # Ground plane sits just below z=0 so the ground-level markers remain clear.
    ground = Poly3DCollection(
        [[
            (0.0, 0.0, -0.02),
            (world.size_x, 0.0, -0.02),
            (world.size_x, world.size_y, -0.02),
            (0.0, world.size_y, -0.02),
        ]],
        facecolors="#e9eef2",
        edgecolors="#aab4bd",
        linewidths=0.6,
        alpha=0.22,
    )
    ax.add_collection3d(ground)

    for obstacle in world.obstacles:
        face_color = cmap(norm(obstacle.height))
        solid = Poly3DCollection(
            _cuboid_faces(
                obstacle.x_min, obstacle.x_max,
                obstacle.y_min, obstacle.y_max,
                obstacle.base_z, obstacle.top_z,
            ),
            facecolors=[face_color] * 6,
            edgecolors="#263238",
            linewidths=0.55,
            alpha=0.92,
        )
        solid.set_gid(f"obstacle-{obstacle.id}")
        ax.add_collection3d(solid)

    if show_max_altitude:
        altitude = float(world.max_altitude)
        x_grid, y_grid = np.meshgrid(
            [0.0, world.size_x], [0.0, world.size_y]
        )
        z_grid = np.full_like(x_grid, altitude, dtype=float)
        ax.plot_surface(
            x_grid,
            y_grid,
            z_grid,
            color="#ff9800",
            alpha=0.16,
            linewidth=0,
            shade=False,
        )
        ax.text(
            world.size_x * 0.98,
            world.size_y * 0.98,
            altitude,
            f"Z limit: {altitude:g} m",
            color="#a85d00",
            fontsize=8,
            ha="right",
        )

    if show_delivery_zones:
        angles = np.linspace(0.0, 2.0 * np.pi, 49)
        for site in world.delivery_points:
            ring = [
                (
                    site.position.x + site.radius * float(np.cos(angle)),
                    site.position.y + site.radius * float(np.sin(angle)),
                    0.035,
                )
                for angle in angles
            ]
            ax.add_collection3d(Poly3DCollection(
                [ring],
                facecolors="#e53935",
                edgecolors="#b71c1c",
                linewidths=0.65,
                alpha=0.13,
            ))

    ax.scatter(
        [world.start.x], [world.start.y], [0.12],
        marker="*", s=190, c="#16803c", edgecolors="white",
        linewidths=0.8, label="Start", depthshade=False,
    )

    for index, site in enumerate(world.delivery_points):
        ax.scatter(
            [site.position.x], [site.position.y], [0.14],
            marker="D", s=42, c="#d32f2f", edgecolors="white",
            linewidths=0.6, label="Delivery site" if index == 0 else None,
            depthshade=False,
        )
        ax.text(
            site.position.x, site.position.y, 0.22, str(site.id),
            fontsize=7, color="#7f1d1d",
        )

    if xyz_points is not None:
        xs, ys, zs = zip(*xyz_points)
        ax.plot(
            xs, ys, zs,
            color="#1565c0", linewidth=2.0, linestyle="--",
            marker="o", markersize=3.0, label="Path",
        )

    obstacle_top = max((obstacle.top_z for obstacle in world.obstacles), default=0.0)
    path_top = max((point[2] for point in xyz_points), default=0.0) if xyz_points else 0.0
    z_reference = max(float(world.max_altitude), float(obstacle_top), float(path_top), 1.0)
    ax.set_xlim(0.0, world.size_x)
    ax.set_ylim(0.0, world.size_y)
    ax.set_zlim(0.0, z_reference * 1.10)
    ax.set_box_aspect((world.size_x, world.size_y, z_reference * 1.10))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X (m)", labelpad=8)
    ax.set_ylabel("Y (m)", labelpad=8)
    ax.set_zlabel("Altitude Z (m)", labelpad=6)
    ax.set_title(title or f"World map — {world.difficulty} | seed {world.seed}", pad=18)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)

    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper left", framealpha=0.9)

    if show_colorbar and heights:
        mappable = ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array(heights)
        fig.colorbar(mappable, ax=ax, label="Obstacle height (m)", shrink=0.66, pad=0.10)

    return fig, ax


def save_world_visualization(
    world: WorldMap,
    output_path: str | Path,
    path: Sequence[PathPoint] | None = None,
    *,
    dpi: int = 150,
    view: Literal["2d", "3d"] = "3d",
) -> Path:
    """Save a world image (3D by default; use ``view='2d'`` for top-down)."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if view == "3d":
        fig, _ = plot_world_3d(world, path=path)
    elif view == "2d":
        fig, _ = plot_world(world, path=path)
    else:
        raise ValueError("view must be either '2d' or '3d'")

    try:
        fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)

    return destination
