"""Generate a reproducible image gallery of procedural world maps."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from rescue_run.world.generator import DIFFICULTY_PROFILES, generate_map
from rescue_run.world.tools.visualization import save_world_visualization


def generate_map_gallery(
    output_dir: str | Path,
    *,
    seeds: Iterable[int] = range(20),
    difficulties: Iterable[str] = ("easy", "medium", "hard"),
    size_x: float = 240.0,
    size_y: float = 180.0,
    max_altitude: float | None = None,
    dpi: int = 130,
) -> tuple[Path, ...]:
    """Generate one 2.5D PNG per seed and difficulty.

    By default this creates 20 maps for each official difficulty preset
    (60 images total). When ``max_altitude`` is omitted, the map generator's
    current default is used rather than duplicating it here.
    """
    seed_values = tuple(seeds)
    difficulty_values = tuple(difficulties)

    if not seed_values:
        raise ValueError("At least one seed is required")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("Seeds must be unique to avoid overwriting gallery images")
    if not difficulty_values:
        raise ValueError("At least one difficulty is required")
    if len(set(difficulty_values)) != len(difficulty_values):
        raise ValueError("Difficulty names must be unique")

    unknown = set(difficulty_values) - set(DIFFICULTY_PROFILES)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown difficulty level(s): {names}")

    root = Path(output_dir)
    saved: list[Path] = []

    for difficulty in difficulty_values:
        difficulty_dir = root / difficulty
        difficulty_dir.mkdir(parents=True, exist_ok=True)

        for seed in seed_values:
            generator_kwargs = {
                "seed": seed,
                "difficulty": difficulty,
                "size_x": size_x,
                "size_y": size_y,
            }
            if max_altitude is not None:
                generator_kwargs["max_altitude"] = max_altitude

            world = generate_map(**generator_kwargs)
            image_path = difficulty_dir / f"map_seed_{seed:03d}.png"
            save_world_visualization(world, image_path, dpi=dpi)
            saved.append(image_path)

    return tuple(saved)
