from __future__ import annotations


def slice_work_items(items: list, rank: int, world_size: int) -> list:
    if world_size <= 0:
        raise ValueError("world_size must be > 0")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    return items[rank::world_size]
