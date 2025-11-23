# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom terrain generators for Isaac Lab.

This module provides custom terrain generation functions for robot simulation,
including maze-like mountain terrains for quadruped locomotion testing.
"""

from .maze_mountain_terrain import (
    MazeMountainTerrainCfg,
    MazeMountainTerrainGeneratorCfg,
    maze_mountain_terrain,
    get_anymal_maze_mountain_terrain_cfg,
)

__all__ = [
    "MazeMountainTerrainCfg",
    "MazeMountainTerrainGeneratorCfg",
    "maze_mountain_terrain",
    "get_anymal_maze_mountain_terrain_cfg",
]
