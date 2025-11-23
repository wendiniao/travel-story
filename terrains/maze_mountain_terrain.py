# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Maze Mountain Terrain Generator for Isaac Lab.

This module provides terrain generation for a maze-like structure on mountainous terrain,
designed for ANYmal robot locomotion testing and navigation challenges.
"""

from __future__ import annotations

import numpy as np
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from omni.isaac.lab.terrains.trimesh.mesh_terrains_cfg import MeshTerrainBaseCfg
from omni.isaac.lab.terrains.terrain_generator_cfg import SubTerrainBaseCfg
from omni.isaac.lab.terrains.trimesh.utils import make_plane
from omni.isaac.lab.utils import configclass

if TYPE_CHECKING:
    from omni.isaac.lab.terrains.terrain_generator import TerrainGenerator

import trimesh


@configclass
class MazeMountainTerrainCfg(MeshTerrainBaseCfg):
    """Configuration for maze mountain terrain.

    This terrain combines a maze structure with mountain-like elevation changes,
    providing a challenging environment for quadruped robots like ANYmal.
    """

    function = "maze_mountain_terrain"

    # Maze parameters
    maze_cell_size: float = 1.5
    """Size of each maze cell in meters. Default is 1.5m."""

    wall_height: float = 0.8
    """Height of maze walls in meters. Default is 0.8m."""

    wall_thickness: float = 0.15
    """Thickness of maze walls in meters. Default is 0.15m."""

    maze_complexity: float = 0.75
    """Complexity of the maze (0-1). Higher values create more walls. Default is 0.75."""

    maze_density: float = 0.75
    """Density of the maze (0-1). Higher values create more corridors. Default is 0.75."""

    # Mountain parameters
    mountain_height: float = 2.0
    """Maximum height of mountain terrain in meters. Default is 2.0m."""

    mountain_roughness: float = 0.3
    """Roughness of the mountain surface (0-1). Default is 0.3."""

    num_mountain_peaks: int = 4
    """Number of mountain peaks to generate. Default is 4."""

    mountain_noise_scale: float = 0.1
    """Scale of noise added to mountain surface. Default is 0.1."""

    # Terrain parameters
    platform_width: float = 1.5
    """Width of the starting/ending platforms. Default is 1.5m."""

    border_width: float = 0.0
    """Width of border around terrain. Default is 0.0m."""

    # Difficulty settings
    difficulty: float = 0.5
    """Overall difficulty (0-1). Affects wall gaps and terrain steepness. Default is 0.5."""

    gap_probability: float = 0.2
    """Probability of creating gaps in walls for navigation. Default is 0.2."""


def maze_mountain_terrain(
    difficulty: float,
    cfg: MazeMountainTerrainCfg,
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a maze mountain terrain mesh.

    This function creates a combined terrain featuring:
    1. A procedurally generated maze structure
    2. Mountain-like elevation with multiple peaks
    3. Configurable difficulty and complexity

    Args:
        difficulty: Difficulty level from 0 (easy) to 1 (hard).
        cfg: Configuration for the maze mountain terrain.

    Returns:
        A tuple containing:
            - List of trimesh meshes representing the terrain
            - Origin of the terrain as a numpy array [x, y, z]
    """
    # Adjust parameters based on difficulty
    effective_wall_height = cfg.wall_height * (0.5 + 0.5 * difficulty)
    effective_mountain_height = cfg.mountain_height * (0.3 + 0.7 * difficulty)
    effective_roughness = cfg.mountain_roughness * (0.5 + 0.5 * difficulty)

    # Calculate terrain dimensions
    terrain_size = (cfg.size[0], cfg.size[1])
    resolution = int(max(terrain_size) / 0.05)  # 5cm resolution

    # Generate height map
    height_map = _generate_mountain_heightmap(
        terrain_size,
        resolution,
        effective_mountain_height,
        cfg.num_mountain_peaks,
        effective_roughness,
        cfg.mountain_noise_scale,
    )

    # Create base terrain mesh from height map
    base_mesh = _heightmap_to_mesh(height_map, terrain_size, resolution)

    # Generate maze walls
    maze_meshes = _generate_maze_walls(
        terrain_size,
        cfg.maze_cell_size,
        effective_wall_height,
        cfg.wall_thickness,
        cfg.maze_complexity,
        cfg.maze_density,
        cfg.gap_probability,
        height_map,
        resolution,
    )

    # Add platform at start
    platform_mesh = _create_platform(
        cfg.platform_width,
        cfg.platform_width,
        0.1,  # Platform height
        position=(-terrain_size[0] / 2 + cfg.platform_width / 2, 0, 0),
    )

    # Combine all meshes
    all_meshes = [base_mesh] + maze_meshes + [platform_mesh]

    # Calculate origin (center bottom of terrain)
    origin = np.array([terrain_size[0] / 2, terrain_size[1] / 2, 0.0])

    return all_meshes, origin


def _generate_mountain_heightmap(
    terrain_size: tuple[float, float],
    resolution: int,
    max_height: float,
    num_peaks: int,
    roughness: float,
    noise_scale: float,
) -> np.ndarray:
    """Generate a mountain-like height map using Gaussian peaks and Perlin-like noise.

    Args:
        terrain_size: Size of terrain (width, length) in meters.
        resolution: Number of samples per dimension.
        max_height: Maximum peak height in meters.
        num_peaks: Number of mountain peaks.
        roughness: Surface roughness factor.
        noise_scale: Scale of surface noise.

    Returns:
        2D numpy array of height values.
    """
    x = np.linspace(0, terrain_size[0], resolution)
    y = np.linspace(0, terrain_size[1], resolution)
    xx, yy = np.meshgrid(x, y)

    height_map = np.zeros((resolution, resolution))

    # Add Gaussian peaks for mountains
    np.random.seed(42)  # For reproducibility
    for _ in range(num_peaks):
        # Random peak position (avoid edges)
        px = np.random.uniform(terrain_size[0] * 0.2, terrain_size[0] * 0.8)
        py = np.random.uniform(terrain_size[1] * 0.2, terrain_size[1] * 0.8)

        # Random peak height and width
        peak_height = np.random.uniform(max_height * 0.5, max_height)
        sigma_x = np.random.uniform(terrain_size[0] * 0.15, terrain_size[0] * 0.3)
        sigma_y = np.random.uniform(terrain_size[1] * 0.15, terrain_size[1] * 0.3)

        # Add Gaussian peak
        gaussian = peak_height * np.exp(
            -((xx - px) ** 2 / (2 * sigma_x**2) + (yy - py) ** 2 / (2 * sigma_y**2))
        )
        height_map += gaussian

    # Add multi-scale noise for roughness
    for octave in range(4):
        freq = 2**octave
        amplitude = roughness / (2**octave)
        noise = _generate_perlin_noise(resolution, resolution, freq * 4)
        height_map += noise * amplitude * max_height * 0.2

    # Add fine surface noise
    fine_noise = np.random.randn(resolution, resolution) * noise_scale
    height_map += fine_noise

    # Ensure minimum height is 0
    height_map = np.maximum(height_map, 0)

    return height_map


def _generate_perlin_noise(width: int, height: int, scale: int) -> np.ndarray:
    """Generate simple Perlin-like noise.

    Args:
        width: Width of noise array.
        height: Height of noise array.
        scale: Scale factor for noise frequency.

    Returns:
        2D numpy array of noise values between -1 and 1.
    """
    def lerp(a, b, t):
        return a + t * (b - a)

    def fade(t):
        return t * t * t * (t * (t * 6 - 15) + 10)

    # Generate random gradients
    angles = np.random.rand(scale + 1, scale + 1) * 2 * np.pi
    gradients_x = np.cos(angles)
    gradients_y = np.sin(angles)

    # Create coordinate grids
    x = np.linspace(0, scale, width, endpoint=False)
    y = np.linspace(0, scale, height, endpoint=False)
    xx, yy = np.meshgrid(x, y)

    # Get integer and fractional parts
    x0 = xx.astype(int)
    y0 = yy.astype(int)
    x1 = x0 + 1
    y1 = y0 + 1

    # Ensure indices are within bounds
    x0 = np.clip(x0, 0, scale - 1)
    x1 = np.clip(x1, 0, scale)
    y0 = np.clip(y0, 0, scale - 1)
    y1 = np.clip(y1, 0, scale)

    # Get fractional parts
    fx = xx - x0
    fy = yy - y0

    # Calculate dot products
    def dot_grid_gradient(ix, iy, x, y):
        gx = gradients_x[iy, ix]
        gy = gradients_y[iy, ix]
        dx = x - ix
        dy = y - iy
        return dx * gx + dy * gy

    n00 = dot_grid_gradient(x0, y0, xx, yy)
    n10 = dot_grid_gradient(x1, y0, xx, yy)
    n01 = dot_grid_gradient(x0, y1, xx, yy)
    n11 = dot_grid_gradient(x1, y1, xx, yy)

    # Interpolate
    u = fade(fx)
    v = fade(fy)

    nx0 = lerp(n00, n10, u)
    nx1 = lerp(n01, n11, u)
    nxy = lerp(nx0, nx1, v)

    return nxy


def _heightmap_to_mesh(
    height_map: np.ndarray,
    terrain_size: tuple[float, float],
    resolution: int,
) -> trimesh.Trimesh:
    """Convert a height map to a trimesh mesh.

    Args:
        height_map: 2D array of height values.
        terrain_size: Size of terrain (width, length) in meters.
        resolution: Resolution of the height map.

    Returns:
        Trimesh mesh of the terrain surface.
    """
    # Create vertex coordinates
    x = np.linspace(0, terrain_size[0], resolution)
    y = np.linspace(0, terrain_size[1], resolution)
    xx, yy = np.meshgrid(x, y)

    # Flatten and combine into vertices
    vertices = np.column_stack([
        xx.flatten(),
        yy.flatten(),
        height_map.flatten()
    ])

    # Create faces (two triangles per grid cell)
    faces = []
    for i in range(resolution - 1):
        for j in range(resolution - 1):
            # Vertex indices
            v0 = i * resolution + j
            v1 = v0 + 1
            v2 = v0 + resolution
            v3 = v2 + 1

            # Two triangles per quad
            faces.append([v0, v2, v1])
            faces.append([v1, v2, v3])

    faces = np.array(faces)

    # Create mesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.fix_normals()

    return mesh


def _generate_maze_walls(
    terrain_size: tuple[float, float],
    cell_size: float,
    wall_height: float,
    wall_thickness: float,
    complexity: float,
    density: float,
    gap_probability: float,
    height_map: np.ndarray,
    resolution: int,
) -> list[trimesh.Trimesh]:
    """Generate maze wall meshes positioned on the terrain.

    Args:
        terrain_size: Size of terrain (width, length) in meters.
        cell_size: Size of each maze cell.
        wall_height: Height of walls.
        wall_thickness: Thickness of walls.
        complexity: Maze complexity (0-1).
        density: Maze density (0-1).
        gap_probability: Probability of gaps in walls.
        height_map: Terrain height map for wall placement.
        resolution: Height map resolution.

    Returns:
        List of trimesh wall meshes.
    """
    # Calculate maze dimensions
    num_cells_x = int(terrain_size[0] / cell_size)
    num_cells_y = int(terrain_size[1] / cell_size)

    # Ensure odd dimensions for proper maze generation
    num_cells_x = num_cells_x // 2 * 2 + 1
    num_cells_y = num_cells_y // 2 * 2 + 1

    # Generate maze using recursive backtracking
    maze = _generate_maze_pattern(num_cells_x, num_cells_y, complexity, density)

    wall_meshes = []

    # Create walls based on maze pattern
    for i in range(num_cells_x):
        for j in range(num_cells_y):
            if maze[i, j] == 1:  # Wall cell
                # Skip some walls randomly for navigation gaps
                if np.random.random() < gap_probability:
                    continue

                # Calculate wall position in world coordinates
                wall_x = i * cell_size + cell_size / 2
                wall_y = j * cell_size + cell_size / 2

                # Get terrain height at this position
                hmap_x = int(wall_x / terrain_size[0] * (resolution - 1))
                hmap_y = int(wall_y / terrain_size[1] * (resolution - 1))
                hmap_x = np.clip(hmap_x, 0, resolution - 1)
                hmap_y = np.clip(hmap_y, 0, resolution - 1)
                base_height = height_map[hmap_y, hmap_x]

                # Create wall mesh
                wall = _create_wall_block(
                    cell_size * 0.9,  # Slightly smaller than cell
                    cell_size * 0.9,
                    wall_height,
                    position=(wall_x, wall_y, base_height),
                )
                wall_meshes.append(wall)

    return wall_meshes


def _generate_maze_pattern(
    width: int,
    height: int,
    complexity: float,
    density: float,
) -> np.ndarray:
    """Generate a maze pattern using recursive backtracking algorithm.

    Args:
        width: Maze width in cells.
        height: Maze height in cells.
        complexity: Maze complexity (0-1).
        density: Maze density (0-1).

    Returns:
        2D numpy array where 1 = wall, 0 = path.
    """
    # Adjust shape based on complexity
    shape = ((height // 2) * 2 + 1, (width // 2) * 2 + 1)

    # Adjust complexity and density
    complexity = int(complexity * (5 * (shape[0] + shape[1])))
    density = int(density * ((shape[0] // 2) * (shape[1] // 2)))

    # Initialize maze with all walls
    maze = np.zeros(shape, dtype=bool)

    # Fill borders
    maze[0, :] = maze[-1, :] = 1
    maze[:, 0] = maze[:, -1] = 1

    # Create maze using modified Prim's algorithm
    for _ in range(density):
        x = np.random.randint(0, shape[1] // 2 + 1) * 2
        y = np.random.randint(0, shape[0] // 2 + 1) * 2

        maze[y, x] = 1

        for _ in range(complexity):
            neighbours = []
            if x > 1:
                neighbours.append((y, x - 2))
            if x < shape[1] - 2:
                neighbours.append((y, x + 2))
            if y > 1:
                neighbours.append((y - 2, x))
            if y < shape[0] - 2:
                neighbours.append((y + 2, x))

            if neighbours:
                ny, nx = neighbours[np.random.randint(0, len(neighbours))]
                if maze[ny, nx] == 0:
                    maze[ny, nx] = 1
                    maze[ny + (y - ny) // 2, nx + (x - nx) // 2] = 1
                    x, y = nx, ny

    # Ensure start and end are clear
    maze[1, 1] = 0
    maze[1, 2] = 0
    maze[2, 1] = 0
    maze[-2, -2] = 0
    maze[-2, -3] = 0
    maze[-3, -2] = 0

    return maze.astype(int)


def _create_wall_block(
    width: float,
    length: float,
    height: float,
    position: tuple[float, float, float],
) -> trimesh.Trimesh:
    """Create a wall block mesh.

    Args:
        width: Wall width.
        length: Wall length.
        height: Wall height.
        position: (x, y, z) position of wall center bottom.

    Returns:
        Trimesh box representing the wall.
    """
    wall = trimesh.creation.box(extents=[width, length, height])
    wall.apply_translation([position[0], position[1], position[2] + height / 2])
    return wall


def _create_platform(
    width: float,
    length: float,
    height: float,
    position: tuple[float, float, float],
) -> trimesh.Trimesh:
    """Create a flat platform mesh.

    Args:
        width: Platform width.
        length: Platform length.
        height: Platform height.
        position: (x, y, z) position of platform center.

    Returns:
        Trimesh box representing the platform.
    """
    platform = trimesh.creation.box(extents=[width, length, height])
    platform.apply_translation([position[0], position[1], position[2] + height / 2])
    return platform


# =============================================================================
# Terrain Generator Configuration
# =============================================================================

@configclass
class MazeMountainTerrainGeneratorCfg:
    """Configuration for the maze mountain terrain generator.

    This configuration can be used with Isaac Lab's TerrainImporter
    for robot simulation environments.
    """

    # Terrain type
    terrain_type: Literal["trimesh"] = "trimesh"

    # Curriculum settings
    curriculum: bool = True
    """Whether to use curriculum learning. Default is True."""

    max_init_terrain_level: int = 5
    """Maximum initial terrain difficulty level. Default is 5."""

    # Grid configuration
    num_rows: int = 10
    """Number of terrain rows. Default is 10."""

    num_cols: int = 20
    """Number of terrain columns. Default is 20."""

    # Terrain size
    terrain_size: tuple[float, float] = (8.0, 8.0)
    """Size of each terrain patch (width, length) in meters. Default is (8.0, 8.0)."""

    # Sub-terrain configuration
    sub_terrains: dict = MISSING
    """Dictionary of sub-terrain configurations."""

    @staticmethod
    def get_default_sub_terrains() -> dict:
        """Get default sub-terrain configurations.

        Returns:
            Dictionary of sub-terrain configurations with various difficulties.
        """
        return {
            "maze_mountain_easy": MazeMountainTerrainCfg(
                size=(8.0, 8.0),
                maze_cell_size=2.0,
                wall_height=0.5,
                wall_thickness=0.15,
                maze_complexity=0.5,
                maze_density=0.5,
                mountain_height=1.0,
                mountain_roughness=0.2,
                num_mountain_peaks=2,
                difficulty=0.3,
                gap_probability=0.3,
                proportion=0.2,
            ),
            "maze_mountain_medium": MazeMountainTerrainCfg(
                size=(8.0, 8.0),
                maze_cell_size=1.5,
                wall_height=0.7,
                wall_thickness=0.15,
                maze_complexity=0.65,
                maze_density=0.65,
                mountain_height=1.5,
                mountain_roughness=0.3,
                num_mountain_peaks=3,
                difficulty=0.5,
                gap_probability=0.25,
                proportion=0.3,
            ),
            "maze_mountain_hard": MazeMountainTerrainCfg(
                size=(8.0, 8.0),
                maze_cell_size=1.2,
                wall_height=0.9,
                wall_thickness=0.15,
                maze_complexity=0.8,
                maze_density=0.8,
                mountain_height=2.0,
                mountain_roughness=0.4,
                num_mountain_peaks=4,
                difficulty=0.7,
                gap_probability=0.2,
                proportion=0.3,
            ),
            "maze_mountain_expert": MazeMountainTerrainCfg(
                size=(8.0, 8.0),
                maze_cell_size=1.0,
                wall_height=1.0,
                wall_thickness=0.12,
                maze_complexity=0.9,
                maze_density=0.9,
                mountain_height=2.5,
                mountain_roughness=0.5,
                num_mountain_peaks=5,
                difficulty=0.9,
                gap_probability=0.15,
                proportion=0.2,
            ),
        }


# =============================================================================
# ANYmal Robot Terrain Configuration
# =============================================================================

def get_anymal_maze_mountain_terrain_cfg() -> dict:
    """Get terrain configuration optimized for ANYmal robot testing.

    This configuration provides a progressive difficulty terrain
    suitable for training and testing ANYmal locomotion skills.

    Returns:
        Dictionary configuration for terrain generator.
    """
    return {
        "terrain_type": "trimesh",
        "curriculum": True,
        "max_init_terrain_level": 5,
        "num_rows": 10,
        "num_cols": 20,
        "terrain_size": (8.0, 8.0),
        "horizontal_scale": 0.1,
        "vertical_scale": 0.005,
        "border_size": 0.0,
        "slope_threshold": 0.75,
        "sub_terrains": {
            "flat": {
                "proportion": 0.1,
                "function": "flat_terrain",
            },
            "maze_mountain_easy": {
                "proportion": 0.25,
                "function": "maze_mountain_terrain",
                "maze_cell_size": 2.0,
                "wall_height": 0.5,
                "mountain_height": 1.0,
                "difficulty": 0.3,
            },
            "maze_mountain_medium": {
                "proportion": 0.3,
                "function": "maze_mountain_terrain",
                "maze_cell_size": 1.5,
                "wall_height": 0.7,
                "mountain_height": 1.5,
                "difficulty": 0.5,
            },
            "maze_mountain_hard": {
                "proportion": 0.25,
                "function": "maze_mountain_terrain",
                "maze_cell_size": 1.2,
                "wall_height": 0.9,
                "mountain_height": 2.0,
                "difficulty": 0.7,
            },
            "maze_mountain_expert": {
                "proportion": 0.1,
                "function": "maze_mountain_terrain",
                "maze_cell_size": 1.0,
                "wall_height": 1.0,
                "mountain_height": 2.5,
                "difficulty": 0.9,
            },
        },
    }


# =============================================================================
# Standalone test
# =============================================================================

if __name__ == "__main__":
    """Test terrain generation standalone."""
    print("Testing Maze Mountain Terrain Generator...")

    # Create test configuration
    cfg = MazeMountainTerrainCfg(
        size=(8.0, 8.0),
        maze_cell_size=1.5,
        wall_height=0.8,
        wall_thickness=0.15,
        maze_complexity=0.75,
        maze_density=0.75,
        mountain_height=2.0,
        mountain_roughness=0.3,
        num_mountain_peaks=4,
        difficulty=0.5,
    )

    # Generate terrain
    meshes, origin = maze_mountain_terrain(difficulty=0.5, cfg=cfg)

    print(f"Generated {len(meshes)} meshes")
    print(f"Origin: {origin}")

    # Combine meshes for export
    combined = trimesh.util.concatenate(meshes)
    print(f"Total vertices: {len(combined.vertices)}")
    print(f"Total faces: {len(combined.faces)}")

    # Save for visualization
    combined.export("maze_mountain_terrain_test.obj")
    print("Exported to maze_mountain_terrain_test.obj")
