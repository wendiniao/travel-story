# Maze Mountain Terrain for Isaac Lab

Custom terrain generator for Isaac Lab featuring maze-like structures on mountainous terrain, designed for ANYmal quadruped robot locomotion testing.

## Features

- **Procedural Maze Generation**: Uses recursive backtracking algorithm to create navigable mazes
- **Mountain Terrain**: Multi-peak Gaussian mountains with configurable roughness
- **Perlin-like Noise**: Adds realistic surface detail and variation
- **Curriculum Learning**: Progressive difficulty levels from easy to expert
- **ANYmal Optimized**: Pre-configured settings for ANYmal-D robot testing

## Project Structure

```
travel-story/
├── terrains/
│   ├── __init__.py
│   └── maze_mountain_terrain.py    # Main terrain generator
├── configs/
│   ├── __init__.py
│   └── anymal_maze_mountain_cfg.py # ANYmal environment configs
└── README.md
```

## Installation

1. Ensure Isaac Lab is installed and configured
2. Add this directory to your Python path or install as a package

```bash
export PYTHONPATH="${PYTHONPATH}:/path/to/travel-story"
```

## Usage

### Basic Terrain Generation

```python
from terrains import MazeMountainTerrainCfg, maze_mountain_terrain

# Create terrain configuration
cfg = MazeMountainTerrainCfg(
    size=(8.0, 8.0),
    maze_cell_size=1.5,
    wall_height=0.8,
    mountain_height=2.0,
    difficulty=0.5,
)

# Generate terrain meshes
meshes, origin = maze_mountain_terrain(difficulty=0.5, cfg=cfg)
```

### ANYmal Environment Setup

```python
from configs import AnymalMazeMountainEnvCfg, AnymalMazeMountainPPOCfg

# Create environment configuration
env_cfg = AnymalMazeMountainEnvCfg()

# Create PPO training configuration
ppo_cfg = AnymalMazeMountainPPOCfg()

# Use with Isaac Lab's ManagerBasedRLEnv
# env = ManagerBasedRLEnv(cfg=env_cfg)
```

### Integration with Isaac Lab Terrain Importer

```python
from omni.isaac.lab.terrains import TerrainImporter, TerrainImporterCfg
from terrains import get_anymal_maze_mountain_terrain_cfg

# Get terrain configuration
terrain_cfg = get_anymal_maze_mountain_terrain_cfg()

# Create terrain importer configuration
importer_cfg = TerrainImporterCfg(
    terrain_type="trimesh",
    terrain_generator=terrain_cfg,
)

# Import terrain
terrain_importer = TerrainImporter(importer_cfg)
```

## Configuration Parameters

### MazeMountainTerrainCfg

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `maze_cell_size` | float | 1.5 | Size of each maze cell (meters) |
| `wall_height` | float | 0.8 | Height of maze walls (meters) |
| `wall_thickness` | float | 0.15 | Thickness of walls (meters) |
| `maze_complexity` | float | 0.75 | Maze complexity (0-1) |
| `maze_density` | float | 0.75 | Maze density (0-1) |
| `mountain_height` | float | 2.0 | Maximum mountain height (meters) |
| `mountain_roughness` | float | 0.3 | Surface roughness (0-1) |
| `num_mountain_peaks` | int | 4 | Number of mountain peaks |
| `difficulty` | float | 0.5 | Overall difficulty (0-1) |
| `gap_probability` | float | 0.2 | Probability of wall gaps |

### Difficulty Levels

The terrain supports four pre-configured difficulty levels:

1. **Easy** (0.3): Wide corridors, low walls, gentle slopes
2. **Medium** (0.5): Standard maze, moderate walls and mountains
3. **Hard** (0.7): Narrow paths, tall walls, steep terrain
4. **Expert** (0.9): Complex maze, maximum difficulty

## Testing Standalone

```bash
cd travel-story
python -m terrains.maze_mountain_terrain
```

This will generate a test terrain and export it to `maze_mountain_terrain_test.obj` for visualization.

## ANYmal Robot Parameters

The configuration is optimized for ANYmal-D with:
- Standing height: ~0.6m
- Step height capability: ~0.3m
- Maximum slope: ~45 degrees

## License

BSD-3-Clause
