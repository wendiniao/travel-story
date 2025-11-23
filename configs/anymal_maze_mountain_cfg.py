# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal robot configuration for maze mountain terrain navigation.

This module provides environment and training configurations for
ANYmal quadruped robot locomotion on maze mountain terrains.
"""

from __future__ import annotations

from omni.isaac.lab.utils import configclass

# Import terrain configuration
import sys
sys.path.insert(0, "..")
from terrains import MazeMountainTerrainCfg, get_anymal_maze_mountain_terrain_cfg


@configclass
class AnymalMazeMountainEnvCfg:
    """Configuration for ANYmal robot on maze mountain terrain environment.

    This configuration is designed to test and train ANYmal's locomotion
    capabilities on challenging maze-like mountain terrains.
    """

    # Environment settings
    num_envs: int = 4096
    """Number of parallel environments. Default is 4096."""

    env_spacing: float = 3.0
    """Spacing between environments in meters. Default is 3.0."""

    episode_length_s: float = 20.0
    """Episode length in seconds. Default is 20.0."""

    # Terrain configuration
    terrain = get_anymal_maze_mountain_terrain_cfg()

    # Robot configuration
    robot_cfg: dict = {
        "name": "anymal_d",
        "spawn": {
            "pos": (0.0, 0.0, 0.6),
            "rot": (1.0, 0.0, 0.0, 0.0),
        },
        "init_state": {
            "pos": (0.0, 0.0, 0.6),
            "rot": (1.0, 0.0, 0.0, 0.0),
            "lin_vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "joint_pos": {
                ".*HAA": 0.0,  # Hip abduction/adduction
                ".*HFE": 0.4,  # Hip flexion/extension
                ".*KFE": -0.8,  # Knee flexion/extension
            },
            "joint_vel": {
                ".*": 0.0,
            },
        },
    }

    # Observation configuration
    observations: dict = {
        "policy": {
            "enable_corruption": True,
            "base_lin_vel": {"scale": 2.0, "noise": 0.1},
            "base_ang_vel": {"scale": 0.25, "noise": 0.05},
            "projected_gravity": {"noise": 0.025},
            "joint_pos": {"scale": 1.0, "noise": 0.01},
            "joint_vel": {"scale": 0.05, "noise": 0.01},
            "last_action": {},
            "height_scan": {
                "scale": 1.0,
                "noise": 0.1,
                "num_points": 187,
            },
        },
    }

    # Action configuration
    actions: dict = {
        "joint_pos": {
            "asset_name": "robot",
            "joint_names": [".*"],
            "scale": 0.5,
            "offset": 0.0,
        },
    }

    # Reward configuration
    rewards: dict = {
        # Forward velocity tracking
        "track_lin_vel_xy": {
            "weight": 1.5,
            "params": {"std": 0.25},
        },
        # Angular velocity tracking
        "track_ang_vel_z": {
            "weight": 0.75,
            "params": {"std": 0.25},
        },
        # Penalties
        "lin_vel_z": {"weight": -2.0},
        "ang_vel_xy": {"weight": -0.05},
        "torques": {"weight": -0.00002},
        "joint_acc": {"weight": -2.5e-7},
        "action_rate": {"weight": -0.01},
        "feet_air_time": {
            "weight": 0.125,
            "params": {"threshold": 0.5},
        },
        "collision": {"weight": -1.0},
        "termination": {"weight": -200.0},
        # Maze navigation bonus
        "progress_towards_goal": {"weight": 0.5},
    }

    # Termination conditions
    terminations: dict = {
        "time_out": True,
        "base_contact": {
            "body_names": ["base"],
        },
        "bad_orientation": {
            "max_angle": 1.0,  # radians
        },
    }

    # Curriculum settings
    curriculum: dict = {
        "terrain_levels": {
            "num_levels": 10,
            "initial_level": 0,
            "success_threshold": 0.8,
            "increase_rate": 0.1,
        },
        "command_ranges": {
            "lin_vel_x": [0.0, 1.5],
            "lin_vel_y": [-0.5, 0.5],
            "ang_vel_z": [-1.0, 1.0],
        },
    }


@configclass
class AnymalMazeMountainPPOCfg:
    """PPO training configuration for ANYmal on maze mountain terrain.

    Optimized hyperparameters for training robust locomotion policies
    on challenging terrain.
    """

    # Algorithm settings
    algorithm: str = "PPO"

    # Network architecture
    policy_network: dict = {
        "class_name": "ActorCritic",
        "hidden_dims": [512, 256, 128],
        "activation": "ELU",
        "init_noise_std": 1.0,
    }

    # Training parameters
    learning_rate: float = 1e-3
    """Learning rate for optimizer. Default is 1e-3."""

    num_steps_per_env: int = 24
    """Number of steps per environment per update. Default is 24."""

    max_iterations: int = 10000
    """Maximum training iterations. Default is 10000."""

    # PPO specific
    gamma: float = 0.99
    """Discount factor. Default is 0.99."""

    lam: float = 0.95
    """GAE lambda parameter. Default is 0.95."""

    entropy_coef: float = 0.01
    """Entropy coefficient for exploration. Default is 0.01."""

    clip_param: float = 0.2
    """PPO clipping parameter. Default is 0.2."""

    num_epochs: int = 5
    """Number of optimization epochs per update. Default is 5."""

    num_mini_batches: int = 4
    """Number of mini-batches per epoch. Default is 4."""

    # Value function
    value_loss_coef: float = 1.0
    """Value loss coefficient. Default is 1.0."""

    max_grad_norm: float = 1.0
    """Maximum gradient norm for clipping. Default is 1.0."""

    # Schedule
    schedule: str = "adaptive"
    """Learning rate schedule type. Default is 'adaptive'."""

    desired_kl: float = 0.01
    """Desired KL divergence for adaptive schedule. Default is 0.01."""

    # Logging
    log_interval: int = 10
    """Logging interval in iterations. Default is 10."""

    save_interval: int = 500
    """Model save interval in iterations. Default is 500."""


# Example usage function
def create_anymal_maze_mountain_env():
    """Create ANYmal environment with maze mountain terrain.

    Returns:
        Configured environment for ANYmal locomotion training.

    Example:
        >>> from configs.anymal_maze_mountain_cfg import create_anymal_maze_mountain_env
        >>> env = create_anymal_maze_mountain_env()
        >>> obs = env.reset()
    """
    # This would be implemented with actual Isaac Lab imports
    # from omni.isaac.lab.envs import ManagerBasedRLEnv

    env_cfg = AnymalMazeMountainEnvCfg()
    ppo_cfg = AnymalMazeMountainPPOCfg()

    # Return configurations for environment creation
    return {
        "env_cfg": env_cfg,
        "train_cfg": ppo_cfg,
    }


if __name__ == "__main__":
    """Print configuration summary."""
    env_cfg = AnymalMazeMountainEnvCfg()
    ppo_cfg = AnymalMazeMountainPPOCfg()

    print("=" * 60)
    print("ANYmal Maze Mountain Environment Configuration")
    print("=" * 60)
    print(f"Number of environments: {env_cfg.num_envs}")
    print(f"Episode length: {env_cfg.episode_length_s}s")
    print(f"Environment spacing: {env_cfg.env_spacing}m")
    print()
    print("Terrain Configuration:")
    for key, value in env_cfg.terrain.items():
        if key != "sub_terrains":
            print(f"  {key}: {value}")
    print()
    print("Sub-terrains:")
    for name, cfg in env_cfg.terrain.get("sub_terrains", {}).items():
        print(f"  - {name}: {cfg.get('proportion', 'N/A')} proportion")
    print()
    print("=" * 60)
    print("PPO Training Configuration")
    print("=" * 60)
    print(f"Learning rate: {ppo_cfg.learning_rate}")
    print(f"Max iterations: {ppo_cfg.max_iterations}")
    print(f"Gamma: {ppo_cfg.gamma}")
    print(f"Lambda: {ppo_cfg.lam}")
    print(f"Clip param: {ppo_cfg.clip_param}")
