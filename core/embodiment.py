"""
core/embodiment.py

Data objects of embodiment:
- EmbodimentConditions: the real context the module must assimilate.
- MorphogeneticField: what the vector becomes before it becomes a body.
- GrowthInstruction: the final instruction for the simulator, with an
  explicit split into the living inner structure and the non-living shell.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cloud_dna import Level


@dataclass(frozen=True)
class EmbodimentConditions:
    available_materials: dict = field(default_factory=lambda: {"concrete": 0.8, "steel": 0.6})
    environmental_stress: float = 0.3      # 0..1, weather, loads, damage risk
    human_demand: float = 0.7              # 0..1, how much the human needs this object
    temperature: float = 20.0              # deg C (stored, not used yet in v0.5)
    humidity: float = 0.5                  # 0..1 (stored, not used yet in v0.5)
    grid_size: int = 64                    # size of the 2D world
    hierarchy_pressure: dict = field(default_factory=lambda: {
        Level.STREET: 0.3, Level.DISTRICT: 0.2, Level.CITY: 0.2, Level.NOOSPHERE: 0.1})

    def __post_init__(self) -> None:
        for name in ("environmental_stress", "human_demand", "humidity"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if not self.available_materials:
            raise ValueError("At least one material must be available")
        if self.grid_size < 16:
            raise ValueError("grid_size must be at least 16")


@dataclass
class MorphogeneticField:
    depth: np.ndarray            # 1 at the center, 0 on the boundary, < 0 outside the body
    pattern: np.ndarray          # reaction-diffusion pattern 0..1 (internal organisation)
    tension: np.ndarray          # 0..1, where the object "wants" to grow or repair
    differentiation: np.ndarray  # 0..1, how alive each point is (0 in the shell)


@dataclass
class GrowthInstruction:
    field: MorphogeneticField
    body_mask: np.ndarray        # where the object exists at all
    inner_mask: np.ndarray       # living inner structure
    shell_mask: np.ndarray       # non-living shell ("cornea": walls, roof, road surface)
    growth_map: np.ndarray       # growth speed per cell
    healing_map: np.ndarray      # healing priority per cell, 0..1
    parameters: dict             # every number the module decided, for transparency
