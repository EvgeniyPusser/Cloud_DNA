"""
sim/body2d.py

Body2D grows a GrowthInstruction step by step on a 2D grid.

Rules (growth and healing are ONE mechanism):
- Life starts from a 3x3 "egg" in the center.
- A cell grows only if a neighbour already has material (> 0.3):
      m += growth_map * (1 - m) + healing_bonus
- Living inner cells grow on their own.
- Shell cells are not alive: a shell cell grows only if a neighbour has
  material > 0.5, i.e. the shell is secreted from the living structure.
- damage() removes material in a disk; healing_map gives damaged living
  cells extra speed. Damage and full recovery are written into CloudDNA.
"""

from __future__ import annotations

import numpy as np

from core.cloud_dna import CloudDNA, Level
from core.embodiment import GrowthInstruction


def neighbour_max(m: np.ndarray) -> np.ndarray:
    return np.maximum.reduce([np.roll(m, 1, 0), np.roll(m, -1, 0), np.roll(m, 1, 1), np.roll(m, -1, 1)])


class Body2D:
    def __init__(self, instruction: GrowthInstruction, dna: CloudDNA) -> None:
        self.ins = instruction
        self.dna = dna
        n = instruction.body_mask.shape[0]
        self.material = np.zeros((n, n))
        c = n // 2
        self.material[c - 1:c + 2, c - 1:c + 2] = instruction.body_mask[c - 1:c + 2, c - 1:c + 2]
        self.wound = np.zeros((n, n), dtype=bool)
        self.step_count = 0
        self.damage_count = 0
        self.healing_count = 0

    def step(self) -> None:
        m = self.material
        near = neighbour_max(m)
        can_grow = (self.ins.inner_mask & (near > 0.3)) | (self.ins.shell_mask & (near > 0.5))
        bonus = np.where(self.wound, 0.25 * self.ins.healing_map, 0.0)
        m = np.where(can_grow, m + (self.ins.growth_map + bonus) * (1 - m), m)
        self.material = np.clip(m, 0, 1) * self.ins.body_mask
        self.step_count += 1
        if self.wound.any() and self.material[self.wound].mean() > 0.9:
            self.wound[:] = False
            self.healing_count += 1
            self.dna.record_experience("healing", Level.OBJECT, "Wound closed",
                                       signal=np.full(len(self.dna.core), 0.3))

    def damage(self, row: int, col: int, radius: int = 6) -> float:
        """Remove material in a disk. Returns the share of the body that was lost."""
        n = self.material.shape[0]
        y, x = np.mgrid[0:n, 0:n]
        disk = ((y - row) ** 2 + (x - col) ** 2 <= radius ** 2) & self.ins.body_mask
        if not disk.any():
            return 0.0
        lost = float(self.material[disk].sum() / max(self.ins.body_mask.sum(), 1))
        self.material[disk] = 0.0
        self.wound |= disk
        self.damage_count += 1
        self.dna.record_experience("damage", Level.OBJECT, f"Damage at ({row}, {col}), r={radius}",
                                   signal=np.full(len(self.dna.core), -min(1.0, 5 * lost)))
        return lost

    def integrity(self) -> float:
        """Mean material over the planned body, 0..1."""
        return float(self.material[self.ins.body_mask].mean())

    def living_material(self) -> float:
        return float(self.material[self.ins.inner_mask].mean()) if self.ins.inner_mask.any() else 0.0

    def shell_material(self) -> float:
        return float(self.material[self.ins.shell_mask].mean()) if self.ins.shell_mask.any() else 0.0
