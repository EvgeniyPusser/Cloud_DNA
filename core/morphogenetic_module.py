"""
core/morphogenetic_module.py

MorphogeneticModule: translates the CloudDNA vector + real conditions into a
GrowthInstruction. Universal module (one for all types in v0.5).

How the vector is read (gene groups, 64 genes):
    genes 0-7    shape: base radius, 3 lobes with phases, elongation
    genes 8-9    character of internal organisation (reaction-diffusion F, k)
    genes 16     shell tendency (how thick the non-living shell is)
    genes 17     growth temper (fast or careful growth)
    genes 24-27  sensitivity to street, district, city, noosphere
    genes 32-63  16 seed points of the internal pattern (x, y pairs)
Every gene is passed through s(g) = (tanh(g) + 1) / 2, which maps any number
to 0..1. So every gene has a readable meaning.

Pipeline:
    1. assimilate conditions -> adaptation score 0..1
    2. vector -> shape (depth field)
    3. vector -> internal pattern (Gray-Scott reaction-diffusion)
    4. tension = pattern gradient + environmental stress near the boundary
    5. split body into living inner structure and non-living shell
    6. growth map and healing map (one mechanism for growth and healing)
"""

from __future__ import annotations

import numpy as np

from .cloud_dna import CloudDNA, Level, Path
from .embodiment import EmbodimentConditions, GrowthInstruction, MorphogeneticField

MIN_GENES = 64


def s(g: float) -> float:
    """Any real number -> 0..1."""
    return float((np.tanh(g) + 1.0) / 2.0)


def laplacian(a: np.ndarray) -> np.ndarray:
    return np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a


class MorphogeneticModule:
    def __init__(self, pattern_steps: int = 1500) -> None:
        self.pattern_steps = pattern_steps

    def embody(self, dna: CloudDNA, path: Path, conditions: EmbodimentConditions) -> GrowthInstruction:
        if len(dna.core) < MIN_GENES:
            raise ValueError(f"CloudDNA needs at least {MIN_GENES} genes, has {len(dna.core)}")
        if not dna.is_embodied:
            dna.embody(path)
        v = dna.prepare_for_embodiment()
        n = conditions.grid_size

        adaptation = self._assimilate(conditions)
        depth, shape_params = self._shape(v, conditions, adaptation, n)
        body = depth > 0
        pattern, pattern_params = self._pattern(v, n)
        pattern = pattern * body

        gy, gx = np.gradient(pattern)
        tension = np.hypot(gx, gy)
        tension = tension / (tension.max() + 1e-9)
        tension = np.clip(0.6 * tension + conditions.environmental_stress * (1 - np.clip(depth, 0, 1)), 0, 1) * body

        shell_fraction = float(np.clip(0.10 + 0.15 * s(v[16]) + 0.15 * conditions.environmental_stress, 0.08, 0.45))
        shell = body & (depth < shell_fraction)
        inner = body & ~shell
        pnorm = pattern / (pattern.max() + 1e-9)
        differentiation = np.where(inner, 0.4 + 0.6 * pnorm, 0.0)

        hierarchy = self._hierarchy_influence(v, dna, conditions)
        growth_rate = (0.05 + 0.10 * s(v[17])) * (1.0 - 0.5 * hierarchy) * adaptation
        growth_map = growth_rate * (0.5 + 0.5 * tension) * np.where(inner, 1.6, np.where(shell, 0.6, 0.0))
        healing_map = np.where(inner, differentiation, np.where(shell, 0.3, 0.0))

        params = {
            "adaptation": adaptation, **shape_params, **pattern_params,
            "shell_fraction": shell_fraction, "growth_rate": float(growth_rate),
            "hierarchy_influence": hierarchy, "hierarchical_depth": dna.hierarchical_depth(),
            "living_ratio": float(inner.sum() / max(body.sum(), 1)),
            "shell_ratio": float(shell.sum() / max(body.sum(), 1)),
        }
        dna.record_experience("morphogenesis", Level.OBJECT, "Vector translated into a growth instruction",
                              signal=0.1 * v)
        return GrowthInstruction(MorphogeneticField(depth, pattern, tension, differentiation),
                                 body, inner, shell, growth_map, healing_map, params)

    # ----------------------------------------------------------------- steps
    @staticmethod
    def _assimilate(c: EmbodimentConditions) -> float:
        """How well the conditions allow this embodiment, 0.1..1."""
        materials = float(np.mean(list(c.available_materials.values())))
        score = 0.35 * (1 - c.environmental_stress) + 0.40 * c.human_demand + 0.25 * materials
        return float(np.clip(score, 0.1, 1.0))

    @staticmethod
    def _shape(v, c: EmbodimentConditions, adaptation: float, n: int):
        """Polar boundary r(theta) = R * (1 + sum of 3 lobes); depth = (r(theta) - r) / r(theta)."""
        materials = float(np.mean(list(c.available_materials.values())))
        radius = n * (0.22 + 0.14 * s(v[0])) * (0.75 + 0.25 * c.human_demand) * (0.8 + 0.2 * materials)
        y, x = np.mgrid[0:n, 0:n] - (n - 1) / 2.0
        elongation = 1.0 + 0.4 * (s(v[7]) - 0.5)
        x = x / elongation
        r = np.hypot(x, y)
        theta = np.arctan2(y, x)
        boundary = np.ones_like(r)
        for k, (amp, phase) in enumerate(zip(v[1:4], v[4:7]), start=2):
            boundary += 0.12 * (2 * s(amp) - 1) * np.cos(k * theta + np.pi * (2 * s(phase) - 1))
        boundary = np.minimum(radius * boundary, (n - 2) / 2.0)
        depth = (boundary - r) / boundary
        return depth, {"radius": float(radius), "elongation": float(elongation)}

    def _pattern(self, v, n: int):
        """Gray-Scott reaction-diffusion seeded at 16 points chosen by genes 32-63."""
        F = 0.030 + 0.025 * s(v[8])
        k = 0.055 + 0.008 * s(v[9])
        U = np.ones((n, n))
        V = np.zeros((n, n))
        for i in range(16):
            px = int(4 + s(v[32 + 2 * i]) * (n - 8))
            py = int(4 + s(v[33 + 2 * i]) * (n - 8))
            V[py - 2:py + 2, px - 2:px + 2] = 0.5
            U[py - 2:py + 2, px - 2:px + 2] = 0.5
        for _ in range(self.pattern_steps):
            uvv = U * V * V
            U += 0.16 * laplacian(U) - uvv + F * (1 - U)
            V += 0.08 * laplacian(V) + uvv - (F + k) * V
        return np.clip(V, 0, 1), {"pattern_F": float(F), "pattern_k": float(k)}

    @staticmethod
    def _hierarchy_influence(v, dna: CloudDNA, c: EmbodimentConditions) -> float:
        """Sum over levels: gene sensitivity * awareness * pressure, normalised to 0..1."""
        levels = [Level.STREET, Level.DISTRICT, Level.CITY, Level.NOOSPHERE]
        total = sum(s(v[24 + i]) * dna.hierarchical_awareness[lvl] * c.hierarchy_pressure.get(lvl, 0.0)
                    for i, lvl in enumerate(levels))
        return float(np.clip(total / len(levels), 0, 1))
