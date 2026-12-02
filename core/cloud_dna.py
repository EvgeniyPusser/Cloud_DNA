"""
core/cloud_dna.py

CloudDNA: the genome of one Living Thing.

Philosophy (Specification Kit v0.5):
1. "An embodied vector receives a fate." Before embody() the vector is only a
   potential. After embody() it starts to accumulate experience.
2. All experience is accumulated. Nothing is selected away.
3. The core genome is never changed by fate. Fate acts only through the
   regulatory layer (like epigenetics) and the InternalAdapter.
4. Every vector carries awareness of all hierarchy levels
   (object -> street -> district -> city -> noosphere).
5. The embodied instance and its cloud replica are not the same thing.
6. Sacred invariants: some genes are kept inside fixed bounds, always.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .internal_adapter import InternalAdapter

Path = tuple  # address in the hierarchy, e.g. ("city", "street-5", "house-12")


class Level(Enum):
    OBJECT = 0
    STREET = 1
    DISTRICT = 2
    CITY = 3
    NOOSPHERE = 4


@dataclass(frozen=True)
class SacredInvariant:
    """One gene that must stay inside [minimum, maximum] in every embodiment."""
    name: str
    gene_index: int
    minimum: float
    maximum: float


@dataclass(frozen=True)
class ExperienceRecord:
    """One event of the object's life. Stored forever."""
    number: int
    event_type: str            # "embodiment", "growth", "damage", "healing", ...
    path: Path
    level: Level
    description: str
    signal: np.ndarray         # what the event "felt like", same length as core
    regulatory_before: np.ndarray
    regulatory_after: np.ndarray


@dataclass
class CloudDNA:
    id: str
    core: np.ndarray
    parent_id: str | None = None
    seed: int = 0
    regulatory_state: np.ndarray = None
    adapter: InternalAdapter = None
    hierarchical_awareness: dict = field(default_factory=dict)
    accumulated_experience: list = field(default_factory=list)
    sacred_invariants: list = field(default_factory=list)
    is_embodied: bool = False
    fate_activated: bool = False
    embodied_path: Path | None = None
    is_cloud_replica: bool = False

    def __post_init__(self) -> None:
        self.core = np.array(self.core, dtype=float)
        self.core.setflags(write=False)          # fate cannot overwrite the genome
        if self.regulatory_state is None:
            self.regulatory_state = np.zeros_like(self.core)
        if self.adapter is None:
            self.adapter = InternalAdapter(input_dim=len(self.core), seed=self.seed)
        for level in Level:
            self.hierarchical_awareness.setdefault(level, 0.3)

    # ------------------------------------------------------------------ birth
    @classmethod
    def create(cls, id: str, size: int = 64, seed: int = 0, sacred_invariants=None) -> "CloudDNA":
        """A new potential vector with a random genome (reproducible by seed)."""
        rng = np.random.default_rng(seed)
        return cls(id=id, core=rng.normal(0, 1, size), seed=seed,
                   sacred_invariants=list(sacred_invariants or []))

    def embody(self, path: Path) -> None:
        """Activation of fate. Allowed once. A cloud replica cannot be embodied."""
        if self.is_cloud_replica:
            raise ValueError("A cloud replica is not a body and cannot be embodied")
        if self.is_embodied:
            raise ValueError(f"{self.id} is already embodied at {self.embodied_path}")
        self.is_embodied = True
        self.fate_activated = True
        self.embodied_path = tuple(path)
        self.record_experience("embodiment", Level.OBJECT, "Fate activated: first embodiment",
                               signal=np.zeros_like(self.core))

    # ------------------------------------------------------------- experience
    def record_experience(self, event_type: str, level: Level, description: str,
                          signal: np.ndarray) -> ExperienceRecord:
        """Store one event forever and let it act on the regulatory layer.

        regulatory_new = 0.9 * regulatory_old + 0.1 * tanh(signal)
        awareness[level] grows by 5% of the distance to 1.
        Every 3rd event the InternalAdapter adapts. The core never changes.
        """
        if not self.fate_activated:
            raise ValueError("No fate yet: call embody() before recording experience")
        signal = np.asarray(signal, dtype=float)
        if signal.shape != self.core.shape:
            raise ValueError("Signal must have the same length as the core")
        before = self.regulatory_state.copy()
        self.regulatory_state = 0.9 * before + 0.1 * np.tanh(signal)
        a = self.hierarchical_awareness[level]
        self.hierarchical_awareness[level] = a + 0.05 * (1.0 - a)
        record = ExperienceRecord(len(self.accumulated_experience) + 1, event_type, self.embodied_path,
                                  level, description, signal.copy(), before, self.regulatory_state.copy())
        self.accumulated_experience.append(record)
        if record.number % 3 == 0:
            self.adapter.adapt(signal)
        return record

    # ------------------------------------------------------------ expression
    def prepare_for_embodiment(self) -> np.ndarray:
        """The vector that the morphogenetic module will read.

        1. Pass core + regulatory layer through the InternalAdapter.
        2. Blend 15% of the mean signal of the last 5 experiences.
        3. Enforce sacred invariants, then clip to [-3, 3].
        """
        expressed = self.adapter.forward(self.core, self.regulatory_state)
        recent = self.accumulated_experience[-5:]
        if recent:
            expressed = 0.85 * expressed + 0.15 * np.mean([r.signal for r in recent], axis=0)
        for inv in self.sacred_invariants:
            expressed[inv.gene_index] = np.clip(expressed[inv.gene_index], inv.minimum, inv.maximum)
        return np.clip(expressed, -3.0, 3.0)

    def hierarchical_depth(self) -> float:
        """Mean awareness over all levels, 0..1."""
        return float(np.mean(list(self.hierarchical_awareness.values())))

    # ----------------------------------------------------- replica and child
    def to_cloud_replica(self) -> "CloudDNA":
        """Snapshot in the cloud. Same genome and memory, but not a body:
        it has no fate of its own and does not change when the body lives on."""
        return CloudDNA(id=f"{self.id}@cloud", core=self.core.copy(), parent_id=self.id, seed=self.seed,
                        regulatory_state=self.regulatory_state.copy(), adapter=self.adapter.copy(),
                        hierarchical_awareness=dict(self.hierarchical_awareness),
                        accumulated_experience=list(self.accumulated_experience),
                        sacred_invariants=list(self.sacred_invariants), is_cloud_replica=True)

    def inherit(self, child_id: str, seed: int, mutation: float = 0.05) -> "CloudDNA":
        """A child: parent genome + small mutation, and ALL parent experience
        (accumulation instead of selection). The child starts without fate."""
        rng = np.random.default_rng(seed)
        return CloudDNA(id=child_id, core=self.core + rng.normal(0, mutation, self.core.shape),
                        parent_id=self.id, seed=seed, regulatory_state=self.regulatory_state.copy(),
                        adapter=self.adapter.copy(seed=seed),
                        hierarchical_awareness={k: 0.9 * v for k, v in self.hierarchical_awareness.items()},
                        accumulated_experience=list(self.accumulated_experience),
                        sacred_invariants=list(self.sacred_invariants))

    def __repr__(self) -> str:
        status = "replica" if self.is_cloud_replica else ("embodied" if self.is_embodied else "potential")
        return (f"CloudDNA(id={self.id}, {status}, experience={len(self.accumulated_experience)}, "
                f"depth={self.hierarchical_depth():.2f})")
