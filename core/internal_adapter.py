"""
core/internal_adapter.py

InternalAdapter: a small neural-network-like transformer that lives inside
CloudDNA. Pure NumPy, no frameworks. Every weight is visible and can be
printed.

What it does, step by step:
    x      = core + 0.6 * regulatory_state      (genome as expressed now)
    hidden = tanh(x @ W1 + b1)                  (layer 1)
    out    = tanh(hidden @ W2 + b2)             (layer 2)
    result = 0.7 * out + 0.3 * core             (keep part of the original)

It "learns" very softly from experience (adapt), with a little randomness,
so two embodiments of the same vector are not identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class InternalAdapter:
    input_dim: int
    hidden_dim: int = 48
    seed: int = 0
    learning_rate: float = 0.008
    adaptation_count: int = 0
    W1: np.ndarray = field(default=None, repr=False)
    b1: np.ndarray = field(default=None, repr=False)
    W2: np.ndarray = field(default=None, repr=False)
    b2: np.ndarray = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        if self.W1 is None:
            # Small random start, scaled so tanh does not saturate.
            self.W1 = self.rng.normal(0, np.sqrt(1.0 / self.input_dim), (self.input_dim, self.hidden_dim))
            self.b1 = np.zeros(self.hidden_dim)
            self.W2 = self.rng.normal(0, np.sqrt(1.0 / self.hidden_dim), (self.hidden_dim, self.input_dim))
            self.b2 = np.zeros(self.input_dim)

    def forward(self, core: np.ndarray, regulatory_state: np.ndarray) -> np.ndarray:
        """Transform the genome before embodiment. Does not change any weight."""
        x = core + 0.6 * regulatory_state
        hidden = np.tanh(x @ self.W1 + self.b1)
        out = np.tanh(hidden @ self.W2 + self.b2)
        return 0.7 * out + 0.3 * core

    def adapt(self, experience_vector: np.ndarray) -> None:
        """Soft Hebbian-like update from one experience, plus small noise.

        Hebbian idea: weights between inputs and hidden units that are active
        together grow a little. The noise is the "spontaneity" of the object.
        The learning rate decays, so old adapters change less and less.
        """
        x = np.tanh(experience_vector)
        hidden = np.tanh(x @ self.W1 + self.b1)
        self.W1 += self.learning_rate * (np.outer(x, hidden) + self.rng.normal(0, 0.05, self.W1.shape))
        self.W2 += self.learning_rate * 0.5 * self.rng.normal(0, 0.05, self.W2.shape)
        self.adaptation_count += 1
        self.learning_rate = max(0.001, self.learning_rate * 0.995)

    def copy(self, seed: int | None = None) -> "InternalAdapter":
        """Independent copy (for a child or a cloud replica)."""
        return InternalAdapter(
            input_dim=self.input_dim, hidden_dim=self.hidden_dim,
            seed=self.seed if seed is None else seed,
            learning_rate=self.learning_rate, adaptation_count=self.adaptation_count,
            W1=self.W1.copy(), b1=self.b1.copy(), W2=self.W2.copy(), b2=self.b2.copy(),
        )
