# SPDX-License-Identifier: Apache-2.0
"""Per-cage gravity compensation in the solver's Y-up coordinates."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .cloth_controls import _reject_unwrapped_energy_attr

if TYPE_CHECKING:
    import torch


def parse_gravity_scale(raw) -> float:
    scale = 1.0 if raw is None else float(raw)
    if not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
        raise ValueError("softs[].gravity_scale must be finite and in [0, 1]")
    return scale


class SoftGravityCompensationEnergy:
    def __init__(
        self, base_energy, free_indices: torch.Tensor, comp_force_y: torch.Tensor,
        scale_by_cage: dict[int, float],
    ):
        self.base = base_energy
        self.free_indices = free_indices
        self.comp_force_y = comp_force_y
        self.scale_by_cage = dict(scale_by_cage)

    def __getattr__(self, name):
        _reject_unwrapped_energy_attr(type(self).__name__, name)
        return getattr(self.base, name)

    def evaluate(self, positions, *args, **kwargs):
        value, terms = self.base.evaluate(positions, *args, **kwargs)
        compensation = -(self.comp_force_y * positions[self.free_indices, 1]).sum()
        terms["soft_gravity_compensation"] = compensation
        return value + compensation, terms

    def gradient(self, positions, *args, out=None, **kwargs):
        gradient = self.base.gradient(positions, *args, **kwargs)
        if out is not None:
            gradient = out.copy_(gradient)
        gradient[self.free_indices, 1] -= self.comp_force_y
        return gradient
