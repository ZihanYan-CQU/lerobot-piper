# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Action supervision and N-step continuity within a reviewed task interval."""

from dataclasses import dataclass
from enum import IntFlag

import numpy as np
import torch


class MaskReason(IntFlag):
    VALID = 0
    TASK_END = 1
    INVALID_ACTION = 2
    SEGMENT_CHANGE = 4
    GENERATION_CHANGE = 8
    TIME_GAP = 16


@dataclass(frozen=True)
class ActionWindow:
    indices: np.ndarray
    loss_mask: np.ndarray
    reasons: np.ndarray


@dataclass(frozen=True)
class NStepWindow:
    valid: bool
    steps: int
    bootstrap_index: int
    terminal: bool
    reason: int


class EpisodeWindows:
    """O(T) continuity index; materialize only the requested action window."""

    def __init__(self, valid, segments, generations, elapsed, *, fps: float, max_gap_factor: float):
        self.valid = np.asarray(valid, dtype=bool)
        segments, generations = np.asarray(segments), np.asarray(generations)
        elapsed = np.asarray(elapsed, dtype=np.float64)
        count = len(self.valid)
        if not count or any(
            array.shape != (count,) for array in (segments, generations, elapsed, self.valid)
        ):
            raise ValueError("Window metadata must be matching, nonempty vectors")
        if not np.isfinite(elapsed).all() or (np.diff(elapsed) <= 0).any():
            raise ValueError("recap.elapsed_s must be finite and strictly increasing")
        self.boundaries = np.zeros(count + 1, dtype=np.int64)
        self.boundaries[-1] = MaskReason.TASK_END
        self.boundaries[1:count] |= (segments[1:] != segments[:-1]) * MaskReason.SEGMENT_CHANGE
        self.boundaries[1:count] |= (generations[1:] != generations[:-1]) * MaskReason.GENERATION_CHANGE
        self.boundaries[1:count] |= (np.diff(elapsed) > max_gap_factor / fps) * MaskReason.TIME_GAP
        self.boundaries[:count] |= ~self.valid * MaskReason.INVALID_ACTION
        self.run_end = np.empty(count, dtype=np.int64)
        for index in range(count - 1, -1, -1):
            if not self.valid[index]:
                self.run_end[index] = index
            elif self.boundaries[index + 1]:
                self.run_end[index] = index + 1
            else:
                self.run_end[index] = self.run_end[index + 1]

    def action(self, index: int, horizon: int) -> ActionWindow:
        self._check(index, horizon)
        length = min(horizon, int(self.run_end[index]) - index)
        indices = np.full(horizon, -1, dtype=np.int64)
        mask = np.zeros(horizon, dtype=bool)
        reasons = np.zeros(horizon, dtype=np.int64)
        indices[:length] = np.arange(index, index + length)
        mask[:length] = True
        if length < horizon:
            reasons[length:] = self.boundaries[self.run_end[index]]
        return ActionWindow(indices, mask, reasons)

    def n_step(self, index: int, lookahead: int) -> NStepWindow:
        self._check(index, lookahead)
        count = len(self.valid)
        end = min(index + lookahead, count)
        terminal = end == count
        # A nonterminal window includes the bootstrap observation's validity and continuity.
        required_end = end if terminal else end + 1
        valid = self.run_end[index] >= required_end
        reason = 0 if valid else int(self.boundaries[self.run_end[index]])
        return NStepWindow(
            bool(valid), end - index, end if valid and not terminal else -1, bool(valid and terminal), reason
        )

    def _check(self, index: int, length: int) -> None:
        if type(length) is not int or length <= 0:
            raise ValueError("Window length must be a positive integer")
        if not 0 <= index < len(self.valid):
            raise IndexError(index)


def masked_action_mean(losses: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid action elements; invalid/padded entries have zero gradient.

    Losses have shape (..., horizon, action_dim), mask (..., horizon).
    The future dedicated trainer must call this explicitly; ordinary losses are unchanged.
    """
    if loss_mask.dtype != torch.bool or losses.ndim < 2 or loss_mask.shape != losses.shape[:-1]:
        raise ValueError("Expected elementwise action losses and a matching boolean timestep mask")
    selected = losses.masked_select(loss_mask.unsqueeze(-1))
    if selected.numel() == 0:
        raise ValueError("No valid action targets; skip this sample/batch")
    return selected.mean()
