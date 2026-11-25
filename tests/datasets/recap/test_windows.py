# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

import numpy as np
import pytest
import torch

from lerobot.datasets.recap.windows import EpisodeWindows, MaskReason, masked_action_mean


@pytest.mark.parametrize("cause", ["invalid", "segment", "generation", "gap"])
def test_first_boundary_stops_all_later_targets_and_never_becomes_terminal(cause):
    valid = np.ones(7, dtype=bool)
    segments = np.zeros(7, dtype=int)
    generations = np.zeros(7, dtype=int)
    elapsed = np.arange(7) / 10
    expected = {
        "invalid": MaskReason.INVALID_ACTION,
        "segment": MaskReason.SEGMENT_CHANGE,
        "generation": MaskReason.GENERATION_CHANGE,
        "gap": MaskReason.TIME_GAP,
    }[cause]
    if cause == "invalid":
        valid[2] = False  # Targets after this invalid interior frame must not reappear.
    elif cause == "segment":
        segments[2:4] = 1  # Even if the ID later repeats, do not stitch the window.
    elif cause == "generation":
        generations[2:] = 1
    else:
        elapsed[2:] += 1.0
    windows = EpisodeWindows(valid, segments, generations, elapsed, fps=10, max_gap_factor=2)
    chunk = windows.action(0, 6)
    assert chunk.loss_mask.tolist() == [True, True, False, False, False, False]
    assert chunk.indices.tolist() == [0, 1, -1, -1, -1, -1]
    assert chunk.reasons[2:].tolist() == [expected] * 4
    step = windows.n_step(0, 6)
    assert not step.valid and not step.terminal and step.bootstrap_index == -1
    assert step.reason == expected


def test_bootstrap_boundary_is_checked_and_only_real_task_end_allows_zero_bootstrap():
    windows = EpisodeWindows(
        [True] * 5, [0, 0, 1, 1, 1], [0] * 5, np.arange(5) / 10, fps=10, max_gap_factor=2
    )
    assert not windows.n_step(0, 2).valid  # Boundary is exactly at bootstrap observation.
    assert windows.n_step(2, 2).bootstrap_index == 4
    end = windows.n_step(3, 10)
    assert end.valid and end.terminal and end.steps == 2 and end.bootstrap_index == -1
    chunk = windows.action(4, 3)
    assert chunk.loss_mask.tolist() == [True, False, False]
    assert chunk.reasons.tolist() == [0, MaskReason.TASK_END, MaskReason.TASK_END]


@pytest.mark.parametrize("elapsed", [[0, 0, 1], [0, 2, 1], [0, float("nan"), 1]])
def test_bad_elapsed_times_cannot_form_windows(elapsed):
    with pytest.raises(ValueError, match="elapsed_s"):
        EpisodeWindows([True] * 3, [0] * 3, [0] * 3, elapsed, fps=10, max_gap_factor=2)


def test_masked_loss_is_normalized_by_valid_elements_and_has_zero_invalid_gradient():
    losses = torch.tensor(
        [
            [[2.0, 4.0], [float("nan"), float("nan")], [8.0, 10.0]],
            [[100.0, 100.0], [100.0, 100.0], [100.0, 100.0]],
        ],
        requires_grad=True,
    )
    mask = torch.tensor([[True, False, True], [False, False, False]])
    loss = masked_action_mean(losses, mask)
    assert loss.item() == 6.0
    loss.backward()
    assert torch.equal(losses.grad[~mask], torch.zeros(4, 2))
    assert torch.equal(losses.grad[mask], torch.full((2, 2), 0.25))
    with pytest.raises(ValueError, match="No valid"):
        masked_action_mean(losses, torch.zeros_like(mask))


def test_mask_shape_and_type_cannot_silently_broadcast():
    losses = torch.ones(2, 3, 4)
    for mask in (torch.ones(2, 3), torch.ones(3, dtype=torch.bool)):
        with pytest.raises(ValueError, match="matching boolean"):
            masked_action_mean(losses, mask)


def test_mask_reaches_prediction_gradients_in_an_action_loss():
    prediction = torch.ones(1, 3, 2, requires_grad=True)
    targets = torch.tensor([[[0.0, 0.0], [-999.0, -999.0], [4.0, 4.0]]])
    mask = torch.tensor([[True, False, True]])
    loss = masked_action_mean((prediction - targets).square(), mask)
    assert loss.item() == 5.0
    loss.backward()
    assert prediction.grad.tolist() == [[[0.5, 0.5], [0.0, 0.0], [-1.5, -1.5]]]
