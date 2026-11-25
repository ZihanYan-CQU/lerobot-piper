# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Reviewed RECAP samples with separate model inputs, targets, and audit metadata."""

from collections import OrderedDict
from io import BytesIO

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

from lerobot.datasets.io_utils import pil_to_chw_tensor
from lerobot.datasets.video_utils import decode_video_frames

from .reader import RecapDataIndex, numeric_matrix


class RecapDataset(Dataset):
    """An explicit data path, never registered as the ordinary LeRobot reader.

    ``model_inputs`` contains only current images/state/task. Result labels and
    frame identities stay in ``metadata``. Policy view requires a valid N-step
    anchor; value view retains every reviewed frame, including pauses.
    """

    def __init__(self, index: RecapDataIndex, *, split: str, view: str, video_backend: str = "pyav"):
        index.source.snapshot.assert_unchanged()
        self.index = index
        self.indices = index.selected_indices(split=split, view=view)
        if not self.indices:
            raise ValueError(f"No eligible {view} frames in split={split}")
        self.video_backend = video_backend
        self._cache = OrderedDict()

    def __len__(self) -> int:
        return len(self.indices)

    def __getstate__(self):
        return {**self.__dict__, "_cache": OrderedDict()}

    def _model_inputs(self, absolute: int, episode) -> dict:
        source = self.index.source
        filename, group, offset = source.locations[absolute]
        path = source.snapshot.checked_path(filename)
        key = filename, group
        if key not in self._cache:
            image_keys = [name for name in source.camera_keys if source.features[name]["dtype"] == "image"]
            self._cache[key] = pq.ParquetFile(path).read_row_group(
                group, columns=["observation.state", *image_keys]
            )
            if len(self._cache) > 2:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        row = self._cache[key].slice(offset, 1).to_pylist()[0]
        state = numeric_matrix(
            [row["observation.state"]], source.features["observation.state"]["shape"], "observation.state"
        )[0]
        result = {"observation.state": torch.from_numpy(state), "task": self.index.review.task_instruction}
        for camera in source.camera_keys:
            if source.features[camera]["dtype"] == "video":
                relative, video_start = source.video_reference(episode.source.metadata, camera)
                # RecapSource verifies nominal timing against the original frame index.
                # Reconstruct in double precision: stored float32 timestamps lose
                # more than the decoder tolerance in long episodes.
                timestamp = int(source.columns["frame_index"][absolute]) / source.fps + video_start
                image = decode_video_frames(
                    source.snapshot.checked_path(relative), [timestamp], 1e-4, self.video_backend
                )[0]
            else:
                payload = row[camera]
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected an embedded image or inventoried local image path: {camera}")
                if payload.get("bytes") is not None:
                    resource = BytesIO(payload["bytes"])
                elif payload.get("path"):
                    resource = source.snapshot.checked_path(payload["path"])
                else:
                    raise ValueError(f"Empty image payload: {camera}")
                with Image.open(resource) as decoded:
                    image = pil_to_chw_tensor(decoded.convert("RGB"))
            height, width, channels = source.features[camera]["shape"]
            if tuple(image.shape) != (channels, height, width):
                raise ValueError(f"Decoded camera shape differs from metadata: {camera}")
            result[camera] = image
        return result

    def __getitem__(self, index: int) -> dict:
        row_index = self.indices[index]
        ep, offset = self.index.rows[row_index]
        episode = self.index.episodes[ep]
        absolute = episode.start + offset
        metadata = self.index.describe(row_index)
        window = episode.windows.action(offset, self.index.action_horizon)
        targets = np.zeros((self.index.action_horizon, self.index.source.actions.shape[1]), dtype=np.float32)
        targets[window.loss_mask] = self.index.source.actions[
            episode.start + window.indices[window.loss_mask]
        ]
        metadata.pop("action_loss_mask")
        reasons = metadata.pop("action_mask_reason")
        action_frames = metadata.pop("action_frame_indices")
        return {
            "model_inputs": self._model_inputs(absolute, episode),
            "action": torch.from_numpy(targets),
            "action_loss_mask": torch.from_numpy(window.loss_mask),
            "action_mask_reason": torch.tensor(reasons, dtype=torch.int64),
            "action_frame_indices": torch.tensor(action_frames, dtype=torch.int64),
            "metadata": metadata,
        }
