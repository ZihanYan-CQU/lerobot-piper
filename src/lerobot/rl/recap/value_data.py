# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Value-only views of a reviewed mixture, retaining pauses and original identities."""

from torch.utils.data import Dataset

from lerobot.datasets.recap.dataset import RecapDataset


class ValueFrames(Dataset):
    def __init__(self, collection, targets, *, split=None, video_backend="pyav"):
        self.readers, self.rows = [], []
        self.targets = targets
        offset = 0
        for index in collection.indices:
            source_rows = []
            for part in ("train", "validation", "test"):
                if split is not None and part != split:
                    continue
                if not index.selected_indices(split=part, view="value"):
                    continue
                reader = RecapDataset(index, split=part, view="value", video_backend=video_backend)
                reader_id = len(self.readers)
                self.readers.append(reader)
                source_rows.extend(
                    (offset + local, reader_id, position) for position, local in enumerate(reader.indices)
                )
            self.rows.extend(sorted(source_rows))
            offset += len(index.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, position):
        row, reader, item = self.rows[position]
        sample = self.readers[reader][item]
        return {
            "model_inputs": sample["model_inputs"],
            "target": float(self.targets.value_targets[row]),
            "row": row,
            "identity": self.targets.identities[row],
        }


def collate_samples(samples):
    # Images may differ in resolution across source datasets; resize before stacking.
    return samples
