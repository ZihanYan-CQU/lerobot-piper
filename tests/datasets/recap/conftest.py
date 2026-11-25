# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.recap.reader import RecapSource
from lerobot.datasets.recap.review import DatasetReview
from lerobot.rl.recap.configs import RecapProtocolConfig

TASK = "pick the cube and return home"


@pytest.fixture(scope="module")
def recorded_source(tmp_path_factory):
    root = tmp_path_factory.mktemp("recap_seed") / "dataset"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        "observation.images.front": {
            "dtype": "image",
            "shape": (8, 8, 3),
            "names": ["height", "width", "channels"],
        },
        "intervention": {"dtype": "bool", "shape": (1,), "names": None},
    }
    for name in (
        "phase",
        "segment_id",
        "generation",
        "policy_step",
        "source_observation_id",
        "action_valid",
        "elapsed_s",
        "wall_time_s",
        "observation_duration_s",
        "command_age_s",
    ):
        dtype = "bool" if name == "action_valid" else "float64" if name.endswith("_s") else "int64"
        features[f"recap.{name}"] = {"dtype": dtype, "shape": (1,), "names": None}
    dataset = LeRobotDataset.create(
        "test/recap_adapter", fps=10, root=root, features=features, use_videos=False
    )
    for ep, length in enumerate((16, 13)):
        for frame in range(length):
            phase = (0 if frame < 5 else 2 if frame == 5 else 1) if ep == 0 else 0
            segment = (0 if frame < 5 else 1 if frame == 5 else 2) if ep == 0 else 0
            generation = (1 if frame < 6 else 2) if ep == 0 else (1 if frame < 8 else 2)
            valid = frame not in ((0, 5) if ep == 0 else (3,))
            value = ep * 100 + frame
            scalars = {
                "phase": phase,
                "segment_id": segment,
                "generation": generation,
                "policy_step": frame,
                "source_observation_id": frame,
                "action_valid": valid,
                "elapsed_s": frame / 10 + (0.5 if ep == 0 and frame >= 11 else 0),
                "wall_time_s": 1000.0 + frame / 10,
                "observation_duration_s": 0.01,
                "command_age_s": 0.02,
            }
            dataset.add_frame(
                {
                    "observation.state": np.array([value, -value], dtype=np.float32),
                    "action": np.array([value, -value] if valid else [-999, -999], dtype=np.float32),
                    "observation.images.front": np.full((8, 8, 3), value, dtype=np.uint8),
                    "intervention": np.array([phase == 1]),
                    "task": TASK,
                    **{
                        f"recap.{name}": np.array([value], dtype=features[f"recap.{name}"]["dtype"])
                        for name, value in scalars.items()
                    },
                }
            )
        dataset.save_episode()
        folder = root / "meta/recap"
        folder.mkdir(exist_ok=True)
        (folder / f"rollout-{ep}.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "status": "committed",
                    "rollout_id": f"rollout-{ep}",
                    "episode_index": ep,
                    "frame_count": length,
                    "task": TASK,
                    "outcome": "success" if ep == 0 else "failure",
                    "success": ep == 0,
                    "termination_reason": "operator",
                    "sampling": "latest dispatched command at observation completion; nominal fps timestamps",
                    "phase_codes": {"autonomous": 0, "intervention": 1, "paused": 2},
                    "model": {
                        "schema_version": 1,
                        "identity_source": "server_checkpoint_files",
                        "model_version": "sha256:" + "a" * 64,
                        "server_load_id": "test-load",
                        "policy_type": "pi05",
                    },
                }
            )
        )
    dataset.finalize()
    # Split both episodes across physical files; one shard also contains two episodes.
    paths = sorted((root / "data").rglob("*.parquet"))
    table = pa.concat_tables([pq.read_table(path) for path in paths])
    for path in paths:
        path.unlink()
    for file_index, (start, stop) in enumerate(((0, 8), (8, 20), (20, 29))):
        pq.write_table(
            table.slice(start, stop - start),
            root / f"data/chunk-000/file-{file_index:03d}.parquet",
            row_group_size=4,
        )
    meta_path = next((root / "meta/episodes").rglob("*.parquet"))
    metadata = pq.read_table(meta_path)
    metadata = metadata.set_column(
        metadata.schema.get_field_index("data/file_index"),
        "data/file_index",
        pa.array([0, 1], type=pa.int64()),
    )
    pq.write_table(metadata, meta_path)
    return root


@pytest.fixture
def source_root(recorded_source, tmp_path):
    destination = tmp_path / "source"
    shutil.copytree(recorded_source, destination)
    return destination


@pytest.fixture
def protocol():
    return RecapProtocolConfig()


def reviewed_data(source: RecapSource, protocol: RecapProtocolConfig) -> dict:
    review = source.review_template(protocol)
    review.update(status="reviewed", source_sampling_acknowledged=True)
    for item in review["episodes"]:
        success = item["episode_index"] == 0
        item.update(
            start_frame_inclusive=1 if success else 0,
            end_frame_inclusive=14 if success else 12,
            home_completed=success,
            home_completion_frame=14 if success else None,
            split="train" if success else "validation",
            reviewed=True,
        )
    return review


@pytest.fixture
def source(source_root):
    return RecapSource(source_root)


@pytest.fixture
def review(source, protocol):
    return DatasetReview.from_dict(reviewed_data(source, protocol), protocol)
