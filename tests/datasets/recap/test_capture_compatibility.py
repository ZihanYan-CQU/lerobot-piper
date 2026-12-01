# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

import json
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from lerobot.async_inference.client.configs.collection_recap import RecapDatasetConfig
from lerobot.async_inference.client.recording.rollout_recap import (
    RecapControlSample,
    RecapPhase,
    RecapRolloutRecorder,
)
from lerobot.async_inference_local.runtime.collection_recap import LocalRolloutRecorder
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets.pyav_utils import get_codec
from lerobot.datasets.recap.dataset import RecapDataset
from lerobot.datasets.recap.reader import RecapDataIndex, RecapSource
from lerobot.datasets.recap.review import DatasetReview
from lerobot.datasets.video_utils import encode_video_frames

from .conftest import reviewed_data


@pytest.mark.parametrize("local", [False, True], ids=["remote", "local"])
def test_current_recorder_output_is_readable_without_schema_changes(tmp_path, protocol, local):
    robot = SimpleNamespace(
        name="recap_test",
        observation_features={"joint.pos": float},
        action_features={"joint.pos": float},
        cameras={},
        get_observation=lambda: {"joint.pos": 1.0},
    )
    config = RecapDatasetConfig(repo_id="test/recap", root=tmp_path / "recorded", use_videos=False)
    recorder_class = LocalRolloutRecorder if local else RecapRolloutRecorder
    recorder = recorder_class(
        robot, lambda: RecapControlSample(RecapPhase.INTERVENTION, {"joint.pos": 2.0}), config
    )
    identity = {
        "schema_version": 1,
        "identity_source": "local_checkpoint_files" if local else "server_checkpoint_files",
        "model_version": "sha256:" + "a" * 64,
        ("local_load_id" if local else "server_load_id"): "actual-recorder",
        "policy_type": "pi05",
    }
    recorder.begin_rollout("pick and return home", identity, {})
    recorder.resume_capture()
    recorder._record_one()
    recorder.finish_rollout("success")
    recorder.close()

    source = RecapSource(config.root)
    data = source.review_template(protocol)
    data.update(status="reviewed", source_sampling_acknowledged=True)
    data["episodes"][0].update(
        start_frame_inclusive=0,
        end_frame_inclusive=0,
        home_completed=True,
        home_completion_frame=0,
        split="train",
        reviewed=True,
    )
    index = RecapDataIndex(source, DatasetReview.from_dict(data, protocol), protocol, action_horizon=3)
    sample = RecapDataset(index, split="train", view="policy")[0]
    assert sample["action_loss_mask"].tolist() == [True, False, False]
    assert sample["action"].tolist() == [[2.0], [0.0], [0.0]]
    assert sample["metadata"]["intervention"] and sample["metadata"]["terminal"]


@pytest.mark.skipif(get_codec("h264") is None, reason="h264 encoder is unavailable")
def test_shared_video_uses_original_episode_offset_after_cropping(source_root, protocol, tmp_path):
    camera = "observation.images.front"
    image_dir = tmp_path / "encode"
    image_dir.mkdir()
    colors = list(range(16)) + list(range(100, 113))
    for frame, color in enumerate(colors):
        Image.fromarray(np.full((8, 8, 3), color, dtype=np.uint8)).save(image_dir / f"frame-{frame:06d}.png")
    relative = f"videos/{camera}/chunk-000/file-000.mp4"
    encode_video_frames(
        image_dir, source_root / relative, 10, RGBEncoderConfig(vcodec="h264", crf=0, preset="ultrafast", g=1)
    )
    for path in (source_root / "data").rglob("*.parquet"):
        table = pq.read_table(path).drop([camera])
        pq.write_table(table, path)
    info_path = source_root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"][camera]["dtype"] = "video"
    info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    info_path.write_text(json.dumps(info))
    metadata_path = next((source_root / "meta/episodes").rglob("*.parquet"))
    metadata = pq.read_table(metadata_path)
    for field, values in {
        "chunk_index": [0, 0],
        "file_index": [0, 0],
        "from_timestamp": [0.0, 1.6],
        "to_timestamp": [1.6, 2.9],
    }.items():
        metadata = metadata.append_column(f"videos/{camera}/{field}", pa.array(values))
    pq.write_table(metadata, metadata_path)

    source = RecapSource(source_root)
    review = DatasetReview.from_dict(reviewed_data(source, protocol), protocol)
    index = RecapDataIndex(source, review, protocol, action_horizon=4)
    training = RecapDataset(index, split="train", view="policy")[0]
    validation = RecapDataset(index, split="validation", view="value")[0]
    assert training["metadata"]["frame_index"] == 11
    assert training["model_inputs"][camera].mean().item() == pytest.approx(11 / 255, abs=2 / 255)
    assert validation["metadata"]["frame_index"] == 0
    assert validation["model_inputs"][camera].mean().item() == pytest.approx(100 / 255, abs=2 / 255)
    assert torch.isfinite(validation["model_inputs"][camera]).all()
    (source_root / relative).unlink()
    with pytest.raises(ValueError, match="snapshot"):
        RecapSource(source_root)


@pytest.mark.skipif(get_codec("h264") is None, reason="h264 encoder is unavailable")
def test_long_video_decodes_despite_float32_timestamp_rounding(source_root, protocol):
    # At 30 fps, frame 61441's stored float32 timestamp is over 1e-4 s from its PTS.
    count, fps, query_frame = 61443, 30, 61441
    camera = "observation.images.front"
    data_paths = sorted((source_root / "data").rglob("*.parquet"))
    seed = pq.read_table(data_paths[0]).slice(1, 1).drop([camera])
    table = seed.take(pa.array(np.zeros(count, dtype=np.int32)))
    for name, values in {
        "index": np.arange(count),
        "frame_index": np.arange(count),
        "timestamp": np.arange(count) / fps,
        "recap.elapsed_s": np.arange(count) / fps,
    }.items():
        table = table.set_column(
            table.schema.get_field_index(name), name, pa.array(values, type=seed.schema.field(name).type)
        )
    for path in data_paths:
        path.unlink()
    pq.write_table(table, data_paths[0], row_group_size=512)

    info_path = source_root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(total_frames=count, total_episodes=1, fps=fps)
    info["features"][camera]["dtype"] = "video"
    info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    info_path.write_text(json.dumps(info))
    metadata_paths = sorted((source_root / "meta/episodes").rglob("*.parquet"))
    metadata = pq.read_table(metadata_paths[0]).slice(0, 1)
    for name in ("length", "dataset_to_index"):
        metadata = metadata.set_column(metadata.schema.get_field_index(name), name, pa.array([count]))
    for name, values in {
        "chunk_index": [0],
        "file_index": [0],
        "from_timestamp": [0.0],
        "to_timestamp": [count / fps],
    }.items():
        metadata = metadata.append_column(f"videos/{camera}/{name}", pa.array(values))
    for path in metadata_paths:
        path.unlink()
    pq.write_table(metadata, metadata_paths[0])
    sidecar_path = source_root / "meta/recap/rollout-0.json"
    sidecar = json.loads(sidecar_path.read_text())
    sidecar["frame_count"] = count
    sidecar_path.write_text(json.dumps(sidecar))
    (source_root / "meta/recap/rollout-1.json").unlink()

    video = source_root / f"videos/{camera}/chunk-000/file-000.mp4"
    video.parent.mkdir(parents=True)
    with av.open(video, "w") as container:
        stream = container.add_stream("h264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 8, 8, "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "0", "g": "30"}
        pixels = np.full((8, 8, 3), 100, dtype=np.uint8)
        for frame_index in range(count):
            if frame_index >= query_frame - 1:
                pixels.fill(40 + 80 * (frame_index - query_frame + 1))
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = frame_index, Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    source = RecapSource(source_root)
    assert abs(source.columns["timestamp"][query_frame] - query_frame / fps) > 1e-4
    for crop_start in (0, query_frame - 1):
        data = source.review_template(protocol)
        data.update(status="reviewed", source_sampling_acknowledged=True)
        data["episodes"][0].update(
            start_frame_inclusive=crop_start,
            end_frame_inclusive=count - 1,
            home_completed=True,
            home_completion_frame=count - 1,
            split="train",
            reviewed=True,
        )
        review = DatasetReview.from_dict(data, protocol)
        index = RecapDataIndex(source, review, protocol, action_horizon=50)
        for view in ("value", "policy"):
            sample = RecapDataset(index, split="train", view=view)[query_frame - crop_start]
            assert sample["metadata"]["frame_index"] == query_frame
            assert sample["model_inputs"][camera].mean().item() == pytest.approx(120 / 255, abs=2 / 255)
