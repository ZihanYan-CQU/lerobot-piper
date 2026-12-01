# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Local schema-2 rollout inspection and reviewed indices, without Hub access."""

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.common.metadata_recap import LOAD_ID_FIELDS
from lerobot.rl.recap.configs import RecapProtocolConfig

from .review import DatasetReview, EpisodeReview
from .snapshot import SourceSnapshot, fingerprint, load_json, new_output_directory, write_new_json
from .windows import EpisodeWindows, MaskReason

_SCALARS = {
    "index": int,
    "episode_index": int,
    "frame_index": int,
    "task_index": int,
    "timestamp": float,
    "intervention": bool,
    "recap.phase": int,
    "recap.segment_id": int,
    "recap.generation": int,
    "recap.action_valid": bool,
    "recap.elapsed_s": float,
}
_SAMPLING = "latest dispatched command at observation completion; nominal fps timestamps"


def _scalar_values(table: pa.Table, name: str, kind: type) -> np.ndarray:
    values = []
    for value in table[name].to_pylist():
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        valid = type(value) in (float, int) if kind is float else type(value) is kind
        if not valid or (kind is float and not math.isfinite(value)):
            raise ValueError(f"Invalid scalar in {name}: {value!r}")
        values.append(value)
    return np.asarray(values, dtype=kind)


def numeric_matrix(values: list, shape: list[int] | tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "fi" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numeric values")
    if list(shape) == [1] and array.ndim == 1:
        array = array[:, None]
    if array.shape[1:] != tuple(shape):
        raise ValueError(f"{name} shape differs from metadata: {array.shape}")
    with np.errstate(over="ignore"):
        result = array.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} values exceed float32 range")
    return result


@dataclass(frozen=True)
class SourceEpisode:
    metadata: dict
    sidecar: dict
    start: int
    stop: int


class RecapSource:
    """Inspect all episode shards, retaining only numeric data in memory.

    Camera payloads are read lazily by RecapDataset. The source inventory includes
    their bytes, but inspection does not certify image/video decoding quality.
    """

    def __init__(self, root: str | Path):
        self.snapshot = SourceSnapshot.capture(root)
        self.root = self.snapshot.root
        self.info = load_json(self.root / "meta/info.json")
        if self.info.get("codebase_version") != "v3.0" or self.info.get("storage_format") not in (
            None,
            "lerobot",
        ):
            raise ValueError("RECAP adapter requires local LeRobot v3 parquet storage")
        self.fps = self.info.get("fps")
        if type(self.fps) not in (int, float) or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Dataset fps must be finite and positive")
        self.features = self.info["features"]
        for name, kind in _SCALARS.items():
            feature = self.features.get(name, {})
            dtype = {
                int: "int64",
                bool: "bool",
                float: "float64" if name.startswith("recap.") else "float32",
            }[kind]
            if feature.get("dtype") != dtype or feature.get("shape") != [1]:
                raise ValueError(f"Missing or incompatible schema-2 feature: {name}")
        for name in ("action", "observation.state"):
            feature = self.features.get(name, {})
            shape = feature.get("shape", [])
            if (
                feature.get("dtype") != "float32"
                or len(shape) != 1
                or type(shape[0]) is not int
                or shape[0] <= 0
            ):
                raise ValueError(f"Expected a float32 vector feature: {name}")
        self.camera_keys = [name for name in self.features if name.startswith("observation.images.")]
        for name in self.camera_keys:
            feature = self.features[name]
            shape = feature.get("shape", [])
            if (
                feature.get("dtype") not in ("image", "video")
                or len(shape) != 3
                or any(type(size) is not int or size <= 0 for size in shape)
                or shape[2] != 3
            ):
                raise ValueError(f"The Piper adapter currently supports HWC RGB cameras only: {name}")

        tables = []
        columns = [*_SCALARS, "action", "observation.state"]
        self.locations = []
        for entry in self.snapshot.files:
            if not entry.path.startswith("data/") or not entry.path.endswith(".parquet"):
                continue
            parquet = pq.ParquetFile(self.snapshot.checked_path(entry.path))
            required = {name for name, feature in self.features.items() if feature["dtype"] != "video"}
            if not required.issubset(parquet.schema_arrow.names):
                raise ValueError(f"Shard is missing declared features: {entry.path}")
            for group in range(parquet.num_row_groups):
                table = parquet.read_row_group(group, columns=columns)
                tables.append(table)
                self.locations.extend((entry.path, group, offset) for offset in range(len(table)))
        if not tables:
            raise ValueError("No recorded frames found")
        table = pa.concat_tables(tables)
        raw = {name: _scalar_values(table, name, kind) for name, kind in _SCALARS.items()}
        order = np.argsort(raw["index"], kind="stable")
        self.columns = {name: values[order] for name, values in raw.items()}
        self.locations = tuple(self.locations[index] for index in order)
        self.actions = numeric_matrix(
            table["action"].to_pylist(), self.features["action"]["shape"], "action"
        )[order]
        numeric_matrix(
            table["observation.state"].to_pylist(),
            self.features["observation.state"]["shape"],
            "observation.state",
        )
        count = len(table)
        if type(self.info.get("total_frames")) is not int or self.info["total_frames"] != count:
            raise ValueError("Dataset total_frames does not match recorded rows")
        if not np.array_equal(self.columns["index"], np.arange(count)):
            raise ValueError("Duplicate or missing global frame indices")
        phase, valid = self.columns["recap.phase"], self.columns["recap.action_valid"]
        if not np.isin(phase, [0, 1, 2]).all() or not np.array_equal(
            self.columns["intervention"], phase == 1
        ):
            raise ValueError("intervention and recap.phase disagree")
        if (valid & (phase == 2)).any() or (self.columns["recap.segment_id"] < 0).any():
            raise ValueError("Paused frames cannot supervise actions; segment IDs must be nonnegative")
        if (self.columns["recap.generation"] < -1).any() or (self.columns["recap.elapsed_s"] < 0).any():
            raise ValueError("Invalid generation or elapsed time")

        task_rows = pq.read_table(self.snapshot.checked_path("meta/tasks.parquet")).to_pylist()
        tasks = {item["task_index"]: item["task"] for item in task_rows}
        if len(tasks) != len(task_rows) or len(tasks) != self.info.get("total_tasks"):
            raise ValueError("Duplicate/inconsistent task metadata")
        episode_rows = []
        for entry in self.snapshot.files:
            if entry.path.startswith("meta/episodes/") and entry.path.endswith(".parquet"):
                parquet = pq.ParquetFile(self.snapshot.checked_path(entry.path))
                names = [name for name in parquet.schema_arrow.names if not name.startswith("stats/")]
                episode_rows.extend(parquet.read(columns=names).to_pylist())
        episode_rows.sort(key=lambda item: item["episode_index"])
        total = self.info.get("total_episodes")
        if (
            type(total) is not int
            or total <= 0
            or [row["episode_index"] for row in episode_rows] != list(range(total))
        ):
            raise ValueError("Episode metadata is missing, duplicated, or inconsistent")
        sidecars = {}
        for entry in self.snapshot.files:
            if entry.path.startswith("meta/recap/") and entry.path.endswith(".json"):
                record = load_json(self.snapshot.checked_path(entry.path))
                self._check_sidecar(record, entry.path)
                ep = record["episode_index"]
                if ep in sidecars:
                    raise ValueError("Duplicate RECAP episode sidecar")
                sidecars[ep] = record
        if set(sidecars) != set(range(total)):
            raise ValueError("RECAP committed sidecars do not match all dataset episodes")
        if len({record["rollout_id"] for record in sidecars.values()}) != total:
            raise ValueError("Duplicate rollout identity")
        self.episodes = {}
        cursor = 0
        for metadata in episode_rows:
            ep = metadata["episode_index"]
            record = sidecars[ep]
            start, stop = metadata["dataset_from_index"], metadata["dataset_to_index"]
            if (
                type(start) is not int
                or type(stop) is not int
                or start != cursor
                or not start < stop <= count
            ):
                raise ValueError(f"Invalid episode metadata range: {ep}")
            if metadata["length"] != stop - start or record["frame_count"] != stop - start:
                raise ValueError(f"Episode frame count mismatch: {ep}")
            if not (self.columns["episode_index"][start:stop] == ep).all():
                raise ValueError(f"Episode index disagrees with metadata: {ep}")
            if not np.array_equal(self.columns["frame_index"][start:stop], np.arange(stop - start)):
                raise ValueError(f"Duplicate or missing episode frame indices: {ep}")
            task_ids = np.unique(self.columns["task_index"][start:stop])
            if (
                len(task_ids) != 1
                or tasks.get(task_ids[0]) != record["task"]
                or metadata["tasks"] != [record["task"]]
            ):
                raise ValueError(f"Task metadata disagrees within episode: {ep}")
            elapsed = self.columns["recap.elapsed_s"][start:stop]
            segments = self.columns["recap.segment_id"][start:stop]
            if (np.diff(elapsed) <= 0).any() or (np.diff(segments) < 0).any():
                raise ValueError(f"Nonmonotonic elapsed time or segment ID: {ep}")
            if ((np.diff(phase[start:stop]) != 0) & (np.diff(segments) == 0)).any():
                raise ValueError(f"Phase change without a new segment: {ep}")
            expected_ts = np.arange(stop - start) / self.fps
            if not np.allclose(self.columns["timestamp"][start:stop], expected_ts, rtol=1e-6, atol=1e-4):
                raise ValueError(f"Nominal video timestamps disagree with fps: {ep}")
            for camera in self.camera_keys:
                if self.features[camera]["dtype"] == "video":
                    self.video_reference(metadata, camera)
            self.episodes[ep] = SourceEpisode(metadata, record, start, stop)
            cursor = stop
        if cursor != count:
            raise ValueError("Episode metadata does not cover the dataset")
        for values in (*self.columns.values(), self.actions):
            values.setflags(write=False)
        self.snapshot.assert_unchanged()

    @staticmethod
    def _check_sidecar(record: dict, path: str) -> None:
        if record.get("schema_version") != 2 or record.get("status") != "committed":
            raise ValueError(f"Unsupported or unfinished RECAP sidecar: {path}")
        if type(record.get("episode_index")) is not int or type(record.get("frame_count")) is not int:
            raise ValueError(f"Invalid RECAP indices/counts: {path}")
        if record.get("outcome") not in ("success", "failure") or record.get("success") is not (
            record["outcome"] == "success"
        ):
            raise ValueError(f"RECAP outcome and success disagree: {path}")
        if not isinstance(record.get("task"), str) or not record["task"].strip():
            raise ValueError(f"Missing task: {path}")
        if Path(path).stem != record.get("rollout_id") or record.get("sampling") != _SAMPLING:
            raise ValueError(f"Rollout identity or sampling semantics mismatch: {path}")
        if record.get("phase_codes") != {"autonomous": 0, "intervention": 1, "paused": 2}:
            raise ValueError(f"Unsupported phase codes: {path}")
        model = record.get("model", {})
        if (
            not isinstance(model, dict)
            or model.get("schema_version") != 1
            or model.get("identity_source") not in LOAD_ID_FIELDS
        ):
            raise ValueError(f"Missing source model identity: {path}")
        if not isinstance(model.get("model_version"), str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", model["model_version"]
        ):
            raise ValueError(f"Invalid source model fingerprint: {path}")
        if not model.get(LOAD_ID_FIELDS[model["identity_source"]]) or not model.get("policy_type"):
            raise ValueError(f"Incomplete source model identity: {path}")

    def video_reference(self, metadata: dict, camera: str) -> tuple[str, float]:
        prefix = f"videos/{camera}"
        try:
            path = self.info["video_path"].format(
                video_key=camera,
                chunk_index=metadata[f"{prefix}/chunk_index"],
                file_index=metadata[f"{prefix}/file_index"],
            )
            start, stop = metadata[f"{prefix}/from_timestamp"], metadata[f"{prefix}/to_timestamp"]
        except (KeyError, AttributeError, ValueError) as exc:
            raise ValueError(f"Invalid video metadata for {camera}") from exc
        if (
            not all(type(value) in (int, float) and math.isfinite(value) for value in (start, stop))
            or not 0 <= start < stop
        ):
            raise ValueError(f"Invalid video time range for {camera}")
        if (metadata["length"] - 1) / self.fps > stop - start + 1e-4:
            raise ValueError(f"Video time range does not cover episode: {camera}")
        self.snapshot.checked_path(path)
        return path, float(start)

    def review_template(self, protocol: RecapProtocolConfig) -> dict:
        tasks = {episode.sidecar["task"] for episode in self.episodes.values()}
        return {
            "schema_version": 1,
            "status": "template_not_a_validated_dataset",
            "protocol_id": protocol.protocol_id,
            "protocol_fingerprint": protocol.fingerprint(),
            "dataset_snapshot_id": self.snapshot.snapshot_id,
            "dataset_type": "rollout",
            "source_sampling_acknowledged": False,
            "task_instruction": next(iter(tasks)) if len(tasks) == 1 else None,
            "nominal_fps": self.fps,
            "manual_home": protocol.data.manual_home,
            "return_scale": None,
            "raw_return_min": None,
            "raw_return_max": 0.0,
            "episodes": [
                {
                    "rollout_id": source.sidecar["rollout_id"],
                    "episode_index": ep,
                    "start_frame_inclusive": None,
                    "end_frame_inclusive": None,
                    "outcome": source.sidecar["outcome"],
                    "home_completed": None,
                    "home_completion_frame": None,
                    "split": None,
                    "reviewed": False,
                    "review_notes": "",
                }
                for ep, source in self.episodes.items()
            ],
        }


@dataclass(frozen=True)
class ReviewedEpisode:
    source: SourceEpisode
    review: EpisodeReview
    start: int
    stop: int
    windows: EpisodeWindows


class RecapDataIndex:
    def __init__(
        self,
        source: RecapSource,
        review: DatasetReview,
        protocol: RecapProtocolConfig,
        *,
        action_horizon: int,
    ):
        if type(action_horizon) is not int or action_horizon <= 0:
            raise ValueError("action_horizon must be a positive integer, explicitly chosen for the policy")
        # Revalidate even a manually constructed dataclass, not just JSON input.
        review_data = asdict(review)
        review_data["episodes"] = list(review_data["episodes"])
        review = DatasetReview.from_dict(review_data, protocol)
        source.snapshot.assert_unchanged()
        if review.dataset_snapshot_id != source.snapshot.snapshot_id:
            raise ValueError("Review was written for a different source snapshot")
        if review.nominal_fps != source.fps:
            raise ValueError("Review fps does not match the source dataset")
        self.source, self.review, self.protocol = source, review, protocol
        self.action_horizon = action_horizon
        self.episodes = []
        self.rows = []
        for item in sorted(review.episodes, key=lambda entry: entry.episode_index):
            if item.episode_index not in source.episodes:
                raise ValueError(f"Reviewed episode is absent: {item.episode_index}")
            original = source.episodes[item.episode_index]
            if item.rollout_id != original.sidecar["rollout_id"]:
                raise ValueError("Reviewed rollout_id does not match episode")
            if original.sidecar["task"] != review.task_instruction:
                raise ValueError("Mixed/different tasks are not supported by this protocol")
            if item.outcome != original.sidecar["outcome"] and not item.review_notes.strip():
                raise ValueError("An explicit note is required to revise the recorded task outcome")
            length = original.stop - original.start
            if item.end_frame_inclusive >= length or (
                item.home_completion_frame is not None and item.home_completion_frame >= length
            ):
                raise ValueError("Reviewed boundary/home frame is outside the recorded episode")
            start = original.start + item.start_frame_inclusive
            stop = original.start + item.end_frame_inclusive + 1
            columns = source.columns
            windows = EpisodeWindows(
                columns["recap.action_valid"][start:stop],
                columns["recap.segment_id"][start:stop],
                columns["recap.generation"][start:stop],
                columns["recap.elapsed_s"][start:stop],
                fps=source.fps,
                max_gap_factor=protocol.data.max_gap_factor,
            )
            episode = ReviewedEpisode(original, item, start, stop, windows)
            self.rows.extend((len(self.episodes), frame) for frame in range(stop - start))
            self.episodes.append(episode)
        self.view_id = fingerprint(
            {
                "snapshot": source.snapshot.snapshot_id,
                "protocol": protocol.fingerprint(),
                "review": review.fingerprint(),
                "action_horizon": action_horizon,
            }
        )

    def describe(self, index: int) -> dict:
        episode_number, offset = self.rows[index]
        episode = self.episodes[episode_number]
        absolute = episode.start + offset
        frame = int(self.source.columns["frame_index"][absolute])
        action = episode.windows.action(offset, self.action_horizon)
        n_step = episode.windows.n_step(offset, self.protocol.advantage.lookahead)
        bootstrap = (
            -1
            if n_step.bootstrap_index < 0
            else episode.review.start_frame_inclusive + n_step.bootstrap_index
        )
        return {
            "dataset_snapshot_id": self.source.snapshot.snapshot_id,
            "rollout_id": episode.review.rollout_id,
            "episode_index": episode.review.episode_index,
            "frame_index": frame,
            "index": absolute,
            "split": episode.review.split,
            "source_outcome": episode.source.sidecar["outcome"],
            "outcome": episode.review.outcome,
            "intervention": bool(self.source.columns["intervention"][absolute]),
            "phase": int(self.source.columns["recap.phase"][absolute]),
            "segment_id": int(self.source.columns["recap.segment_id"][absolute]),
            "generation": int(self.source.columns["recap.generation"][absolute]),
            "elapsed_s": float(self.source.columns["recap.elapsed_s"][absolute]),
            "action_valid": bool(self.source.columns["recap.action_valid"][absolute]),
            "value_eligible": True,
            "policy_eligible": bool(action.loss_mask.any() and n_step.valid),
            "action_loss_mask": action.loss_mask.tolist(),
            "action_mask_reason": action.reasons.tolist(),
            "action_frame_indices": np.where(
                action.loss_mask, action.indices + episode.review.start_frame_inclusive, -1
            ).tolist(),
            "n_step_valid": n_step.valid,
            "n_step_length": n_step.steps,
            "bootstrap_frame_index": bootstrap,
            "terminal": n_step.terminal,
            "n_step_reason": n_step.reason,
        }

    def selected_indices(self, *, split: str, view: str) -> list[int]:
        if split not in ("train", "validation", "test") or view not in ("value", "policy"):
            raise ValueError("Select an explicit split and value/policy view")
        result = []
        for index, (ep, offset) in enumerate(self.rows):
            episode = self.episodes[ep]
            if episode.review.split == split and (
                view == "value" or episode.windows.n_step(offset, self.protocol.advantage.lookahead).valid
            ):
                result.append(index)
        return result

    def export(self, output_dir: str | Path) -> Path:
        destination = new_output_directory(output_dir, self.source.snapshot)
        selected_source_frames = sum(episode.source.stop - episode.source.start for episode in self.episodes)
        report = {
            "status": "data_contract_validated",
            "view_id": self.view_id,
            "dataset_snapshot_id": self.source.snapshot.snapshot_id,
            "protocol": self.protocol.to_dict(),
            "protocol_fingerprint": self.protocol.fingerprint(),
            "review": asdict(self.review),
            "review_fingerprint": self.review.fingerprint(),
            "source_files": [entry.to_dict() for entry in self.source.snapshot.files],
            "source_models": {
                episode.review.rollout_id: episode.source.sidecar["model"] for episode in self.episodes
            },
            "action_horizon": self.action_horizon,
            "reviewed_frames": len(self.rows),
            "selection": {
                "source_frames": len(self.source.actions),
                "selected_episode_source_frames": selected_source_frames,
                "cropped_frames": selected_source_frames - len(self.rows),
                "unselected_episode_frames": len(self.source.actions) - selected_source_frames,
            },
            "mask_reasons": {name: int(reason) for name, reason in MaskReason.__members__.items()},
            "counts": {
                split: {
                    view: len(self.selected_indices(split=split, view=view)) for view in ("value", "policy")
                }
                for split in ("train", "validation", "test")
            },
            "camera_payloads_decoded": False,
            "returns_computed": False,
            "training_implemented": False,
        }
        # Bound export memory; a finished audit.json is published only after the frame table succeeds.
        with pq.ParquetWriter(
            destination / "frames.parquet", pa.Table.from_pylist([self.describe(0)]).schema
        ) as writer:
            for start in range(0, len(self.rows), 1024):
                writer.write_table(
                    pa.Table.from_pylist(
                        [self.describe(i) for i in range(start, min(start + 1024, len(self.rows)))]
                    )
                )
        self.source.snapshot.assert_unchanged()
        write_new_json(destination / "audit.json", report)
        return destination
