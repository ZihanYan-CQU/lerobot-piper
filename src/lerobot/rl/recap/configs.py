# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Versioned RECAP recipe and Piper data contract, without training side effects.

This entry point validates configuration only. Dataset auditing, labeling and
value training have separate entry points; a valid config does not certify data.
"""

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

RLINF_REFERENCE_COMMIT = "cce237cbe8ae6f2887766056998369e1694bbbfd"
PROTOCOL_ID = "piper_recap_rlinf_v1"


@dataclass(frozen=True)
class RewardRecipe:
    step: float = -1.0
    success_terminal: float = 0.0
    failure_terminal: float = -300.0
    gamma: float = 1.0
    terminal_replaces_step: bool = True
    time_unit: str = "recorded_frame"


@dataclass(frozen=True)
class ValueRecipe:
    backbone: str = "siglip2_so400m_gemma3_270m"
    critic_expert: str = "gemma_1m"
    num_bins: int = 201
    v_min: float = -1.0
    v_max: float = 0.0
    raw_return_max: float = 0.0
    scale_source: str = "abs_training_snapshot_return_min"
    target_projection: str = "two_neighbor_atoms"
    out_of_support: str = "clip_and_report"
    include_state: bool = False


@dataclass(frozen=True)
class AdvantageRecipe:
    lookahead: int = 10
    discount_next_value: bool = True
    positive_fraction: float = 0.3
    threshold_scope: str = "training_mixture"
    percentile_method: str = "linear"
    threshold_comparison: str = "greater_equal"
    force_intervention_positive: bool = False
    force_demo_positive: bool = True


@dataclass(frozen=True)
class PolicyRecipe:
    backend: str = "rlinf"
    use_rlt: bool = False
    positive_only_conditional: bool = True
    unconditional_probability: float = 0.1
    positive_prompt_suffix: str = "\nAdvantage: positive"
    inference_condition: str = "positive"
    guidance_scale: float = 1.0


@dataclass(frozen=True)
class DataContract:
    metadata_schema_version: int = 2
    source_sampling: str = "latest_dispatched_command_at_observation_completion"
    task_boundary: str = "reviewed_inclusive_frame_range"
    manual_home: str = "part_of_task"
    pause_frames: str = "keep_value_and_returns_mask_policy"
    gap_policy: str = "invalidate_transition_windows_keep_recorded_frame_returns"
    max_gap_factor: float = 2.0
    action_window: str = "same_episode_segment_generation_and_valid_actions"
    threshold_population: str = "valid_policy_anchors_in_training_split"
    mixed_tasks: str = "reject"
    split_unit: str = "episode"
    source_read_only: bool = True
    source_semantics_ack_required: bool = True


_SECTIONS = {
    "reward": RewardRecipe,
    "value": ValueRecipe,
    "advantage": AdvantageRecipe,
    "policy": PolicyRecipe,
    "data": DataContract,
}


def _check_field_types(instance: Any, name: str) -> None:
    for item in fields(instance):
        value = getattr(instance, item.name)
        if item.type is float:
            valid = type(value) in (int, float) and math.isfinite(value)
        else:
            valid = type(value) is item.type
        if not valid:
            raise ValueError(f"{name}.{item.name}: invalid type or non-finite value")


def _decode(section_class: type, data: Any, name: str) -> Any:
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be an object")
    expected = {item.name for item in fields(section_class)}
    if set(data) != expected:
        raise ValueError(
            f"{name} fields mismatch: missing={sorted(expected - set(data))}, "
            f"unknown={sorted(set(data) - expected)}"
        )
    result = section_class(**data)
    _check_field_types(result, name)
    return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class RecapProtocolConfig:
    schema_version: int = 1
    protocol_id: str = PROTOCOL_ID
    reference_commit: str = RLINF_REFERENCE_COMMIT
    reward: RewardRecipe = field(default_factory=RewardRecipe)
    value: ValueRecipe = field(default_factory=ValueRecipe)
    advantage: AdvantageRecipe = field(default_factory=AdvantageRecipe)
    policy: PolicyRecipe = field(default_factory=PolicyRecipe)
    data: DataContract = field(default_factory=DataContract)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported RECAP protocol schema")
        if self.protocol_id != PROTOCOL_ID or self.reference_commit != RLINF_REFERENCE_COMMIT:
            raise ValueError("Protocol/reference changed; define and audit a new version first")
        for name, section_class in _SECTIONS.items():
            section = getattr(self, name)
            if type(section) is not section_class:
                raise ValueError(f"{name} must be {section_class.__name__}")
            _check_field_types(section, name)

        # This version locks a reference recipe, not an arbitrary RL experiment.
        # Local data choices are fingerprinted; changing the algorithm needs a new version.
        for name in ("reward", "value", "advantage", "policy"):
            section = getattr(self, name)
            default = _SECTIONS[name]()
            for item in fields(default):
                if getattr(section, item.name) != getattr(default, item.name):
                    raise ValueError(f"{name}.{item.name} differs from the pinned v1 recipe")

        if self.data.manual_home not in {"exclude_reset", "part_of_task"}:
            raise ValueError("data.manual_home must be exclude_reset or part_of_task")
        if self.data.max_gap_factor < 1.0:
            raise ValueError("data.max_gap_factor must be >= 1")
        fixed_data = DataContract()
        for item in fields(fixed_data):
            if item.name not in {"manual_home", "max_gap_factor"} and getattr(
                self.data, item.name
            ) != getattr(fixed_data, item.name):
                raise ValueError(f"data.{item.name} differs from the v1 data contract")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecapProtocolConfig":
        expected = {item.name for item in fields(cls)}
        if not isinstance(data, dict) or set(data) != expected:
            raise ValueError("Protocol fields must exactly match the schema; no implicit defaults")
        values = dict(data)
        for name, section_class in _SECTIONS.items():
            values[name] = _decode(section_class, values[name], name)
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path) -> "RecapProtocolConfig":
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for name, section_class in _SECTIONS.items():
            for item in fields(section_class):
                if item.type is float:
                    result[name][item.name] = float(result[name][item.name])
        return result

    def fingerprint(self) -> str:
        """Identity of the effective recipe, including local boundary/time choices."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the RECAP recipe only; do not open a dataset or model."
    )
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = RecapProtocolConfig.load(args.config)
    print(
        json.dumps(
            {
                "status": "configuration_valid_only",
                "protocol_id": config.protocol_id,
                "reference_commit": config.reference_commit,
                "fingerprint": config.fingerprint(),
                "manual_home": config.data.manual_home,
                "dataset_validated": False,
                "value_training_implemented": True,
                "policy_extension_implemented": True,
                "policy_training_implemented": True,
                "policy_deployment_implemented": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
