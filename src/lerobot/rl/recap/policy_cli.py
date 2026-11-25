# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Independent policy training and normalization export commands."""

import argparse
import json
import logging
from pathlib import Path

import draccus
import torch

from lerobot.datasets.recap.collection import PreparedCollection
from lerobot.datasets.recap.snapshot import load_json, write_new_json
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.processor import NormalizerProcessorStep, RelativeActionsProcessorStep, UnnormalizerProcessorStep
from lerobot.utils.constants import ACTION, OBS_STATE

from .policy_training import PolicyTrainConfig, collection_policy_config, train_policy


def export_normalization(collection, checkpoint, tokenizer, output):
    """Copy verified numeric processors from an ordinary local initialization."""
    root, tokenizer = Path(checkpoint).resolve(strict=True), Path(tokenizer).resolve(strict=True)
    output = Path(output).resolve()
    for source in (*collection.input_paths, root, tokenizer):
        if output == source or source in output.parents:
            raise ValueError("Normalization output must be outside the input directories")
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        if not (root / name).is_file():
            raise ValueError("Normalization export requires saved ordinary policy processors")
    saved = load_json(root / "config.json")
    if saved.pop("type", "pi05") != "pi05":
        raise ValueError("Expected an ordinary PI05 checkpoint")
    cfg = draccus.decode(PI05Config, {**saved, "device": "cpu", "text_tokenizer_name": str(tokenizer)})
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=str(root),
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "tokenizer_processor": {"tokenizer_name": str(tokenizer)},
        },
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    normalizers = [step for step in pre.steps if isinstance(step, NormalizerProcessorStep)]
    unnormalizers = [step for step in post.steps if isinstance(step, UnnormalizerProcessorStep)]
    relatives = [step for step in pre.steps if isinstance(step, RelativeActionsProcessorStep)]
    if len(normalizers) != 1 or len(unnormalizers) != 1 or len(relatives) != 1:
        raise ValueError("Expected one paired PI05 numeric normalization pipeline")
    relative, norm, inverse = relatives[0], normalizers[0], unnormalizers[0]
    if relative.enabled != cfg.use_relative_actions or relative.exclude_joints != cfg.relative_exclude_joints:
        raise ValueError("Saved relative-action processor disagrees with the checkpoint config")
    if (
        norm.eps != 1e-8
        or inverse.eps != 1e-8
        or dict(norm.norm_map) != cfg.normalization_mapping
        or dict(inverse.norm_map) != cfg.normalization_mapping
    ):
        raise ValueError("Saved normalization differs from the RECAP PI05 contract")
    numeric, reverse = norm.state_dict(), inverse.state_dict()
    stats = {}
    for key in (OBS_STATE, ACTION):
        stats[key] = {}
        for quantile in ("q01", "q99"):
            name = f"{key}.{quantile}"
            if name not in numeric or not torch.isfinite(numeric[name]).all():
                raise ValueError(f"Missing finite saved statistic: {name}")
            if key == ACTION and (name not in reverse or not torch.equal(numeric[name], reverse[name])):
                raise ValueError("Action normalization and inverse statistics disagree")
            stats[key][quantile] = numeric[name].tolist()
    features = collection.indices[0].source.features
    names = features[ACTION].get("names")
    if cfg.action_feature_names is not None and names != cfg.action_feature_names:
        raise ValueError("Checkpoint action order differs from reviewed data")
    if relative.action_names is not None and names != relative.action_names:
        raise ValueError("Saved relative-action order differs from reviewed data")
    data = {
        "schema_version": 1,
        "use_relative_actions": cfg.use_relative_actions,
        "relative_exclude_joints": cfg.relative_exclude_joints,
        "action_feature_names": names,
        "state_feature_names": features[OBS_STATE].get("names"),
        "stats": stats,
    }
    collection_policy_config(cfg, collection, data, gradient_checkpointing=False)
    collection.assert_unchanged()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_new_json(output, data)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--returns", type=Path, required=True)
    train.add_argument("--advantages", type=Path, required=True)
    train.add_argument("--config", type=Path, required=True)
    export = commands.add_parser("export-normalization")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--tokenizer", type=Path, required=True)
    for command in (train, export):
        command.add_argument("--collection", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    collection = PreparedCollection.load(args.collection)
    if args.command == "train":
        artifact = train_policy(
            collection, args.returns, args.advantages, args.output, PolicyTrainConfig.load(args.config)
        )
        result = {"stage": "policy_training", "artifact_id": artifact.identity, "output": str(artifact.root)}
    else:
        output = export_normalization(collection, args.checkpoint, args.tokenizer, args.output)
        result = {"stage": "normalization_export", "output": str(output)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
