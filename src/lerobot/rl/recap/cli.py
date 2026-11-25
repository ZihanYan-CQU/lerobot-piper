# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Opt-in offline RECAP commands; ordinary train/deploy entry points are untouched."""

import argparse
import json
import logging
from pathlib import Path

from lerobot.datasets.recap.collection import PreparedCollection

from .advantages import label_advantages
from .returns import ReturnTargets
from .training import ValueTrainConfig, train_value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    returns = commands.add_parser("returns", help="Compute reviewed MC targets and training-only scale")
    train = commands.add_parser("train-value", help="Train an independent image/text categorical critic")
    labels = commands.add_parser("advantages", help="Infer values and fit training-only advantage threshold")
    for command in (returns, train, labels):
        command.add_argument("--collection", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    for command in (train, labels):
        command.add_argument("--returns", type=Path, required=True)
    train.add_argument("--config", type=Path, required=True)
    labels.add_argument("--checkpoint", type=Path, required=True)
    labels.add_argument("--device", default="cuda")
    labels.add_argument("--precision", choices=("float32", "bfloat16"))
    labels.add_argument("--batch-size", type=int, default=32)
    labels.add_argument("--num-workers", type=int, default=0)
    labels.add_argument("--video-backend", choices=("pyav", "torchcodec"), default="pyav")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    collection = PreparedCollection.load(args.collection)
    if args.stage == "returns":
        artifact = ReturnTargets(collection).export(args.output)
    elif args.stage == "train-value":
        artifact = train_value(collection, args.returns, args.output, ValueTrainConfig.load(args.config))
    else:
        artifact = label_advantages(
            collection,
            args.returns,
            args.checkpoint,
            args.output,
            device=args.device,
            precision=args.precision,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            video_backend=args.video_backend,
        )
    print(
        json.dumps(
            {"stage": args.stage, "artifact_id": artifact.identity, "output": str(artifact.root)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
