# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Inspection and reviewed preparation; no rewards, model loading, or training."""

import argparse
import json
from pathlib import Path

from lerobot.rl.recap.configs import RecapProtocolConfig

from .reader import RecapDataIndex, RecapSource
from .review import DatasetReview
from .snapshot import new_output_directory, write_new_json


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare"):
        command = commands.add_parser(name)
        command.add_argument("--dataset-root", type=Path, required=True)
        command.add_argument("--protocol", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--review", type=Path, required=True)
            command.add_argument("--action-horizon", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        protocol = RecapProtocolConfig.load(args.protocol)
        source = RecapSource(args.dataset_root)
        if args.command == "inspect":
            destination = new_output_directory(args.output_dir, source.snapshot)
            write_new_json(destination / "review.json", source.review_template(protocol))
            write_new_json(
                destination / "source.json",
                {
                    "status": "source_inspected_only",
                    "dataset_snapshot_id": source.snapshot.snapshot_id,
                    "source_files": [entry.to_dict() for entry in source.snapshot.files],
                    "episodes": [
                        {
                            "episode_index": ep,
                            "length": item.stop - item.start,
                            "task": item.sidecar["task"],
                            "outcome": item.sidecar["outcome"],
                        }
                        for ep, item in source.episodes.items()
                    ],
                    "camera_payloads_decoded": False,
                    "review_required": True,
                },
            )
            status = "source_inspected_only"
        else:
            review = DatasetReview.load(args.review, protocol)
            index = RecapDataIndex(source, review, protocol, action_horizon=args.action_horizon)
            destination = index.export(args.output_dir)
            status = "data_contract_validated"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {"status": status, "output_dir": str(destination), "training_implemented": False},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
