"""Resolve registered intervention choices for the remote DAgger and RECAP clients."""

import sys
from collections.abc import Sequence
from functools import wraps

from draccus.argparsing import ArgumentParser
from draccus.parsers.decoding import decode_dataclass
from draccus.utils import DecodingError

from .legacy_options import add_legacy_cli_options, migrate_legacy_fields


def decode_intervention_client(cls, raw: dict, path):
    """Select a backend before Draccus decodes its fields, including in saved configs."""
    values = raw.copy()
    settings = values.get("intervention")
    if settings is None or isinstance(settings, dict):
        settings = dict(settings or {})
        if "type" not in settings and "teleop" in settings:
            settings["type"] = "teleoperator"
        if settings and "type" not in settings:
            raise DecodingError((*path, "intervention"), "Set --intervention.type for these backend options")
        migrate_legacy_fields(values, settings)
        if settings:
            values["intervention"] = settings
    return decode_dataclass(cls, values, path)


def parse_intervention_client(config_class, args: Sequence[str] | None = None):
    parser = ArgumentParser(config_class)
    args = sys.argv[1:] if args is None else args
    add_legacy_cli_options(parser.parser, args)
    return parser.parse_args(args)


def intervention_client_cli(config_class):
    def decorate(run):
        @wraps(run)
        def run_with_config(cfg=None):
            return run(parse_intervention_client(config_class) if cfg is None else cfg)

        return run_with_config

    return decorate
