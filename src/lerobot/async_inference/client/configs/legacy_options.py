"""Read historical client option names declared by registered intervention backends."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

from ..interventions.base import InterventionConfig, LegacyOptionGroup


def _option_paths() -> dict[str, set[str]]:
    paths = defaultdict(set)
    for backend in InterventionConfig.get_known_choices().values():
        group = backend.legacy_client_options
        if group is not None:
            for alias, field in group.fields.items():
                paths[alias].add(f"intervention.{group.section}.{field}")
    return paths


def _pop_aliases(values: dict) -> dict:
    return {key: values.pop(key) for key in _option_paths().keys() & values.keys()}


def _replace_options(backend, group: LegacyOptionGroup, fields: dict):
    section = replace(getattr(backend, group.section), **fields)
    return replace(backend, **{group.section: section})


def add_legacy_cli_options(parser: argparse.ArgumentParser, args: Sequence[str]) -> None:
    option_names = {arg.partition("=")[0].removeprefix("--") for arg in args}
    for alias, paths in _option_paths().items():
        # When both spellings occur on the CLI, argparse keeps the last value for that option.
        # Otherwise apply the CLI alias after loading the file and resolving the selected backend.
        repeated = paths & option_names
        dest = repeated.pop() if len(repeated) == 1 else f"_legacy_cli.{alias}"
        parser.add_argument(f"--{alias}", dest=dest, help=argparse.SUPPRESS)


def migrate_legacy_fields(values: dict, settings: dict) -> None:
    file_aliases = _pop_aliases(values)
    cli_aliases = values.pop("_legacy_cli", {})
    backend = InterventionConfig.get_known_choices().get(settings.get("type"))
    group = getattr(backend, "legacy_client_options", None)
    if group is not None:
        file_fields = group.translate(file_aliases)
        cli_fields = group.translate(cli_aliases)
        if file_fields or cli_fields:
            settings[group.section] = {**file_fields, **settings.get(group.section, {}), **cli_fields}


class _ClientConfigMeta(type):
    def __call__(cls, *args, **kwargs):
        aliases = _pop_aliases(kwargs)
        backend = kwargs.get("intervention")
        group = getattr(backend, "legacy_client_options", None)
        if aliases and group is not None:
            kwargs["intervention"] = _replace_options(backend, group, group.translate(aliases))
        return super().__call__(*args, **kwargs)


class InterventionClientCompatibility(metaclass=_ClientConfigMeta):
    """Map old Python option names on the backend that owns them."""

    def __getattr__(self, name):
        backend = vars(self).get("intervention")
        group = getattr(backend, "legacy_client_options", None)
        if group is not None and name in group.fields:
            return getattr(getattr(backend, group.section), group.fields[name])
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name not in type(self).__dataclass_fields__ and name in _option_paths():
            backend = self.intervention
            group = getattr(backend, "legacy_client_options", None)
            if group is None or name not in group.fields:
                raise AttributeError(name)
            self.intervention = _replace_options(backend, group, {group.fields[name]: value})
        else:
            super().__setattr__(name, value)
