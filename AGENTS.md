This file provides guidance to AI agents when working with code in this repository.

> **User-facing help → [`AGENT_GUIDE.md`](./AGENT_GUIDE.md)** (Piper setup, data collection, training, deployment, DAgger / RECAP, and troubleshooting).

## Project Overview

LeRobot is a PyTorch-based library for real-world robotics, providing datasets, pretrained policies, and tools for training, evaluation, data collection, and robot control. It integrates with Hugging Face Hub for model/dataset sharing.

## Tech Stack

Python 3.12+ · PyTorch · Hugging Face (datasets, Hub, accelerate) · draccus (config/CLI) · Gymnasium (envs) · uv (package management)

## Development Setup

```bash
uv sync --locked                            # Base dependencies
uv sync --locked --extra test --extra dev   # Test + dev tools
uv sync --locked --extra all                # Everything
git lfs install && git lfs pull             # Test artifacts
```

## Key Commands

```bash
uv run pytest tests -svv --maxfail=10                 # All tests
DEVICE=cuda make test-end-to-end                      # All E2E tests
pre-commit run --all-files                           # Lint + format (ruff, typos, bandit, etc.)
```

## Architecture (`src/lerobot/`)

- **`scripts/`** — CLI entry points (`lerobot-train`, `lerobot-eval`, `lerobot-record`, etc.), mapped in `pyproject.toml [project.scripts]`.
- **`configs/`** — Dataclass configs parsed by draccus. `train.py` has `TrainPipelineConfig` (top-level). `policies.py` has `PreTrainedConfig` base. Polymorphism via `draccus.ChoiceRegistry` with `@register_subclass("name")` decorators.
- **`policies/`** — Each policy in its own subdir. All inherit `PreTrainedPolicy` (`nn.Module` + `HubMixin`) from `pretrained.py`. Factory with lazy imports in `factory.py`.
- **`processor/`** — Data transformation pipeline. `ProcessorStep` base with registry. `DataProcessorPipeline` / `PolicyProcessorPipeline` chain steps.
- **`datasets/`** — `LeRobotDataset` (episode-aware sampling + video decoding) and `LeRobotDatasetMetadata`.
- **`envs/`** — `EnvConfig` base in `configs.py`, factory in `factory.py`. Each env subclass defines `gym_kwargs` and `create_envs()`.
- **`robots/`, `motors/`, `cameras/`, `teleoperators/`** — Hardware abstraction layers.
- **`types.py`** and **`configs/types.py`** — Core type aliases and feature type definitions.

## Repository Structure (outside `src/`)

- **`tests/`** — Pytest suite organized by module. Fixtures in `tests/fixtures/`, mocks in `tests/mocks/`. Hardware tests use skip decorators from `tests/utils.py`. E2E tests via `Makefile` write to `tests/outputs/`.
- **`.github/workflows/`** — CI: `quality.yml` (pre-commit), `fast_tests.yml` (base deps, every PR), `full_tests.yml` (all extras + E2E + GPU, post-approval), `latest_deps_tests.yml` (daily lockfile upgrade), `security.yml` (TruffleHog), `release.yml` (PyPI publish on tags).
- **`docs/source/`** — HF documentation (`.mdx` files). Per-policy READMEs, hardware guides, tutorials. Built separately via `docs-requirements.txt` and CI workflows.
- **`examples/`** — End-user tutorials and scripts organized by use case (dataset creation, training, hardware setup).
- **`docker/`** — Dockerfiles for user (`Dockerfile.user`) and CI (`Dockerfile.internal`).
- **`benchmarks/`** — Performance benchmarking scripts.
- **Root files**: `pyproject.toml` (single source of truth for deps, build, tool config), `Makefile` (E2E test targets), `uv.lock`, `CONTRIBUTING.md` & `README.md` (general information).

## Notes

- **Mypy is gradual**: strict only for `lerobot.envs`, `lerobot.configs`, `lerobot.optim`, `lerobot.model`, `lerobot.cameras`, `lerobot.motors`, `lerobot.transport`. Add type annotations when modifying these modules.
- **Imports**: prefer top-level imports; relative (`from .sibling import X`) across sibling files within a module, absolute (`from lerobot.module import X`) across modules.
- **Optional dependencies**: many policies, envs, and robots are behind extras (e.g., `lerobot[aloha]`, see `pyproject.toml`). Guard optional imports with `TYPE_CHECKING or _foo_available` at module top + a `require_package(...)` check at use time. Reuse the `_foo_available` flags in `utils/import_utils.py`; don't call `is_package_available`.
- **Video decoding**: datasets can store observations as video files. `LeRobotDataset` handles frame extraction, but tests need ffmpeg installed.
- **Prioritize use of `uv run`** to execute Python commands (not raw `python` or `pip`).

## RECAP isolation

- Preserve the existing deployment, local async deployment, DAgger, RLT, and ordinary training workflows when implementing RECAP. Keep their entry points, CLI defaults, data semantics, and checkpoint loading behavior unchanged.
- Follow RLinf's staged offline organization: separate return computation, value training, advantage labeling, and policy optimization entry points, with dedicated configs and reusable RECAP modules. Keep entry points under `examples/offline_rl/advantage_labeling/recap/` and `examples/offline_rl/policy_optimization/recap/`; group implementation by responsibility in explicit `recap/` packages. See `docs/development/architecture.md#recap` for the planned locations and implementation status.
- Inside a dedicated `recap/` package, use descriptive filenames such as `returns.py` or `train_value.py`; a redundant `_recap.py` suffix is not required. Retain existing `_recap.py` collection entry points for compatibility, and use that suffix for RECAP extensions placed beside ordinary deployment modules. Keep package initializers free of automatic RECAP imports or registration. Planned filenames are not evidence that a feature is implemented.
- Dependencies are one-way: RECAP modules may reuse existing components by composition or subclassing; ordinary modules must not import RECAP modules or require RECAP-only dependencies. Do not monkey-patch shared classes or replace existing policy/processor registry entries. Preserve the local runtime's independence from the remote async runtime.
- Implement RECAP action-validity masks, segment/time handling, reward/value/advantage processing, and advantage conditioning in the separate RECAP path. Do not add RECAP-specific behavior to the ordinary dataset reader, PI05 loss, or `lerobot_train.py`.
- Use explicit RECAP entry points and separate config/output/data directories. Existing datasets and checkpoints may be read as inputs; do not overwrite them or change existing launchers to select RECAP.
- Reuse existing model backbones, optimizers, checkpoint utilities, and hardware/RTC components through explicit interfaces. Adopting RLinf's organization does not add RLinf, Ray, or Hydra to ordinary workflows; any external RLinf backend needs its own environment and validated data/checkpoint adapters.
- Use the existing `src/lerobot/policies/pi05/rlinf/` integration and its `rlt.py` as the local layering reference. Place Pi05 RECAP model/config/processor/value extensions in `src/lerobot/policies/pi05/rlinf/recap/`. Reuse the existing PI05 policy network rather than vendoring a second copy; the reference RECAP value model has a separate SigLIP2/Gemma3/Critic Expert architecture and needs its own explicit adapter. Keep returns/advantages/training orchestration in `src/lerobot/rl/recap/` and data adapters in `src/lerobot/datasets/recap/`. Reusing the RLinf backend must not implicitly enable `use_rlt` or modify existing RLT behavior; RECAP model construction remains explicit in its dedicated path.
- Follow `docs/advanced/recap.md#protocol` and its pinned reference/config for the first RECAP recipe. Manual home is part of the task, recorded frames define reward steps, and invalid actions never supervise the policy. Configuration validation does not validate datasets or implement training. Do not mix historical/default recipes without defining a new protocol version.
- Verify isolation with `tests/async_inference/test_isolation_recap.py` and the relevant existing regression tests. Import checks and mocked tests do not establish hardware or trained-policy equivalence.
