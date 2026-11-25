# RLinf OpenPI backend

`PI05Config(backend="rlinf")` selects RLinf's native PyTorch Gemma/SigLIP
network under the existing LeRobot `pi05` policy. The default remains
`backend="lerobot"`. Both backends use LeRobot's image preparation, tokenizer,
normalization, relative actions, action queue and remote RTC protocol.

## Provenance

`gemma.py`, `siglip.py`, `lora.py` and `utils.py` are vendored from
[RLinf/RLinf](https://github.com/RLinf/RLinf/tree/061c4cce80bbab998ef90585475d3f51290a2dfa/rlinf/models/embodiment/openpi/modules),
commit `061c4cce80bbab998ef90585475d3f51290a2dfa`, under Apache-2.0 (included in
`LICENSE`). Copyright notices are retained. The source tree at that revision
does not contain a NOTICE file.

`rlt.py` is vendored from the same revision's
[`rlinf/models/embodiment/modules/rlt_token_transformer.py`](https://github.com/RLinf/RLinf/blob/061c4cce80bbab998ef90585475d3f51290a2dfa/rlinf/models/embodiment/modules/rlt_token_transformer.py).
It retains the encoder, autoregressive decoder and parameter names, with local
per-sample loss reduction, an encoder-only export, and a forward encode mode
that respects PEFT/FSDP module wrappers. `modeling.py` weights the per-sample
loss by valid token count so the policy reduction matches upstream's global
valid-token MSE. Joint RLT SFT also retains padded action channels.

Stage 2 actor/Q networks and AC objectives are adapted from the same revision.
Numerical tests execute pinned, unmodified upstream source definitions from
`tests/fixtures/rlt_rlinf` and compare initialization, forward values, losses,
gradients and multi-step optimizer updates, including gradient clipping.

Integration changes to those modules:

- Adaptive RMSNorm also accepts `(batch, action_horizon, width)` conditioning
  for LeRobot's trained RTC. Scalar conditioning retains the upstream path.
- Formatting follows LeRobot's Ruff configuration.

As in the pinned upstream version, GELU-GLU, RoPE and gated residual operations
use `torch.compile` by default, independently of `PI05Config.compile_model`,
which controls compilation of the enclosing model. For environments incompatible
with kernel compilation, call
`lerobot.policies.pi05.rlinf.utils.set_torch_compile(False)` in the same process
before its first forward pass. Initial calls may take longer while kernels compile.

## Documentation

This directory contains the vendored network and its LeRobot integration. Detailed
implementation and compatibility notes are maintained with the project documentation:

- [RLinf backend and RLT architecture](../../../../../docs/development/architecture.md#rlt).
- [RLT training, export, replay learning and remote collection commands](../../../../../docs/advanced/rlt.md#workflow).
- [Checkpoint, LoRA, feature identity and runtime limits](../../../../../docs/advanced/rlt.md#problems).
- [Complete Pi0.5 website tutorial](../../../../../docs/source/pi05.mdx#optional-rlinf-network-backend).

Keep this README and LICENSE with the complete directory when synchronizing or
packaging the backend. The ordinary `pi05` policy remains the integration entrypoint.
