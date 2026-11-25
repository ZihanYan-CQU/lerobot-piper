# Pinned RLinf oracle

These are unmodified Apache-2.0 source files from RLinf revision
`061c4cce80bbab998ef90585475d3f51290a2dfa`. Exact repository paths and SHA-256
digests are recorded in `manifest.json`. Original copyright/license notices
are retained in each file. Source: https://github.com/RLinf/RLinf

`test_rlt_rlinf_alignment.py` executes selected upstream definitions, excluding
imports and distributed-worker plumbing. No network or RLinf installation is
needed. The oracle is separate from the local implementation: it checks token
features, masked losses, actor/Q layouts, stochastic objectives, gradients,
optimizer steps and update cadence against upstream code.

`test_rlt_online_alignment.py` executes the upstream async runner's `run` and
worker's `run_training` methods with single-process transport/logging adapters.
It compares the complete update and blocking weight-sync trace against the local
background learner, including repeated training without new trajectory arrivals.
