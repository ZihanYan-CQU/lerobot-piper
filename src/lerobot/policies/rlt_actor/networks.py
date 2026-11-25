# Copyright 2025 The RLinf Authors.
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0
# Distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.

"""RLinf 061c4cce MLPPolicy actor and QHead, without distributed worker imports."""

import math

from torch import nn


def actor_mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers = []
    for width in (*hidden_dims, output_dim):
        layer = nn.Linear(input_dim, width)
        final = len(layers) == 2 * len(hidden_dims)
        nn.init.orthogonal_(layer.weight, gain=math.sqrt(2) * (0.01 if final else 1))
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if not final:
            layers.append(nn.Tanh())
        input_dim = width
    return nn.Sequential(*layers)


def critic_mlp(input_dim: int, hidden_dims: tuple[int, ...]) -> nn.Sequential:
    layers = []
    for width in hidden_dims:
        layers.extend([nn.Linear(input_dim, width), nn.LayerNorm(width), nn.Tanh()])
        input_dim = width
    layers.append(nn.Linear(input_dim, 1))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            if layer is layers[-1]:
                nn.init.normal_(layer.weight, mean=0.0, std=0.02)
            else:
                nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain("tanh"))
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)
