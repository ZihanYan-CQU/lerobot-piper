# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Copyright 2026 The RLinf Authors. Licensed under Apache-2.0; see ../LICENSE.
# Processing adapted from RLinf (Apache-2.0), commit
# cce237cbe8ae6f2887766056998369e1694bbbfd, value_common/image_text_processing.py.

"""Explicit image/text allowlist: state, outcomes and frame metadata never enter V."""

import logging
import string

import torch
import torch.nn.functional as F  # noqa: N812

from lerobot.utils.import_utils import _transformers_available

from .value import require_value_dependencies

if _transformers_available:
    from transformers import AutoTokenizer


def task_prefix(prompt: str) -> str:
    cleaned = prompt.lower().strip().replace("_", " ").replace("\n", " ")
    if cleaned and cleaned[-1] in string.punctuation and cleaned[-1] not in "\"'":
        cleaned = cleaned[:-1]
    return f"Task: {cleaned}."


def resize_image(image: torch.Tensor, size: int) -> torch.Tensor:
    """CHW unit-range float -> signed-range float, aspect-preserving black pad."""
    if image.ndim != 3 or image.shape[0] != 3 or not torch.isfinite(image).all():
        raise ValueError("Expected a finite CHW RGB image")
    if image.dtype == torch.uint8:
        image = image.float() / 255.0
    if not image.is_floating_point() or image.min() < 0 or image.max() > 1:
        raise ValueError("RecapDataset images must be uint8 or floats in [0, 1]")
    image = image.float()[None] * 2.0 - 1.0
    height, width = image.shape[-2:]
    ratio = max(width / size, height / size)
    new_h, new_w = max(1, int(height / ratio)), max(1, int(width / ratio))
    if (height, width) != (new_h, new_w):
        image = F.interpolate(image, size=(new_h, new_w), mode="bilinear", align_corners=False)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    return F.pad(image.clamp(-1, 1), (left, size - new_w - left, top, size - new_h - top), value=-1)[0]


def augment_images(images: torch.Tensor, *, wrist: bool) -> torch.Tensor:
    """Pinned OpenPI-style batch augmentation, with geometry only on non-wrist views."""
    images = images / 2 + 0.5
    if not wrist:
        height, width = images.shape[-2:]
        crop_h, crop_w = max(1, int(height * 0.95)), max(1, int(width * 0.95))
        top = int(torch.randint(height - crop_h + 1, ()).item())
        left = int(torch.randint(width - crop_w + 1, ()).item())
        images = images[:, :, top : top + crop_h, left : left + crop_w]
        images = F.interpolate(images, size=(height, width), mode="bilinear", align_corners=False)
        angle = torch.rand((), device=images.device) * 10 - 5
        if angle.abs() > 0.1:
            radians = angle * torch.pi / 180
            ys, xs = torch.meshgrid(
                torch.linspace(-1, 1, height, device=images.device),
                torch.linspace(-1, 1, width, device=images.device),
                indexing="ij",
            )
            grid = torch.stack(
                (xs * radians.cos() - ys * radians.sin(), xs * radians.sin() + ys * radians.cos()), -1
            )
            images = F.grid_sample(
                images,
                grid[None].expand(len(images), -1, -1, -1),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
    images = images * (0.7 + torch.rand((), device=images.device) * 0.6)
    # Both pinned RLinf value processing and rlinf-openpi 0.1.1 use each
    # image's RGB/spatial mean, so its contrast cannot depend on batchmates.
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    images = (images - mean) * (0.6 + torch.rand((), device=images.device) * 0.8) + mean
    gray = images.mean(1, keepdim=True)
    images = gray + (images - gray) * (0.5 + torch.rand((), device=images.device))
    return images.clamp(0, 1) * 2 - 1


class RecapValueProcessor:
    def __init__(
        self, tokenizer, camera_keys, *, image_size: int = 224, max_tokens: int = 200, do_augment: bool = True
    ):
        if not camera_keys or len(set(camera_keys)) != len(camera_keys):
            raise ValueError("Value processing requires distinct camera keys")
        if type(image_size) is not int or image_size <= 0 or type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("Image size and text length must be positive integers")
        self.tokenizer = tokenizer
        self.camera_keys = tuple(sorted(camera_keys))
        self.image_size, self.max_tokens = image_size, max_tokens
        self.do_augment = do_augment

    @classmethod
    def from_local_tokenizer(cls, path, camera_keys):
        require_value_dependencies()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, add_bos_token=True)
        return cls(tokenizer, camera_keys)

    def configuration(self) -> dict:
        return {
            "camera_keys": list(self.camera_keys),
            "image_size": self.image_size,
            "max_tokens": self.max_tokens,
            "do_augment": self.do_augment,
        }

    def __call__(self, model_inputs: list[dict], *, train: bool = False, device="cpu") -> dict:
        if not model_inputs:
            raise ValueError("Empty value batch")
        ids, masks = [], []
        for sample in model_inputs:
            if not isinstance(sample.get("task"), str) or not sample["task"].strip():
                raise ValueError("A task instruction is required")
            tokens = self.tokenizer.encode(task_prefix(sample["task"]), add_special_tokens=True)
            if len(tokens) > self.max_tokens:
                logging.warning(
                    "RECAP task text truncated from %d to %d tokens", len(tokens), self.max_tokens
                )
            count = min(len(tokens), self.max_tokens)
            ids.append(tokens[:count] + [0] * (self.max_tokens - count))
            masks.append([True] * count + [False] * (self.max_tokens - count))
        images = {}
        for key in self.camera_keys:
            images[key] = torch.stack([resize_image(sample[key], self.image_size) for sample in model_inputs])
            if train and self.do_augment:
                images[key] = augment_images(images[key], wrist="wrist" in key)
            images[key] = images[key].to(device)
        return {
            "images": images,
            "input_ids": torch.tensor(ids, dtype=torch.long, device=device),
            "attention_mask": torch.tensor(masks, dtype=torch.bool, device=device),
        }
