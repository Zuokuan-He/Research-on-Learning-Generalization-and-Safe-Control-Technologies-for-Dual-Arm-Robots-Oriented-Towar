#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
from torch import nn


def populate_queues(queues, batch):
    for key in batch:
        # Ignore keys not in the queues already (leaving the responsibility to the caller to make sure the
        # queues have the keys they want).
        if key not in queues:
            continue
        if len(queues[key]) != queues[key].maxlen:
            # initialize by copying the first observation several times until the queue is full
            while len(queues[key]) != queues[key].maxlen:
                queues[key].append(batch[key])
        else:
            # add latest observation to the queue
            queues[key].append(batch[key])
    return queues


def get_device_from_parameters(module: nn.Module) -> torch.device:
    """Get a module's device by checking one of its parameters.

    Note: assumes that all parameters have the same device
    """
    return next(iter(module.parameters())).device


def get_dtype_from_parameters(module: nn.Module) -> torch.dtype:
    """Get a module's parameter dtype by checking one of its parameters.

    Note: assumes that all parameters have the same dtype.
    """
    return next(iter(module.parameters())).dtype


def visualize_keypoints_on_images(images, keypoints, out_dir="vis_output", episode_id="demo"):
    """
    Args:
        images: (T, 3, H, W) tensor
        keypoints: (T, K, 2) tensor in [-1, 1] range
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    import matplotlib.pyplot as plt
    import numpy as np

    T, C, H, W = images.shape
    assert keypoints.shape[0] == T and keypoints.shape[2] == 2, f"Expected keypoints shape (T, K, 2), got {keypoints.shape}"
    K = keypoints.shape[1]

    keypoints = keypoints.clone().detach().cpu().numpy()
    images = images.clone().detach().cpu().numpy()

    for t in range(T):
        img = images[t].transpose(1, 2, 0)  # CHW → HWC
        kp_xy = (keypoints[t] + 1) / 2  # normalize [-1,1] → [0,1]
        kp_xy[:, 0] *= W
        kp_xy[:, 1] *= H

        plt.figure(figsize=(4, 4))
        plt.imshow(img)
        for x, y in kp_xy:
            plt.plot(x, y, "ro", markersize=4)
        plt.title(f"{episode_id} - step {t}")
        plt.axis("off")
        plt.savefig(f"{out_dir}/ep{episode_id}_step{t:02d}.png")
        plt.close()
