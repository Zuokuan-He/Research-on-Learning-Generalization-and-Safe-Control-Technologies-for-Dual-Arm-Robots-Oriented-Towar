#!/usr/bin/env python

# Copyright 2024 Columbia Artificial Intelligence, Robotics Lab,
# and The HuggingFace Inc. team. All rights reserved.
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
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class DiffusionConfig:
    """DiffusionPolicy 的配置类。

    默认配置针对使用 PushT 提供的本体（proprioceptive）和单摄像头观测进行训练。

    你最可能需要更改的参数是依赖于环境 / 传感器的参数。
    这些是：`input_shapes` 和 `output_shapes`。

    关于输入和输出的说明：
        - "observation.state" 必须作为输入键。
        - 还需要满足以下至少一项：
            - 至少包含一个以 "observation.image" 开头的键作为输入。
            并且 / 或
            - 键 "observation.environment_state" 必须作为输入。
        - 如果有多个以 "observation.image" 开头的键，则它们会被视为来自多个摄像头的视角。
        目前我们仅支持所有图像具有相同的形状。
        - "action" 必须作为输出键。

    参数:
        n_obs_steps: 传递给策略的环境观测步数（包含当前步以及向前追溯的步数）。
        horizon: Diffusion 模型动作预测的时间跨度，详见 `DiffusionPolicy.select_action`。
        n_action_steps: 每次调用策略在环境中执行的动作步数。
            详情见 `DiffusionPolicy.select_action`。
        input_shapes: 定义策略输入数据形状的字典。键表示输入数据名称，值是表示对应数据维度的列表。
            例如，"observation.image" 表示一个来自摄像头的输入，维度为 [3, 96, 96]，
            表示有三个颜色通道和 96x96 的分辨率。需要注意的是，`input_shapes` 不包含 batch 维度或时间维度。
        output_shapes: 定义策略输出数据形状的字典。键表示输出数据名称，值是表示对应数据维度的列表。
            例如，"action" 表示输出形状为 [14]，即 14 维的动作。
            需要注意的是，`output_shapes` 不包含 batch 维度或时间维度。
        input_normalization_modes: 一个字典，键表示模态（例如 "observation.state"），
            值指定要应用的归一化方式。可用的两种模式是：
            "mean_std"，表示减去均值并除以标准差；
            "min_max"，表示缩放到 [-1, 1] 范围。
        output_normalization_modes: 与 `normalize_input_modes` 类似的字典，
            用于将输出数据反归一化到原始尺度。注意，这也用于对训练目标进行归一化。
        vision_backbone: 用于编码图像的 torchvision resnet 主干网络名称。
        crop_shape: 图像预处理步骤中裁剪到的形状 (H, W)。必须小于图像原始尺寸。
            如果为 None，则不进行裁剪。
        crop_is_random: 在训练时是否随机裁剪（在评估模式下总是中心裁剪）。
        pretrained_backbone_weights: torchvision 的预训练权重用于初始化主干。
            `None` 表示不使用预训练权重。
        use_group_norm: 是否将主干网络中的 batch normalization 替换为 group normalization。
            组大小设置约为 16（准确来说是 feature_dim // 16）。
        spatial_softmax_num_keypoints: SpatialSoftmax 的关键点数量。
        down_dims: diffusion 建模 Unet 中时间下采样每一阶段的特征维度。
            可以提供不同数量的维度，从而控制下采样的程度。
        kernel_size: diffusion 建模 Unet 的卷积核大小。
        n_groups: Unet 卷积块中 group norm 的组数。
        diffusion_step_embed_dim: Unet 通过一个小型非线性网络基于 diffusion 时间步进行条件化。
            这是该网络的输出维度，即嵌入维度。
        use_film_scale_modulation: FiLM（https://arxiv.org/abs/1709.07871）用于 Unet 条件化。
            默认使用偏置调制，该参数表示是否也使用尺度调制。
        noise_scheduler_type: 噪声调度器名称。支持的选项：["DDPM", "DDIM"]。
        num_train_timesteps: 正向 diffusion 调度的 diffusion 步数。
        beta_schedule: diffusion beta 调度的名称，符合 Hugging Face diffusers 中的 DDPMScheduler。
        beta_start: 正向 diffusion 第一步的 beta 值。
        beta_end: 正向 diffusion 最后一步的 beta 值。
        prediction_type: diffusion 建模 Unet 的预测类型。可选择 "epsilon" 或 "sample"。
            从潜变量建模角度看，这两者是等效的，但许多深度神经网络中 "epsilon" 已被证明效果更好。
        clip_sample: 是否在推理时的每一步去噪后将样本裁剪到 [-`clip_sample_range`, +`clip_sample_range`]。
            警告：你需要确保动作空间已归一化到适合这个范围。
        clip_sample_range: 如上所述的裁剪范围的大小。
        num_inference_steps: 推理时使用的逆 diffusion 步数（这些步骤均匀分布）。
            如果未提供，则默认与 `num_train_timesteps` 相同。
        do_mask_loss_for_padding: 当有复制填充的动作时，是否在损失上进行掩码。
            参见 `LeRobotDataset` 和 `load_previous_and_future_frames` 了解更多信息。
            注意，默认为 False，因为原始的 Diffusion Policy 实现也是这样。
    """

    # Inputs / output structure.
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8

    input_shapes: dict[str, list[int]] = field(
        default_factory=lambda: {
            "observation.image": [3, 96, 96],
            "observation.state": [2],
        }
    )
    output_shapes: dict[str, list[int]] = field(
        default_factory=lambda: {
            "action": [2],
        }
    )

    # Normalization / Unnormalization
    input_normalization_modes: dict[str, str] = field(
        default_factory=lambda: {
            "observation.image": "mean_std",
            "observation.state": "min_max",
        }
    )
    output_normalization_modes: dict[str, str] = field(default_factory=lambda: {"action": "min_max"})

    # 输入类型控制
    use_state: bool = True

    # Architecture / modeling.
    # Vision backbone.
    vision_backbone: str = "resnet18"
    crop_shape: tuple[int, int] | None = (84, 84)
    crop_is_random: bool = True
    pretrained_backbone_weights: str | None = None
    use_group_norm: bool = True
    spatial_softmax_num_keypoints: int = 32

    use_mamba: bool = True
    imagenet_pretrained: bool = True


    train_images_log_interval: int = 10
    num_samples: int = 3
    wandb_project: str = "slot_diffusion"
    tb_log_dir: str = "tb_logs"

    # Unet.
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True
    # Noise scheduler.
    noise_scheduler_type: str = "DDPM"
    num_train_timesteps: int = 100
    beta_schedule: str = "squaredcos_cap_v2"
    beta_start: float = 0.0001
    beta_end: float = 0.02
    prediction_type: str = "epsilon"
    clip_sample: bool = True
    clip_sample_range: float = 1.0

    # Inference
    num_inference_steps: int | None = None

    # Loss computation
    do_mask_loss_for_padding: bool = False

    def __post_init__(self):
        """Input validation (not exhaustive)."""
        allowed_prefix = ("resnet", "mambavision")
        if not self.vision_backbone.startswith(allowed_prefix):
            raise ValueError(
                f"`vision_backbone` must start with one of {allowed_prefix}. "
                f"Got {self.vision_backbone}."
            )

        image_keys = {k for k in self.input_shapes
              if k.startswith("observation.image") or k.startswith("observation.images")}


        if len(image_keys) == 0 and "observation.environment_state" not in self.input_shapes:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")

        if len(image_keys) > 0:
            if self.crop_shape is not None:
                for image_key in image_keys:
                    if (
                        self.crop_shape[0] > self.input_shapes[image_key][1]
                        or self.crop_shape[1] > self.input_shapes[image_key][2]
                    ):
                        raise ValueError(
                            f"`crop_shape` should fit within `input_shapes[{image_key}]`. Got {self.crop_shape} "
                            f"for `crop_shape` and {self.input_shapes[image_key]} for "
                            "`input_shapes[{image_key}]`."
                        )
            # Check that all input images have the same shape.
            first_image_key = next(iter(image_keys))
            for image_key in image_keys:
                if self.input_shapes[image_key] != self.input_shapes[first_image_key]:
                    raise ValueError(
                        f"`input_shapes[{image_key}]` does not match `input_shapes[{first_image_key}]`, but we "
                        "expect all image shapes to match."
                    )

        supported_prediction_types = ["epsilon", "sample"]
        if self.prediction_type not in supported_prediction_types:
            raise ValueError(
                f"`prediction_type` must be one of {supported_prediction_types}. Got {self.prediction_type}."
            )
        supported_noise_schedulers = ["DDPM", "DDIM"]
        if self.noise_scheduler_type not in supported_noise_schedulers:
            raise ValueError(
                f"`noise_scheduler_type` must be one of {supported_noise_schedulers}. "
                f"Got {self.noise_scheduler_type}."
            )
        