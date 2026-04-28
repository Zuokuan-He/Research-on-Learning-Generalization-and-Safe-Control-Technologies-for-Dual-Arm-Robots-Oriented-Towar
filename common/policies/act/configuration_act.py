#!/usr/bin/env python

# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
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


@dataclass
class ACTConfig:
    """动作分块 Transformers 策略的配置类。

    默认设置用于 “插入 ”或 “转移 ”等双臂 Aloha 任务的训练。

    您最有可能需要更改的参数取决于环境/传感器。
    这些参数是 输入形状 “和 ”输出形状"。

    关于输入和输出的说明：
            - 任一：
                - 至少需要一个以 "observation.image "开头的键作为输入。
                与/或
                - 输入必须包含 "observation.environment_state "键。
            - 如果有多个以 "observation.images. "开头的键，它们将被视为多个摄像机视图。目前我们只支持形状相同的所有图像。
            - 在没有 "observation.state. "键的情况下，可以选择使用本体感觉机器人状态。
            - "action "作为输出键是必需的。

    Args:
        n_obs_steps： chunk_size：要传递给策略的观测值的环境步数（包括当前步数和回溯的额外步数）： 以环境步数为单位的行动预测 "块 "的大小。

        n_action_steps： 调用一次策略在环境中运行的操作步骤数。例如，如果数据块大小为 100，则可将其设置为 50。这意味着模型会预测 100 个行动步骤，在环境中运行 50 个，然后将另外 50 个扔掉。

        input_shapes： 定义策略输入数据形状的字典。例如，“observation.image ”指的是来自摄像头的输入，其尺寸为 [3，96，96]，表示它有三个颜色通道和 96x96 的分辨率。重要的是，“input_shapes ”不包括批次维度或时间维度。

        output_shapes： 定义策略输出数据形状的字典。例如，"action "指的是 [14] 的输出形状，表示 14 维的动作。重要的是，“输出形状 ”不包括批量维度或时间维度。

        input_normalization_modes： 字典，键代表模式（如 "observation.state"），值指定要应用的归一化模式。可用的两种模式是 "mean_std"（减去平均值并除以标准差）和 "min_max"（在 [-1, 1] 范围内重新缩放）。

        output_normalization_modes（输出归一化模式）： 与 `normalize_input_modes`（正态化输入模式）' 类似的字典，但用于对原始比例进行非正态化。请注意，这也用于对训练目标进行归一化处理。

        vision_backbone： 用于图像编码的 torchvision resnet 主干网的名称。

        pretrained_backbone_weights： 来自 torchvision 的预训练权重，用于激活主干网。“无 ”表示没有预训练权重。 replace_final_stride_with_dilation： 是否用扩张卷积替换 ResNet 的最终 2x2 步长。

        pre_norm（预正则 是否在转换块中使用 "预规范"。

        dim_model： 变换模块的主要隐藏维度。

        n_heads： dim_feedforward（前馈维度）： feedforward_activation（前馈激活）： n_encoder_layers（前馈编码器层）： 用于变换器编码器的变换器层数。

        n_decoder_layer： use_vae：在训练过程中是否使用变分目标。这将引入另一个变换器，用作 VAE 的编码器（不要与变换器编码器混淆--请参阅策略类中的文档）。

        latent_dim：VAE 的潜在维度。

        n_vae_encoder_layer： 用于 VAE 编码器的变压器层数。

        temporal_ensemble_coeff：用于时态集合的指数加权方案系数。默认值为 “无”，表示不使用时态集合。使用此功能时，“n_action_steps ”必须为 1，因为每一步都需要进行推理才能形成一个集合。有关集合工作原理的更多信息，请参阅 `ACTTemporalEnsembler`。

        dropout： 变压器层中使用的滤波（详见代码）。

        kl_weight： 如果启用变异目标，损失中 KL 发散部分的权重。损失的计算公式为 `reconstruction_loss + kl_weight * kld_loss`。

    """

    # 输入/输出结构
    n_obs_steps: int = 1
    chunk_size: int = 100
    n_action_steps: int = 100

    input_shapes: dict[str, list[int]] = field(
        default_factory=lambda: {
            "observation.images.top": [3, 480, 640],
            "observation.state": [14],
        }
    )
    output_shapes: dict[str, list[int]] = field(
        default_factory=lambda: {
            "action": [14],
        }
    )

    # 标准化/非标准化
    input_normalization_modes: dict[str, str] = field(
        default_factory=lambda: {
            "observation.images.top": "mean_std",
            "observation.state": "mean_std",
        }
    )
    output_normalization_modes: dict[str, str] = field(
        default_factory=lambda: {
            "action": "mean_std",
        }
    )

    # 架构。
    # 视觉骨干。
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    replace_final_stride_with_dilation: int = False
    # Transformer 层.
    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    # 注意：虽然最初的 ACT 实现有 7 个 `n_decoder_layers` 层，但代码中存在一个错误
    # 这意味着只使用了第一层。在这里，我们将其设置为 1，从而与原始实现相匹配。
    # 参见此问题 https://github.com/tonyzhaozh/act/issues/25#issue-2258740521。
    n_decoder_layers: int = 1
    # VAE.
    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4

    # 推断。
    # 注意：启用时间集合时，ACT 中使用的值是 0.01。
    temporal_ensemble_coeff: float | None = None

    # 训练和损失计算
    dropout: float = 0.1
    kl_weight: float = 10.0

    def __post_init__(self):
        """Input validation (not exhaustive)."""
        if not self.vision_backbone.startswith("resnet"):
            raise ValueError(
                f"`vision_backbone` must be one of the ResNet variants. Got {self.vision_backbone}."
            )
        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise NotImplementedError(
                "`n_action_steps` must be 1 when using temporal ensembling. This is "
                "because the policy needs to be queried every step to compute the ensembled action."
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got `nobs_steps={self.n_obs_steps}`"
            )
        if (
            not any(k.startswith("observation.image") for k in self.input_shapes)
            and "observation.environment_state" not in self.input_shapes
        ):
            raise ValueError("You must provide at least one image or the environment state among the inputs.")
