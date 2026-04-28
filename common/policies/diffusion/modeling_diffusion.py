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
"""Diffusion Policy as per "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"

TODO(alexander-soare):
  - Remove reliance on diffusers for DDPMScheduler and LR scheduler.
"""
import wandb
from collections import deque
import einops
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn, Tensor
from typing import Dict, Any, Optional
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from lerobot.common.policies.diffusion.core.Rgb_encoder import RgbEncoder
from lerobot.common.policies.diffusion.core.Unet_1D import DiffusionConditionalUnet1d
from huggingface_hub import PyTorchModelHubMixin
# from lerobot.common.policies.diffusion.vision.slot_utils import train_visualize_slots
from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.common.policies.normalize import Normalize, Unnormalize
from lerobot.common.policies.utils import (
    get_device_from_parameters,
    get_dtype_from_parameters,
    populate_queues,
)


class DiffusionPolicy(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="lerobot",
    repo_url="https://github.com/huggingface/lerobot",
    tags=["robotics", "diffusion-policy"],
):
    """
    Diffusion Policy as per "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"
    (paper: https://arxiv.org/abs/2303.04137, code: https://github.com/real-stanford/diffusion_policy).
    """

    name = "diffusion"

    def __init__(
        self,
        config: DiffusionConfig | None = None,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
        writer=None,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                the configuration class is used.
            dataset_stats: Dataset statistics to be used for normalization. If not passed here, it is expected
                that they will be passed with a call to `load_state_dict` before the policy is used.
        """
        super().__init__()
        if config is None:
            config = DiffusionConfig()
        self.config = config
        self.normalize_inputs = Normalize(
            config.input_shapes, config.input_normalization_modes, dataset_stats
        )
        self.normalize_targets = Normalize(
            config.output_shapes, config.output_normalization_modes, dataset_stats
        )
        self.unnormalize_outputs = Unnormalize(
            config.output_shapes, config.output_normalization_modes, dataset_stats
        )
        self.writer = writer

        # 队列在政策推出期间填充，它们包含 n 个最新的观察结果和行动
        self._queues = None

        # 初始化你真正的 Diffusion 模型（内部包含图像编码器 + UNet + scheduler）
        self.diffusion = DiffusionModel(config, writer=writer)

        # 提取所有摄像头观测字段，如：observation.image.head、observation.image.right
        self.expected_image_keys = [k for k in config.input_shapes
            if k.startswith("observation.image") or k.startswith("observation.images")]
        self.expected_image_keys.sort()


        # 如果你数据集中包含环境状态（如目标坐标、偏差等），它也将被编码进 global_condition
        self.use_env_state = "observation.environment_state" in config.input_shapes

        self.reset()

    def reset(self):
        """Clear observation and action queues. Should be called on `env.reset()`"""
        self._queues = {
            "observation.state": deque(maxlen=self.config.n_obs_steps),
            "action": deque(maxlen=self.config.n_action_steps),
        }
        if len(self.expected_image_keys) > 0:
            self._queues["observation.images"] = deque(maxlen=self.config.n_obs_steps)
        if self.use_env_state:
            self._queues["observation.environment_state"] = deque(maxlen=self.config.n_obs_steps)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """根据环境观测选择单个动作。

        该方法用于缓存一段观测历史以及由底层扩散模型生成的动作轨迹。其工作流程如下：
          - 会缓存 `n_obs_steps` 步的观测（对于最初的几个步骤，当前观测会被复制 `n_obs_steps` 次以填充缓存）。
          - 扩散模型会生成 `horizon` 步的动作。
          - 实际执行的是从当前时刻开始的 `n_action_steps` 步动作。

        用图示表示如下：
            ------------------------------------------------------------------------------------------------
            （图例：o = n_obs_steps，h = horizon，a = n_action_steps）
            | 时间步              | n-o+1 | n-o+2 | ..... | n     | ..... | n+a-1 | n+a   | ..... | n-o+h |
            | 观测是否被使用      | 是    | 是    | 是    | 是    | 否    | 否    | 否    | 否    | 否    |
            | 是否生成动作        | 是    | 是    | 是    | 是    | 是    | 是    | 是    | 是    | 是    |
            | 动作是否被执行      | 否    | 否    | 否    | 是    | 是    | 是    | 否    | 否    | 否    |
            ------------------------------------------------------------------------------------------------

        注意：这意味着必须满足条件：`n_action_steps <= horizon - n_obs_steps + 1`。
        另外需要注意的是，“horizon”这个变量名可能并不完全准确地描述其含义，因为这一时间段实际上是从第一次观测（如果 `n_obs_steps` > 1，则该观测发生在过去）开始计算的。
        """
        batch = self.normalize_inputs(batch)
        if len(self.expected_image_keys) > 0:
            batch = dict(batch)  # shallow copy so that adding a key doesn't modify the original
            batch["observation.images"] = torch.stack([batch[k] for k in self.expected_image_keys], dim=-4)
        # Note: It's important that this happens after stacking the images into a single key.
        self._queues = populate_queues(self._queues, batch)

        if len(self._queues["action"]) == 0:
            # 从队列中堆叠 n 个最新观测数据
            batch = {k: torch.stack(list(self._queues[k]), dim=1) for k in batch if k in self._queues}
            actions = self.diffusion.generate_actions(batch)

            # TODO(rcadene)：让上述方法返回输出字典？
            actions = self.unnormalize_outputs({"action": actions})["action"]

            # 返回单步动作处理
            self._queues["action"].extend(actions.transpose(0, 1))

        action = self._queues["action"].popleft()
        return action

    # 训练接口
    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Run the batch through the model and compute the loss for training or validation."""
        batch = self.normalize_inputs(batch)
        if len(self.expected_image_keys) > 0:
            batch = dict(batch)  # shallow copy so that adding a key doesn't modify the original
            batch["observation.images"] = torch.stack([batch[k] for k in self.expected_image_keys], dim=-4)
        batch = self.normalize_targets(batch)
        loss = self.diffusion.compute_loss(batch)
        return {"loss": loss}
    

    def set_eval_visualizer(self, eval_vis_acc):
        if hasattr(self, "diffusion"):
            self.diffusion.set_eval_visualizer(eval_vis_acc)


def _make_noise_scheduler(name: str, **kwargs: dict) -> DDPMScheduler | DDIMScheduler:
    """
    Factory for noise scheduler instances of the requested type. All kwargs are passed
    to the scheduler.
    """
    if name == "DDPM":
        return DDPMScheduler(**kwargs)
    elif name == "DDIM":
        return DDIMScheduler(**kwargs)
    else:
        raise ValueError(f"Unsupported noise scheduler type {name}")


class DiffusionModel(nn.Module):
    def __init__(self, config: DiffusionConfig, writer=None):
        super().__init__()
        self.config = config
        self._vis_counter = 0
        self.writer = writer  # ✅ 添加这一行

        # ========= 构造条件特征向量：state（ 9 维度：从臂关节角 + 夹爪开合 + 夹爪力度 + 夹爪状态） + 图像 =======
        global_cond_dim = 0

        if getattr(config, "use_state", True):
            global_cond_dim += config.input_shapes["observation.state"][0]

        # 如果你输入里包含 observation.image.xxx，则开启图像编码功能
        num_images = len([k for k in config.input_shapes
                  if k.startswith("observation.image") or k.startswith("observation.images")])
        self._use_images = False
        self._use_env_state = False
        if num_images > 0:
            self._use_images = True
            # 构造 DiffusionRgbEncoder，该模块内部使用 ResNet + SpatialSoftmax 提取关键点特征
            self.rgb_encoder = RgbEncoder(config)

            # global_cond_dim += ... 表示增加图像通道维度
            # 统一：Mamba 也只追加“骨干输出向量”的维度
            global_cond_dim += self.rgb_encoder.feature_dim * num_images   # ← 这里乘上相机数

        if "observation.environment_state" in config.input_shapes:
            self._use_env_state = True
            global_cond_dim += config.input_shapes["observation.environment_state"][0]

        # 构建了一个 一维条件 UNet，对所有观测帧做拼接
        self.unet = DiffusionConditionalUnet1d(config, global_cond_dim=global_cond_dim * config.n_obs_steps)

        # 构造扩散调度器（noise scheduler）
        # 可以选择 "DDPM" 或 "DDIM" 两种采样机制
        # 关键参数有：
        # num_train_timesteps: 总扩散步数，如 1000（决定加噪粒度）
        #
        # beta_start, beta_end: 控制每步噪声强度 βₜ 范围
        #
        # clip_sample: 是否对预测值 clip 到范围
        #
        # prediction_type: 是预测噪声 epsilon，还是预测 sample 本身
        self.noise_scheduler = _make_noise_scheduler(
            config.noise_scheduler_type,
            num_train_timesteps=config.num_train_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,
            clip_sample=config.clip_sample,
            clip_sample_range=config.clip_sample_range,
            prediction_type=config.prediction_type,
        )

        # 设置推理时的采样步数
        if config.num_inference_steps is None:
            self.num_inference_steps = self.noise_scheduler.config.num_train_timesteps
        else:
            self.num_inference_steps = config.num_inference_steps

    # ========= inference (去噪过程)  ============
    """
        batch_size: 一次采样多少个动作序列（通常为 1）；
        global_cond: 条件输入（例如图像特征+state拼接）；
        generator: 控制随机种子（用于可复现）；
    """
    def conditional_sample(
        self, batch_size: int, global_cond: Tensor | None = None, generator: torch.Generator | None = None
    ) -> Tensor:
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)

        """
            Diffusion理论对应：初始化为纯高斯噪声 Xt ∼ N(0,I)；
                形状解释：
                batch_size：几组轨迹
                horizon：每组轨迹有多少步动作
                action_dim：每步动作维度（如 7 个关节角）
                ✅ 当前 sample 就是 Xt：完全无结构的随机轨迹。
        """
        sample = torch.randn(
            size=(batch_size, self.config.horizon, self.config.output_shapes["action"][0]),
            dtype=dtype,
            device=device,
            generator=generator,
        )

        # 设置逆扩散的离散时间步长；
        self.noise_scheduler.set_timesteps(self.num_inference_steps)

        # 逐步逆扩散, 每一步将从 x_t 推理出 x_{t-1}，并更新 sample
        for t in self.noise_scheduler.timesteps:
            """
                输入：
                    当前 sample = Xt
                    当前时间 𝑡
                    条件输入（state+图像）
                输出：
                    根据 config，可能是：
                    ε_theta：预测噪声（Denoising Diffusion Probabilistic Model）
                    x₀：预测原始干净轨迹（DDIM）
            """
            model_output = self.unet(
                sample,
                torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device),
                global_cond=global_cond,
            )

            # 把模型输出与当前 x_t 合并，计算出 x_{t-1}；
            #
            # 使用调度器（如 DDIM）进行无偏步长更新；
            #
            # ✅ 更新后的 sample 成为下一个时间步的输入。
            sample = self.noise_scheduler.step(model_output, t, sample, generator=generator).prev_sample

        """
            此时 sample = x₀，表示一个干净的、结构化的动作轨迹序列：
                shape: [batch_size, horizon, action_dim]
                表示：当前观测条件下，未来 horizon 步期望动作
        """
        return sample
    
    def _prepare_global_conditioning(self, batch: dict[str, Tensor]) -> Tensor:
        feats = []

        # ---- 推断 B、S（优先 state，其次 images，最后 env+config）----
        B = S = None
        if self.config.use_state and "observation.state" in batch:
            B, S = batch["observation.state"].shape[:2]
        elif self._use_images and "observation.images" in batch:
            B, S = batch["observation.images"].shape[:2]
        elif self._use_env_state and "observation.environment_state" in batch:
            B = batch["observation.environment_state"].shape[0]
            S = self.config.n_obs_steps
        else:
            raise ValueError(
                "No available modalities. Need at least one of: observation.state / observation.images / observation.environment_state."
            )

        # ---- 可选：state ----
        if self.config.use_state and "observation.state" in batch:
            state = batch["observation.state"]
            assert state.shape[:2] == (B, S), f"state B,S mismatch: {state.shape[:2]} vs {(B,S)}"
            feats.append(state)  # [B, S, D_state]

        # ---- 可选：images（向量化、相机维吸入特征维）----
        if self._use_images and "observation.images" in batch:
            imgs = batch["observation.images"]  # [B, S, N_cam, C, H, W]
            assert imgs.shape[:2] == (B, S), f"images B,S mismatch: {imgs.shape[:2]} vs {(B,S)}"
            x = einops.rearrange(imgs, "b s n c h w -> (b s n) c h w")
            img_features = self.rgb_encoder(x)  # -> [(B*S*N_cam), D]
            img_features = einops.rearrange(img_features, "(b s n) d -> b s (n d)", b=B, s=S)
            feats.append(img_features)  # [B, S, N_cam*D]

        # ---- 可选：environment_state（无时间维则扩展到 S）----
        if self._use_env_state and "observation.environment_state" in batch:
            env = batch["observation.environment_state"]  # [B, D_env] or [B, S, D_env]
            assert env.shape[0] == B, f"env B mismatch: {env.shape[0]} vs {B}"
            if env.dim() == 2:
                env = env.unsqueeze(1).expand(-1, S, -1)  # [B, S, D_env]
            else:
                assert env.shape[1] == S, f"env S mismatch: {env.shape[1]} vs {S}"
            feats.append(env)

        if len(feats) == 0:
            raise ValueError("No modality appended. Check use_state/_use_images/_use_env_state and batch keys.")

        merged = torch.cat(feats, dim=-1)   # [B, S, D_all]
        return merged.flatten(start_dim=1)  # [B, S*D_all]
    
    def generate_actions(self, batch: dict[str, Tensor]) -> Tensor:
        # 推断 batch_size 与 n_obs_steps（与 _prepare_global_conditioning 保持一致的优先级）
        if self.config.use_state and "observation.state" in batch:
            batch_size, n_obs_steps = batch["observation.state"].shape[:2]
        elif self._use_images and "observation.images" in batch:
            batch_size, n_obs_steps = batch["observation.images"].shape[:2]
        elif self._use_env_state and "observation.environment_state" in batch:
            batch_size = batch["observation.environment_state"].shape[0]
            n_obs_steps = self.config.n_obs_steps
        else:
            raise ValueError("Cannot infer (B,S). Provide at least one modality.")

        # 与配置对齐（你若希望严格等于 config，可保留此断言）
        assert n_obs_steps == self.config.n_obs_steps, \
            f"Got n_obs_steps={n_obs_steps}, but config.n_obs_steps={self.config.n_obs_steps}"

        # 组装条件并采样
        global_cond = self._prepare_global_conditioning(batch)  # [B, global_cond_dim]
        actions = self.conditional_sample(batch_size, global_cond=global_cond)

        # 从当前帧开始取 n_action_steps
        start = n_obs_steps - 1
        end = start + self.config.n_action_steps
        return actions[:, start:end]


    def compute_loss(self, batch: dict[str, Tensor]) -> Tensor:
        # ---- 必要键校验：action & padding ----
        required_keys = {"action", "action_is_pad"}
        if self.config.use_state:
            required_keys.add("observation.state")
        missing = required_keys - set(batch.keys())
        assert not missing, f"Missing keys: {missing}"

        # 至少有 images 或 env（无 state 消融时需要条件，否则退化成无条件）
        assert "observation.images" in batch or "observation.environment_state" in batch, \
            "Need at least images or environment_state as condition."

        # ---- 时间长度一致性检查 ----
        horizon = batch["action"].shape[1]
        assert horizon == self.config.horizon, \
            f"horizon={horizon} != config.horizon={self.config.horizon}"

        # 推断 n_obs_steps（优先 state，其次 images，最后用 config）
        if self.config.use_state and "observation.state" in batch:
            n_obs_steps = batch["observation.state"].shape[1]
        elif "observation.images" in batch:
            n_obs_steps = batch["observation.images"].shape[1]
        else:
            n_obs_steps = self.config.n_obs_steps
        assert n_obs_steps == self.config.n_obs_steps, \
            f"Got n_obs_steps={n_obs_steps}, but config.n_obs_steps={self.config.n_obs_steps}"

        # ---- 条件编码 ----
        global_cond = self._prepare_global_conditioning(batch)  # [B, global_cond_dim]

        # ---- 前向扩散与预测 ----
        trajectory = batch["action"]                             # [B, H, A]
        eps = torch.randn_like(trajectory)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (trajectory.shape[0],), device=trajectory.device
        ).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, eps, timesteps)
        pred = self.unet(noisy_trajectory, timesteps, global_cond=global_cond)

        # ---- 目标选择 ----
        if self.config.prediction_type == "epsilon":
            target = eps
        elif self.config.prediction_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {self.config.prediction_type}")

        # ---- 损失与掩码 ----
        loss = F.mse_loss(pred, target, reduction="none")        # [B, H, A]
        if self.config.do_mask_loss_for_padding:
            if "action_is_pad" not in batch:
                raise ValueError(
                    "You need to provide 'action_is_pad' in the batch when "
                    f"{self.config.do_mask_loss_for_padding=}."
                )
            in_episode_bound = ~batch["action_is_pad"]           # [B, H]
            loss = loss * in_episode_bound.unsqueeze(-1)         # [B, H, A]

        self._vis_counter += 1

        return loss.mean()
    
    def set_eval_visualizer(self, eval_vis_acc):
        if hasattr(self, "rgb_encoder"):
            self.rgb_encoder.eval_vis_acc = eval_vis_acc
