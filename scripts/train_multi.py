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


"""
Multi-device training entrypoint.

Example:
    DATA_DIR=data CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 \
      python lerobot/scripts/train_multi.py \
      dataset_repo_id=myf/pick_Changtiao \
      policy=diffusion \
      env=ur5_real \
      hydra.run.dir=outputs/train/pick_diffusion \
      hydra.job.name=diffusion_ur5_pick \
      wandb.enable=false
"""
import warnings
warnings.filterwarnings("ignore", message="The video decoding and encoding capabilities of torchvision")
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from safetensors.torch import load_file as safe_load_file
from hydra.core.hydra_config import HydraConfig
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from pprint import pformat
from threading import Lock

import hydra
import numpy as np
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from deepdiff import DeepDiff 
from omegaconf import DictConfig, ListConfig, OmegaConf
from termcolor import colored
from torch import nn

from lerobot.common.datasets.factory import make_dataset, resolve_delta_timestamps
from lerobot.common.datasets.lerobot_dataset import MultiLeRobotDataset
from lerobot.common.datasets.online_buffer import OnlineBuffer, compute_sampler_weights
from lerobot.common.datasets.sampler import EpisodeAwareSampler
from lerobot.common.datasets.utils import cycle
from lerobot.common.envs.factory import make_env
from lerobot.common.logger import Logger, log_output_dir
from lerobot.common.policies.factory import make_policy
from lerobot.common.policies.policy_protocol import PolicyWithUpdate
from lerobot.common.policies.utils import get_device_from_parameters
from lerobot.common.utils.utils import (
    format_big_number,
    get_safe_torch_device,
    init_hydra_config,
    init_logging,
    set_global_seed,
)
from lerobot.scripts.eval import eval_policy

"""
    功能：根据策略类型创建优化器和学习率调度器。
        逐句逻辑：
        对不同策略 (act, diffusion, tdmpc, vqbet) 构造不同类型优化器；
        act: backbone 参数单独设定较小学习率；
        diffusion: 用 HuggingFace 的调度器；
        vqbet: 用自定义的优化器类。
        返回：optimizer, lr_scheduler
"""
def make_optimizer_and_scheduler(cfg, policy):
    if cfg.policy.name == "act":
        optimizer_params_dicts = [
            {
                "params": [
                    p
                    for n, p in policy.named_parameters()
                    if not n.startswith("model.backbone") and p.requires_grad
                ]
            },
            {
                "params": [
                    p
                    for n, p in policy.named_parameters()
                    if n.startswith("model.backbone") and p.requires_grad
                ],
                "lr": cfg.training.lr_backbone,
            },
        ]
        optimizer = torch.optim.AdamW(
            optimizer_params_dicts, lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
        )
        lr_scheduler = None
    elif cfg.policy.name == "diffusion":
        optimizer = torch.optim.Adam(
            policy.diffusion.parameters(),
            cfg.training.lr,
            cfg.training.adam_betas,
            cfg.training.adam_eps,
            cfg.training.adam_weight_decay,
        )
        from diffusers.optimization import get_scheduler

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=cfg.training.offline_steps,
        )
    elif policy.name == "tdmpc":
        optimizer = torch.optim.Adam(policy.parameters(), cfg.training.lr)
        lr_scheduler = None
    elif cfg.policy.name == "vqbet":
        from lerobot.common.policies.vqbet.modeling_vqbet import VQBeTOptimizer, VQBeTScheduler

        optimizer = VQBeTOptimizer(policy, cfg)
        lr_scheduler = VQBeTScheduler(optimizer, cfg)
    else:
        raise NotImplementedError()

    return optimizer, lr_scheduler


"""
    功能：执行一次训练更新，
    包括：
        前向传播
        自动混合精度
        loss.backward + 梯度裁剪
        optimizer.step + lr_scheduler.step
        保存日志（如 loss, grad_norm）

    关键点：
        用 GradScaler 处理 AMP；
        用 torch.autocast() 开启混合精度；
        如果策略继承了 PolicyWithUpdate（例如 EMA 策略），也会执行 policy.update()。
"""
def update_policy(
    policy, 
    batch, 
    optimizer, 
    grad_clip_norm, 
    grad_scaler, 
    accelerator, 
    lr_scheduler=None, 
    use_amp=False, 
    lock=None
):

    """Returns a dictionary of items for logging."""
    start_time = time.perf_counter()
    device = get_device_from_parameters(policy)
    policy.train()
    with torch.autocast(device_type=device.type) if use_amp else nullcontext():
        output_dict = policy.forward(batch)
        loss = output_dict["loss"]

    grad_scaler.scale(loss).backward()
    grad_scaler.unscale_(optimizer)

    grad_norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(), grad_clip_norm, error_if_nonfinite=False
    )

    with lock if lock is not None else nullcontext():
        grad_scaler.step(optimizer)
    grad_scaler.update()
    optimizer.zero_grad()

    if lr_scheduler is not None:
        lr_scheduler.step()

    if isinstance(policy, PolicyWithUpdate):
        # To possibly update an internal buffer (for instance an Exponential Moving Average like in TDMPC).
        policy.update()
    
    info = {
        "loss": loss.item(),
        "grad_norm": float(grad_norm),
        "lr": optimizer.param_groups[0]["lr"],
        "update_s": time.perf_counter() - start_time,
        **{k: v for k, v in output_dict.items() if k != "loss"},
    }
    info.update({k: v for k, v in output_dict.items() if k not in info})

    return info

"""
    功能：记录训练/评估日志（包括 step, sample 数,loss,eval 成功率等），并输出到 wandb 和终端。
"""
def log_train_info(logger: Logger, info, step, cfg, dataset, is_online, accelerator):
    loss = info["loss"]
    grad_norm = info["grad_norm"]
    lr = info["lr"]
    update_s = info["update_s"]
    dataloading_s = info["dataloading_s"]
    
    # TODO 注意一下每个量的含义
    # 一个样本是一对（观察结果、操作），其中观察结果和操作
    # 可以是多个时间戳。在一个批次中，我们有 `batch_size`` 样本的数量。
    num_samples = (step + 1) * cfg.training.batch_size
    avg_samples_per_ep = dataset.num_samples / dataset.num_episodes
    num_episodes = num_samples / avg_samples_per_ep
    num_epochs = num_samples / dataset.num_samples
    log_items = [
        f"step:{format_big_number(step)}",
        # 培训期间看到的样本数
        f"smpl:{format_big_number(num_samples)}",
        # 培训期间看到的事件次数
        f"ep:{format_big_number(num_episodes)}",
        # 所有独特样本的出现次数
        f"epch:{num_epochs:.2f}",
        f"loss:{loss:.3f}",
        f"grdn:{grad_norm:.3f}",
        f"lr:{lr:0.1e}",
        # 秒
        f"updt_s:{update_s:.3f}",
        f"data_s:{dataloading_s:.3f}",  # # 如果不为 ~0，则是 CPU 或 io 出现了瓶颈
    ]
    if accelerator.is_main_process:
        logging.info(" ".join(log_items))

    info["step"] = step
    info["num_samples"] = num_samples
    info["num_episodes"] = num_episodes
    info["num_epochs"] = num_epochs
    info["is_online"] = is_online

    logger.log_dict(info, step, mode="train")


def log_eval_info(logger, info, step, cfg, dataset, is_online, accelerator):
    eval_s = info["eval_s"]
    avg_sum_reward = info["avg_sum_reward"]
    pc_success = info["pc_success"]

    # A sample is an (observation,action) pair, where observation and action
    # can be on multiple timestamps. In a batch, we have `batch_size`` number of samples.
    num_samples = (step + 1) * cfg.training.batch_size
    avg_samples_per_ep = dataset.num_samples / dataset.num_episodes
    num_episodes = num_samples / avg_samples_per_ep
    num_epochs = num_samples / dataset.num_samples
    log_items = [
        f"step:{format_big_number(step)}",
        # number of samples seen during training
        f"smpl:{format_big_number(num_samples)}",
        # number of episodes seen during training
        f"ep:{format_big_number(num_episodes)}",
        # number of time all unique samples are seen
        f"epch:{num_epochs:.2f}",
        f"∑rwrd:{avg_sum_reward:.3f}",
        f"success:{pc_success:.1f}%",
        f"eval_s:{eval_s:.3f}",
    ]

    if accelerator.is_main_process:
        logging.info(" ".join(log_items))

    info["step"] = step
    info["num_samples"] = num_samples
    info["num_episodes"] = num_episodes
    info["num_epochs"] = num_epochs
    info["is_online"] = is_online

    logger.log_dict(info, step, mode="eval")


def train(cfg: DictConfig, out_dir: str | None = None, job_name: str | None = None):
    if out_dir is None:
        raise NotImplementedError()
    if job_name is None:
        raise NotImplementedError()

    # 初始化日志系统；打印完整配置（含所有合并参数）
    init_logging()

    if cfg.training.online_steps > 0 and isinstance(cfg.dataset_repo_id, ListConfig):
        raise NotImplementedError("Online training with LeRobotMultiDataset is not implemented.")

    # ✅ 提前创建 accelerator，避免在 resume 分支中还未定义就被引用
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=True,           # 关键：允许本轮未参与 loss 的参数
        gradient_as_bucket_view=True           # 常见优化项，可选
    )
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    if torch.cuda.is_available():
        torch.cuda.set_device(accelerator.local_process_index)
    device = accelerator.device
    print(f"[GPU {accelerator.process_index}] Batch size per device: {cfg.training.batch_size}")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    #  ========== 断点续训检查 ========== 
    # 如果要恢复运行，我们需要检查日志目录中是否存在检查点，并检查提供的配置与检查点配置之间是否存在差异。 
    if cfg.resume:
        # 没有检查点时不能 resume
        if not Logger.get_last_checkpoint_dir(out_dir).exists():
            raise RuntimeError(
                "You have set resume=True, but there is no model checkpoint in "
                f"{Logger.get_last_checkpoint_dir(out_dir)}"
            )
        # # 加载上次训练的 config.yaml
        checkpoint_cfg_path = str(Logger.get_last_pretrained_model_dir(out_dir) / "config.yaml")
        if accelerator.is_main_process:
            logging.info(
                colored(
                    "You have set resume=True, indicating that you wish to resume a run",
                    color="yellow",
                    attrs=["bold"],
                )
            )
        # 从上一个检查点获取配置文件。
        checkpoint_cfg = init_hydra_config(checkpoint_cfg_path)
        # 检查检查点配置和提供的配置之间的差异。
        # hack会提前解决 delta_timestamps 问题，以便正确地进行差异分析。
        # 比较当前 config 和 checkpoint 的差异
        resolve_delta_timestamps(cfg)
        diff = DeepDiff(OmegaConf.to_container(checkpoint_cfg), OmegaConf.to_container(cfg))
        # 忽略 `resume` 和参数。
        if "values_changed" in diff and "root['resume']" in diff["values_changed"]:
            del diff["values_changed"]["root['resume']"]
        # 记录关于检查点配置与所提供配置之间差异的警告。
        if len(diff) > 0:
            logging.warning(
                "At least one difference was detected between the checkpoint configuration and "
                f"the provided configuration: \n{pformat(diff)}\nNote that the checkpoint configuration "
                "takes precedence.",
            )
        # 使用检查点配置代替提供的配置（但保留 `resume` 参数）。
        cfg = checkpoint_cfg
        cfg.resume = True
    # 如果不是 resume，但 checkpoint 文件夹已存在，报错提示应显式开启 resume
    elif Logger.get_last_checkpoint_dir(out_dir).exists():
        raise RuntimeError(
            f"The configured output directory {Logger.get_last_checkpoint_dir(out_dir)} already exists. If "
            "you meant to resume training, please use `resume=true` in your command or yaml configuration."
        )

    # ========== Eval 配置检查 ==========
    if cfg.eval.batch_size > cfg.eval.n_episodes:
        raise ValueError(
            "The eval batch size is greater than the number of eval episodes "
            f"({cfg.eval.batch_size} > {cfg.eval.n_episodes}). As a result, {cfg.eval.batch_size} "
            f"eval environments will be instantiated, but only {cfg.eval.n_episodes} will be used. "
            "This might significantly slow down evaluation. To fix this, you should update your command "
            f"to increase the number of episodes to match the batch size (e.g. `eval.n_episodes={cfg.eval.batch_size}`), "
            f"or lower the batch size (e.g. `eval.batch_size={cfg.eval.n_episodes}`)."
        )

    # ========== 初始化日志器和随机数 ==========
    logger = Logger(cfg, out_dir, wandb_job_name=job_name)

    set_global_seed(cfg.seed)

    if accelerator.is_main_process:
        logging.info(pformat(OmegaConf.to_container(cfg)))

    # ========== 数据集加载 ==========
    if accelerator.is_main_process:
        logging.info("make_dataset")
    offline_dataset = make_dataset(cfg)
    if accelerator.is_main_process and isinstance(offline_dataset, MultiLeRobotDataset):
        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(offline_dataset.repo_id_to_index , indent=2)}"
        )


    # ========== 创建评估环境 ==========
    # Create environment used for evaluating checkpoints during training on simulation data.
    # On real-world data, no need to create an environment as evaluations are done outside train.py,using the eval.py instead, with gym_dora environment and dora-rs.
    eval_env = None
    if cfg.training.eval_freq > 0:
        if accelerator.is_main_process:
            logging.info("make_env")
        eval_env = make_env(cfg)

    # ========== 构建策略模型 ==========
    if accelerator.is_main_process:
        logging.info("make_policy")
    # ✅ 只在主进程创建 TB writer（避免多进程并发写）
    writer = SummaryWriter(log_dir=Path(out_dir) / "tb") if accelerator.is_main_process else None

    policy = make_policy(
        hydra_cfg=cfg,
        dataset_stats=offline_dataset.stats if not cfg.resume else None,
        pretrained_policy_name_or_path=str(logger.last_pretrained_model_dir) if cfg.resume else None,
        writer=writer,  # ✅ 传给 DiffusionPolicy -> DiffusionModel -> RgbEncoder
    )
    assert isinstance(policy, nn.Module)

    # ========== 优化器与调度器 ==========
    # 创建优化器和调度器
    # 临时将优化器移出策略
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
    from torch.cuda.amp import GradScaler  # 若顶部还没导入，加这一句
    grad_scaler = GradScaler(enabled=cfg.policy.use_amp)

    if lr_scheduler is not None:
        policy, optimizer, lr_scheduler = accelerator.prepare(policy, optimizer, lr_scheduler)
    else:
        policy, optimizer = accelerator.prepare(policy, optimizer)


    step = 0  # 策略更新次数（前向 + 后向 + 优化）

    if cfg.resume:
        step = logger.load_last_training_state(optimizer, lr_scheduler)

    # ========== 打印模型统计信息 ==========
    num_learnable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in policy.parameters())

    log_output_dir(out_dir)
    if accelerator.is_main_process:
        logging.info(f"{cfg.env.task=}")
        logging.info(f"{cfg.training.offline_steps=} ({format_big_number(cfg.training.offline_steps)})")
        logging.info(f"{cfg.training.online_steps=}")
        logging.info(f"{offline_dataset.num_samples=} ({format_big_number(offline_dataset.num_samples)})")
        logging.info(f"{offline_dataset.num_episodes=}")
        logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
        logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    # ========== 定义评估与保存检查点函数 ==========
    # 注意：该助手将在离线和在线培训循环中使用。
    def evaluate_and_checkpoint_if_needed(step, is_online):
        # 生成格式化的 step 字符串（如 000042）用于目录命名
        _num_digits = max(6, len(str(cfg.training.offline_steps + cfg.training.online_steps)))
        step_identifier = f"{step:0{_num_digits}d}"

        # 每 eval_freq 次评估策略
        if cfg.training.eval_freq > 0 and step % cfg.training.eval_freq == 0:
            if accelerator.is_main_process:
                logging.info(f"Eval policy at step {step}")
            with torch.no_grad(), torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext():
                assert eval_env is not None
                eval_info = eval_policy(
                    eval_env,
                    policy,
                    cfg.eval.n_episodes,
                    videos_dir=Path(out_dir) / "eval" / f"videos_step_{step_identifier}",
                    max_episodes_rendered=4,
                    start_seed=cfg.seed,
                )
            log_eval_info(logger, eval_info["aggregated"], step, cfg, offline_dataset, is_online=is_online, accelerator=accelerator)
            if cfg.wandb.enable:
                logger.log_video(eval_info["video_paths"][0], step, mode="eval")
            if accelerator.is_main_process:
                logging.info("Resume training")

        # 每 save_freq 次保存 checkpoint
        if cfg.training.save_checkpoint and (
            step % cfg.training.save_freq == 0
            or step == cfg.training.offline_steps + cfg.training.online_steps
        ):
            if accelerator.is_main_process:
                logging.info(f"Checkpoint policy after step {step}")
                # 注意：保存时以步骤作为标识符，格式至少为 6 位数，必要时可更多。
                # 必要时可多一些（至少选择 6 位，以保持一致性，但又不显得过多）。
                to_save = accelerator.unwrap_model(policy)
                logger.save_checkpoint(
                    step,
                    to_save,
                    optimizer,
                    lr_scheduler,
                    identifier=step_identifier,
                )
                logging.info("Resume training")
            # （可选）让其他 rank 等主进程保存完再继续
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

    # ========== 创建 offline training dataloader ==========
    # 为离线培训创建数据加载器
    if cfg.training.get("drop_n_last_frames"):
        shuffle = False
        sampler = EpisodeAwareSampler(
            offline_dataset.episode_data_index,
            drop_n_last_frames=cfg.training.drop_n_last_frames,
            shuffle=True,
        )
    else:
        shuffle = True
        sampler = None
    dataloader = torch.utils.data.DataLoader(
        offline_dataset,
        num_workers=cfg.training.num_workers,
        batch_size=cfg.training.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        pin_memory=device.type != "cpu",
        drop_last=False,
    )
    dataloader = accelerator.prepare(dataloader)
    dl_iter = cycle(dataloader)

    # ========== Offline training 主循环 ==========
    policy.train()
    offline_step = 0
    for _ in range(step, cfg.training.offline_steps):
        if offline_step == 0 and accelerator.is_main_process:
            logging.info("Start offline training on a fixed dataset")

        start_time = time.perf_counter()
        batch = next(dl_iter)
        dataloading_s = time.perf_counter() - start_time

        # 将数据 batch 移动到目标设备上
        for key in batch:
            batch[key] = batch[key].to(device, non_blocking=True)

        # 执行策略更新（前向 + 反向 + 梯度裁剪 + 优化）
        train_info = update_policy(
            policy,
            batch,
            optimizer,
            cfg.training.grad_clip_norm,
            grad_scaler=grad_scaler,
            accelerator=accelerator,
            lr_scheduler=lr_scheduler,
            use_amp=cfg.policy.use_amp,
        )

        train_info["dataloading_s"] = dataloading_s

        # 每 log_freq 步记录一次训练信息
        if step % cfg.training.log_freq == 0:
            log_train_info(logger, train_info, step, cfg, offline_dataset, is_online=False, accelerator=accelerator)

        # 注意：evaluate_and_checkpoint_if_needed（评估和检查点）会在第 `step`次训练更新完成后***发生、
        # 所以我们将步骤 + 1 传入。
        # 每步训练完之后检查是否需要评估或保存模型
        evaluate_and_checkpoint_if_needed(step + 1, is_online=False)

        step += 1
        offline_step += 1  # noqa: SIM113

    # ========== 若不启用 online training，直接结束 ==========
    if cfg.training.online_steps == 0:
        if eval_env:
            eval_env.close()
        if accelerator.is_main_process:
            logging.info("End of training")

        accelerator.wait_for_everyone()
        accelerator.end_training()

        return

    # 在线训练。

    # 创建一个环境，专门用于从政策推出开始收集在线插曲。
    online_env = make_env(cfg, n_envs=cfg.training.online_rollout_batch_size)
    resolve_delta_timestamps(cfg)
    online_buffer_path = logger.log_dir / "online_buffer"
    if cfg.resume and not online_buffer_path.exists():
        # 如果要恢复运行，我们默认使用保存的在线缓冲区的数据形状和缓冲区容量。
        logging.warning(
            "When online training is resumed, we load the latest online buffer from the prior run, "
            "and this might not coincide with the state of the buffer as it was at the moment the checkpoint "
            "was made. This is because the online buffer is updated on disk during training, independently "
            "of our explicit checkpointing mechanisms."
        )
    # 创建 OnlineBuffer 对象，用于存储在线 rollout 数据
    online_dataset = OnlineBuffer(
        online_buffer_path,
        data_spec={
            **{k: {"shape": v, "dtype": np.dtype("float32")} for k, v in policy.config.input_shapes.items()},
            **{k: {"shape": v, "dtype": np.dtype("float32")} for k, v in policy.config.output_shapes.items()},
            "next.reward": {"shape": (), "dtype": np.dtype("float32")},
            "next.done": {"shape": (), "dtype": np.dtype("?")},
            "next.success": {"shape": (), "dtype": np.dtype("?")},
        },
        buffer_capacity=cfg.training.online_buffer_capacity,
        fps=online_env.unwrapped.metadata["render_fps"],
        delta_timestamps=cfg.training.delta_timestamps,
    )

    # 是否使用异步 rollout（使用 deepcopy 策略避免多线程冲突）
    # 如果我们要异步进行在线推广，则要 deepcopy 用于在线推广的策略（这使在线发布与培训更新同时进行成为可能）。
    online_rollout_policy = deepcopy(policy) if cfg.training.do_online_rollout_async else policy

    # 为在线培训创建数据加载器。
    # 构造 offline + online 的混合数据集与采样器
    concat_dataset = torch.utils.data.ConcatDataset([offline_dataset, online_dataset])
    sampler_weights = compute_sampler_weights(
        offline_dataset,
        offline_drop_n_last_frames=cfg.training.get("drop_n_last_frames", 0),
        online_dataset=online_dataset,
        # +1 因为在线滚动会为 “最终观察 ”返回一个额外的帧。注意：离线数据集中没有最终观测数据，但我们可能会在将来添加。
        online_drop_n_last_frames=cfg.training.get("drop_n_last_frames", 0) + 1,
        online_sampling_ratio=cfg.training.online_sampling_ratio,
    )
    sampler = torch.utils.data.WeightedRandomSampler(
        sampler_weights,
        num_samples=len(concat_dataset),
        replacement=True,
    )
    dataloader = torch.utils.data.DataLoader(
        concat_dataset,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        sampler=sampler,
        pin_memory=device.type != "cpu",
        drop_last=True,
    )
    dl_iter = cycle(dataloader)

    # ========== 异步 rollout 控制器 ==========
    # 用于异步在线推出的锁和线程池执行器。当异步模式被禁用时、这些执行器仍在使用，但实际上什么也不做。
    lock = Lock()
    # 注：1 个工人，因为我们一次只想运行一组在线推出。滚动的批量并行化在作业中处理。
    executor = ThreadPoolExecutor(max_workers=1)

    online_step = 0
    online_rollout_s = 0  # 在线推广所需时间
    update_online_buffer_s = 0  # 用在线推出数据更新在线缓冲区所需的时间
    # 等待在线缓冲区完成更新的时间。这与使用异步联机推出选项有关。
    await_update_online_buffer_s = 0
    rollout_start_seed = cfg.training.online_env_seed

    while True:
        if online_step == cfg.training.online_steps:
            break

        if accelerator.is_main_process and online_step == 0:
            logging.info("Start online training by interacting with environment")

        # 定义 rollout + 更新 online buffer 的函数
        def sample_trajectory_and_update_buffer():
            nonlocal rollout_start_seed
            with lock:
                online_rollout_policy.load_state_dict(policy.state_dict())
            online_rollout_policy.eval()
            start_rollout_time = time.perf_counter()
            with torch.no_grad():
                eval_info = eval_policy(
                    online_env,
                    online_rollout_policy,
                    n_episodes=cfg.training.online_rollout_n_episodes,
                    max_episodes_rendered=min(10, cfg.training.online_rollout_n_episodes),
                    videos_dir=logger.log_dir / "online_rollout_videos",
                    return_episode_data=True,
                    start_seed=(
                        rollout_start_seed := (rollout_start_seed + cfg.training.batch_size) % 1000000
                    ),
                )
            online_rollout_s = time.perf_counter() - start_rollout_time

            with lock:
                start_update_buffer_time = time.perf_counter()
                online_dataset.add_data(eval_info["episodes"])

                # 更新采样时使用的数据集连接长度。
                concat_dataset.cumulative_sizes = concat_dataset.cumsum(concat_dataset.datasets)

                # 更新抽样权重。
                sampler.weights = compute_sampler_weights(
                    offline_dataset,
                    offline_drop_n_last_frames=cfg.training.get("drop_n_last_frames", 0),
                    online_dataset=online_dataset,
                    # +1 因为在线滚动会为 “最终观察 ”返回一个额外的帧。注意：离线数据集中没有最终观测数据，但我们可能会在将来添加。
                    online_drop_n_last_frames=cfg.training.get("drop_n_last_frames", 0) + 1,
                    online_sampling_ratio=cfg.training.online_sampling_ratio,
                )
                sampler.num_samples = len(concat_dataset)

                update_online_buffer_s = time.perf_counter() - start_update_buffer_time

            return online_rollout_s, update_online_buffer_s

        # 提交 rollout 任务到线程池（异步 or 同步）
        future = executor.submit(sample_trajectory_and_update_buffer)
        # 如果我们没有同步推出，或者缓冲区中还没有足够的示例，请在这里等待，直到推出和缓冲区更新完成后，再继续策略更新步骤。
        if (
            not cfg.training.do_online_rollout_async
            or len(online_dataset) <= cfg.training.online_buffer_seed_size
        ):
            online_rollout_s, update_online_buffer_s = future.result()

        if len(online_dataset) <= cfg.training.online_buffer_seed_size:
            if accelerator.is_main_process:
                logging.info(
                    f"Seeding online buffer: {len(online_dataset)}/{cfg.training.online_buffer_seed_size}"
                )
            continue

        # ========== 在线训练（用 concat dataset 训练） ==========
        policy.train()
        for _ in range(cfg.training.online_steps_between_rollouts):
            with lock:
                start_time = time.perf_counter()
                batch = next(dl_iter)
                dataloading_s = time.perf_counter() - start_time

            for key in batch:
                batch[key] = batch[key].to(device, non_blocking=True)

            train_info = update_policy(
                policy,
                batch,
                optimizer,
                cfg.training.grad_clip_norm,
                grad_scaler=grad_scaler,
                accelerator=accelerator,
                lr_scheduler=lr_scheduler,
                use_amp=cfg.use_amp,

            )

            train_info["dataloading_s"] = dataloading_s
            train_info["online_rollout_s"] = online_rollout_s
            train_info["update_online_buffer_s"] = update_online_buffer_s
            train_info["await_update_online_buffer_s"] = await_update_online_buffer_s
            with lock:
                train_info["online_buffer_size"] = len(online_dataset)

            if step % cfg.training.log_freq == 0:
                log_train_info(logger, train_info, step, cfg, online_dataset, is_online=True, accelerator=accelerator)

            # 注意：evaluate_and_checkpoint_if_needed（评估和检查点）会在第 `step`th训练更新完成后***发生、所以我们将步骤 + 1 传入。
            evaluate_and_checkpoint_if_needed(step + 1, is_online=True)

            step += 1
            online_step += 1

        # 如果我们进行的是异步发布，那么现在应该等到发布完成后再进行下一批发布。
        # 若使用异步 rollout，此处等待线程完成更新
        if future.running():
            start = time.perf_counter()
            online_rollout_s, update_online_buffer_s = future.result()
            await_update_online_buffer_s = time.perf_counter() - start

        if online_step >= cfg.training.online_steps:
            break

    if eval_env:
        eval_env.close()
    if accelerator.is_main_process:
        logging.info("End of training")


# ========== 训练脚本入口点：命令行模式 ==========
@hydra.main(version_base="1.2", config_name="default", config_path="../configs")
def train_cli(cfg: dict):
    # 通过 Hydra 注入配置，并调用主训练函数
    train(
        cfg,
        out_dir=hydra.core.hydra_config.HydraConfig.get().run.dir,
        job_name=hydra.core.hydra_config.HydraConfig.get().job.name,
    )

# ========== Jupyter Notebook 启动接口 ==========
def train_notebook(out_dir=None, job_name=None, config_name="default", config_path="../configs"):
    from hydra import compose, initialize

    # 清除旧的 Hydra 实例，重新初始化配置上下文
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    initialize(config_path=config_path)
    cfg = compose(config_name=config_name)

    # 调用主训练函数
    train(cfg, out_dir=out_dir, job_name=job_name)


if __name__ == "__main__":
    train_cli()
