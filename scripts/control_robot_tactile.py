"""
控制机器人的实用工具。

可用于记录数据集、重放已记录的情节、在机器人上运行策略
并记录评估数据集，以及在必要时重新校准机器人。

使用举例：

- 重新校准机器人
```bash
python lerobot/scripts/control_robot.py calibrate
```

- 以最高频率（预计 ~200 Hz）无限远距操作，用 CTRL+C 退出：
```bash
python lerobot/scripts/control_robot.py teleoperate

# 从机器人定义中移除摄像头。python lerobot/scripts/control_robot.py
python lerobot/scripts/control_robot.py teleoperate --robot-overrides '~cameras'
```

python lerobot/scripts/control_robot.py record --robot-path lerobot/configs/robot/gello_ur5.yaml --repo-id cheney/dish --num-episodes 100

- 以 30 Hz 的有限频率进行无限遥控，以模拟数据记录频率：
```bash
python lerobot/scripts/control_robot.py teleoperate \
    --fps 30
```

键盘控制: 在记录模式下可以使用键盘控制流程:
    右箭头: 提前结束当前片段/重置
    左箭头: 重新记录当前片段
    ESC: 停止记录

- 录制一集以测试重放：
```bash
python lerobot/scripts/control_robot.py record \
    --fps 30 \
    --root tmp/data \
    --repo-id $USER/koch_test \
    --num-episodes 1 \
    --run-compute-stats 0
```

- 可视化数据集：
python lerobot/scripts/visualize_dataset_html.py --root data --repo-id myf/act_Fangkuai_4
```bash
python lerobot/scripts/visualize_dataset.py \
    --root tmp/data \
    --repo-id myf/act \
    --episode-index 0
```

- 重放测试片段
```bash
python lerobot/scripts/control_robot.py replay \
    --fps 30 \
    --root tmp/data \
    --repo-id $USER/koch_test \
    --episode 0
```

- 录制完整的数据集以训练策略，2 秒钟预热，
每集录制 30 秒钟，每集之间用 10 秒钟重置环境：
            监听方向键和 Esc：
                右键：提前终止当前 episode；
                左键：提前终止并重新采集该 episode；
                Esc：完全退出采集。
                回车：开始下一轮采集
```bash
python lerobot/scripts/control_robot.py record \
    --fps 30 \
    --root data \
    --repo-id myf/Fangkuai_80_1 \
    --num-episodes 0 \
    --warmup-time-s 2 \
    --episode-time-s 20 \
    --reset-time-s 10
```

**注意**： 您可以使用键盘控制数据记录流程。
- 录制一集时，轻按右箭头键“->”可提前退出，并重新设置环境。
- 在重置环境时，点击右箭头键“->”提前退出，并进入下一集的录制。
- 点击左方向键“<-”提前退出并重新录制当前剧情。
- 点击转义键 “esc ”停止数据记录。
这可能需要 sudo 权限，以允许终端监控键盘事件。

**注意***： 您可以通过运行两次相同的数据记录命令来恢复/继续数据记录。
要避免因删除数据集而恢复数据记录，请使用“-force-override 1”。

- 使用 ACT 策略对该数据集进行训练：
```bash
DATA_DIR=data python lerobot/scripts/train.py \
    policy=act_koch_real \
    env=koch_real \
    dataset_repo_id=$USER/koch_pick_place_lego \
    hydra.run.dir=outputs/train/act_koch_real
```        for name in self.follower_arms:
            self.follower_arms[name].set_joint_state(finally_pose_deg)


- 在机器人上运行预训练策略
python lerobot/scripts/control_robot.py record \
  --robot-path lerobot/configs/robot/gello_ur5.yaml \
  --fps 30 \
  --root data\
  --repo-id test/Fangkuai_singleC_80_diffusion \
  --tags tutorial eval \
  --warmup-time-s 5 \
  --episode-time-s 30 \
  --reset-time-s 30 \
  --num-episodes 20 \
  -p outputs/train/Fangkuai/singleC_80_diffusion/checkpoints/last/pretrained_model



```bash
python lerobot/scripts/control_robot.py record \
    --fps 30 \
    --root data \
    --repo-id $USER/eval_act_koch_real \
    --num-episodes 10 \
    --warmup-time-s 2 \
    --episode-time-s 30 \
    --reset-time-s 10python lerobot/scripts/control_robot.py record \
  --robot-path lerobot/configs/robot/gello_ur5.yaml \
  --fps 30 \
  --root data\
  --repo-id test/Fangkuai_singleC_80_diffusion \
  --tags tutorial eval \
  --warmup-time-s 5 \
  --episode-time-s 30 \
  --reset-time-s 30 \
  --num-episodes 20 \
  -p outputs/train/Fangkuai/singleC_80_diffusion/checkpoints/last/pretrained_model
"""

import argparse
import concurrent.futures
import json
import logging
import os
import platform
import shutil
import time
import traceback
from contextlib import nullcontext
from functools import cache
from pathlib import Path
import numpy as np

import cv2
import torch
import tqdm
from omegaconf import DictConfig
from PIL import Image
from termcolor import colored

from lerobot.common.datasets.compute_stats import compute_stats # 统计数据集的一些信息
from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset # 自定义数据集类，封装了 .pth 文件的读取和转换
from lerobot.common.datasets.push_dataset_to_hub.aloha_hdf5_format import to_hf_dataset # 将本地数据转换成 Hugging Face 可上传格式
from lerobot.common.datasets.push_dataset_to_hub.utils import concatenate_episodes, get_default_encoding # concatenate_episodes 将多个 .pth 片段合并成完整的数据集, get_default_encoding()：视频编码参数（用于 mp4 编码）
from lerobot.common.datasets.utils import calculate_episode_data_index, create_branch # calculate_episode_data_index()：为 HuggingFace 格式数据添加 “起止索引” 字段,create_branch()：在 HuggingFace Hub 创建一个分支，存放数据集
from lerobot.common.datasets.video_utils import encode_video_frames # 将一帧帧 PNG 图像编码成 .mp4 视频，底层通过 ffmpeg 实现
from lerobot.common.policies.factory import make_policy # make_policy：根据策略模型名称 + 配置文件创建模型（比如 ACT）
from lerobot.common.robot_devices.robots.factory import make_robot # make_robot：根据 yaml 配置实例化机器人类，支持 UR5、GELLO 等
from lerobot.common.robot_devices.robots.utils import Robot
from lerobot.common.utils.utils import get_safe_torch_device, init_hydra_config, init_logging, set_global_seed # get_safe_torch_device() 检测系统是否有 CUDA，返回合适设备（cuda 或 cpu）,init_hydra_config()：读取 .yaml 配置并返回 DictConfig 对象
from lerobot.scripts.eval import get_pretrained_policy_path # 从另一个脚本 eval.py 中导入函数，用于根据参数获取模型的路径,!!!!!实现“命令行直接运行模型”的功能
from lerobot.scripts.push_dataset_to_hub import (
    push_dataset_card_to_hub,
    push_meta_data_to_hub,
    push_videos_to_hub,
    save_meta_data,
)


########################################################################################
# 实用工具函数
########################################################################################

# 通过系统语音合成朗读文本
# 输入:
#   text: 要朗读的文本
#   blocking: 是否阻塞执行直到朗读完成
def say(text, blocking=False):
    # Check if mac, linux, or windows.
    if platform.system() == "Darwin":
        cmd = f'say "{text}"'
    elif platform.system() == "Linux":
        cmd = f'spd-say "{text}"'
    elif platform.system() == "Windows":
        cmd = (
            'PowerShell -Command "Add-Type -AssemblyName System.Speech; '
            f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')\""
        )

    if not blocking and platform.system() in ["Darwin", "Linux"]:
        # TODO(rcadene):  使其适用于 Windows
        # 使用逗号在后台运行命令
        cmd += " &"

    os.system(cmd)


def save_image(img_tensor, key, frame_index, episode_index, videos_dir):
    """
    将输入的张量图像保存到指定路径（RNG文件）下。
    
    Args:
        img_tensor (Tensor): 输入的张量图像，形状为 (H, W, C)，数据类型为 float32 或 uint8。
        key (str): 图像保存路径的标识字符串。
        frame_index (int): 当前帧的索引号。
        episode_index (int): 当前片段的索引号。
        videos_dir (Path): 图像保存路径的根目录。
    
    Returns:
        None
    
    """
    img = Image.fromarray(img_tensor.numpy())
    path = videos_dir / f"{key}_episode_{episode_index:06d}" / f"frame_{frame_index:06d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path), quality=100)

# 功能: 精确等待指定时间
# 输入: seconds: 等待秒数
def busy_wait(seconds):
    # 比 `time.sleep` 精确得多，而且对我们的使用案例来说是必要的、
    # 但会消耗 CPU 资源。
    # TODO(rcadene): 找到一种替代方法：从 python 11 开始，time.sleep 非常精确
    end_time = time.perf_counter() + seconds
    while time.perf_counter() < end_time:
        pass


def none_or_int(value):
    if value == "None":
        return None
    return int(value)

"""
    功能: 记录控制循环的计时信息
    输入:
        robot: 机器人实例
        dt_s: 循环时间
        episode_index: 可选片段索引
        frame_index: 可选帧索引
        fps: 目标帧率
    注意: 显示各组件(手臂、摄像头)的读取/写入延迟
"""
def log_control_info(robot, dt_s, episode_index=None, frame_index=None, fps=None):
    log_items = []
    if episode_index is not None:
        log_items += [f"ep:{episode_index}"]
    if frame_index is not None:
        log_items += [f"frame:{frame_index}"]

    def log_dt(shortname, dt_val_s):
        nonlocal log_items
        log_items += [f"{shortname}:{dt_val_s * 1000:5.2f} ({1/ dt_val_s:3.1f}hz)"]

    # 以毫秒为单位显示的总步进时间及其频率
    log_dt("dt", dt_s)

    for name in robot.leader_arms:
        key = f"read_leader_{name}_pos_dt_s"
        if key in robot.logs:
            log_dt("dtRlead", robot.logs[key])

    for name in robot.follower_arms:
        key = f"write_follower_{name}_goal_pos_dt_s"
        if key in robot.logs:
            log_dt("dtWfoll", robot.logs[key])

        key = f"read_follower_{name}_pos_dt_s"
        if key in robot.logs:
            log_dt("dtRfoll", robot.logs[key])

    for name in robot.cameras:
        key = f"read_camera_{name}_dt_s"
        if key in robot.logs:
            log_dt(f"dtR{name}", robot.logs[key])

    info_str = " ".join(log_items)
    if fps is not None:
        actual_fps = 1 / dt_s
        if actual_fps < fps - 1:
            info_str = colored(info_str, "yellow")
    logging.info(info_str)


@cache
def is_headless():
    """ 检测 python 是否在无监控器的情况下运行。 """
    try:
        import pynput  # noqa

        return False
    except Exception:
        print(
            "尝试导入 pynput 时出错。切换到无头模式。"
            "因此，不会显示摄像机的视频流， "
            "也无法使用键盘更改控制流。"
            "更多信息，请参阅下面的 traceback.\n"
        )
        traceback.print_exc()
        print()
        return True


########################################################################################
# 控制模式函数
########################################################################################

"""
    功能: 校准机器人
    输入: robot: 机器人实例
    注意: 会删除现有的校准文件并重新校准
"""
def calibrate(robot: Robot):
    if robot.calibration_path.exists():
        print(f"Removing '{robot.calibration_path}'")
        robot.calibration_path.unlink()

    if robot.is_connected:
        robot.disconnect()

    # 调用 `connect` 会自动运行校准
    # 当校准文件丢失时
    robot.connect()

"""
    功能: 远程操作机器人
    输入:
        robot: 机器人实例
        fps: 目标帧率(可选)
        teleop_time_s: 操作时间(可选)
"""
def teleoperate(robot: Robot, fps: int | None = None, teleop_time_s: float | None = None):
    # TODO(rcadene)： 添加记录日志的选项

    print("⏳ 等待10秒，请摆好主臂姿态...")
    time.sleep(10)
    # 检查是否连接过；没有就执行 robot.connect()
    if not robot.is_connected:
        robot.connect()

    start_teleop_t = time.perf_counter()
    while True:
        start_loop_t = time.perf_counter()
        robot.teleop_step()

        if fps is not None:
            dt_s = time.perf_counter() - start_loop_t
            busy_wait(1 / fps - dt_s)

        dt_s = time.perf_counter() - start_loop_t
        #log_control_info(robot, dt_s, fps=fps)

        if teleop_time_s is not None and time.perf_counter() - start_teleop_t > teleop_time_s:
            break


# 记录机器人数据
def record(
    robot: Robot, # 机器人实例
    policy: torch.nn.Module | None = None,
    hydra_cfg: DictConfig | None = None, # 配置对象
    fps: int | None = None, # 记录帧率
    root="data", # 数据存储根目录
    repo_id="lerobot/act", # 数据集ID，用于路径生成和huggingface上传。
    warmup_time_s=2, # 预热时间
    episode_time_s=10, # 每段记录时间
    reset_time_s=5, # 重置时间
    num_episodes=50, # 记录片段数
    video=True, # 是否记录视频
    run_compute_stats=True, # 是否计算统计信息
    push_to_hub=True, # 是否推送到Hugging Face Hub
    tags=None, # 数据集标签
    num_image_writers=8, # 图像写入线程数
    force_override=False, # 如果目录已存在，是否强制覆盖。
):
    # TODO(rcadene): 添加记录日志的选项
    # TODO(rcadene): 通过更高级函数的分解来清理该函数

    # 只有在采集数据（无策略）时，才添加等待时间
    if policy is None:
        print("⏳ 等待10秒，请摆好主臂姿态...")
        time.sleep(10)

    _, dataset_name = repo_id.split("/") # 将 lerobot/debug 拆成两个部分：用户/数据集名。
    # 如果名字是评估用 (eval_xxx)，却没有提供 policy，会报错。
    if dataset_name.startswith("eval_") and policy is None:
        raise ValueError(
            f"Your dataset name begins by 'eval_' ({dataset_name}) but no policy is provided ({policy})."
        )

    if not video:
        raise NotImplementedError()

    if not robot.is_connected:
        robot.connect()

    # ======= 建立数据集路径结构 ========
    # 如果路径已存在且用户允许覆盖，直接删掉重建。
    local_dir = Path(root) / repo_id
    if local_dir.exists() and force_override:
        shutil.rmtree(local_dir)

    # 分别创建存放 .pth episode 和 .mp4 视频的目录。
    episodes_dir = local_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    videos_dir = local_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    # 恢复数据记录的逻辑
    # 用于记录当前已采集到哪个 episode。
    rec_info_path = episodes_dir / "data_recording_info.json"
    # 继续上次的 episode 编号。
    if rec_info_path.exists() and policy is None:
        with open(rec_info_path) as f:
            rec_info = json.load(f)
        episode_index = rec_info["last_episode_index"] + 1
    else:
        episode_index = 0

    if is_headless():
        logging.info(
            "Headless environment detected. On-screen cameras display and keyboard inputs will not be available."
        )

    # 允许在录制剧集或重置环境时提前退出、
    # 点击右箭头键“->”。这可能需要 sudo 权限
    # 允许终端监控键盘事件。
    exit_early = False
    rerecord_episode = False
    stop_recording = False
    listener =None
    
    # 如果不是在无头环境中，只导入 pynput
    if not is_headless():
        from pynput import keyboard

        """
            监听方向键和 Esc：
                右键：提前终止当前 episode；
                左键：提前终止并重新采集该 episode；
                Esc：完全退出采集。
        """
        def on_press(key):
            nonlocal exit_early, rerecord_episode, stop_recording
            try:
                if key == keyboard.Key.right:
                    print("Right arrow key pressed. Exiting loop...")
                    exit_early = True
                elif key == keyboard.Key.left:
                    print("Left arrow key pressed. Exiting loop and rerecord the last episode...")
                    rerecord_episode = True
                    exit_early = True
                elif key == keyboard.Key.esc:
                    print("Escape key pressed. Stopping data recording...")
                    stop_recording = True
                    exit_early = True
            except Exception as e:
                print(f"Error handling key press: {e}")

        listener = keyboard.Listener(on_press=on_press)
        listener.start()

    # 加载策略 if any
    if policy is not None:
        # 检查设备是否可用
        device = get_safe_torch_device(hydra_cfg.device, log=True)

        policy.eval()
        policy.to(device)

        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        set_global_seed(hydra_cfg.seed)

        # 使用策略 fps 覆盖 fps
        fps = hydra_cfg.env.fps

    fps = fps if fps is not None else 30

    # ======== 预热阶段 =========
    # 在不记录数据的情况下执行几秒钟，为机器人设备提供连接时间。
    # 让机器人设备连接并开始同步。
    timestamp = 0
    start_warmup_t = time.perf_counter()
    is_warmup_print = False
    while timestamp < warmup_time_s:
        if not is_warmup_print:
            logging.info("Warming up (no data recording)")
            say("Warming up")
            is_warmup_print = True

        start_loop_t = time.perf_counter()

        # 遥操作或策略均可 warmup。
        if policy is None:
            # 遥操
            observation, action = robot.teleop_step(record_data=True)
        else:
            # policy 图像捕捉
            observation = robot.capture_observation()

        # if not is_headless():
        #     image_keys = [key for key in observation if "image" in key]
        #     for key in image_keys:
        #         print("cv2.imshow")
        #         cv2.imshow(key, cv2.cvtColor(observation[key].numpy(), cv2.COLOR_RGB2BGR))
        #     cv2.waitKey(1)

        # 保持等频率循环，防止过采样。
        dt_s = time.perf_counter() - start_loop_t
        busy_wait(1 / fps - dt_s)

        dt_s = time.perf_counter() - start_loop_t
        # TODO
        # log_control_info(robot, dt_s, fps=fps)

        timestamp = time.perf_counter() - start_warmup_t

    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! Start !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    # 使用线程保存图像，以达到高帧频（30 或更高）
    # 使用 `with`，以便在出现执行命令时顺利运行。
    # 只使用 4 个工作线程，以避免阻塞主线程。
    futures = []
    image_keys = []
    not_image_keys = []
    # ========= 多线程图像写入线程池初始化 ==========
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_image_writers) as executor:
        # 开始录制所有剧集
        print("episode_index:",episode_index)
        print("num_episodes:",num_episodes)

        while episode_index < num_episodes:
            logging.info(f"Recording episode {episode_index}")
            say(f"Recording episode {episode_index}")

            ep_dict = {}
            frame_index = 0
            timestamp = 0
            start_episode_t = time.perf_counter()
            while timestamp < episode_time_s:

                start_loop_t = time.perf_counter()

                if policy is None:
                    observation, action = robot.teleop_step(record_data=True)
                else:
                    observation = robot.capture_observation()

                # 图像键与非图像键分类
                image_keys = [key for key in observation if "image" in key]
                tactile_keys = [key for key in observation if "tactile" in key]
                not_image_keys = [key for key in observation if "image" not in key and "tactile" not in key]
                """
                    observation 是一个字典，例如：
                        {
                            'observation.images.right': Tensor[H, W, 3],
                            'observation.state': Tensor[9],
                            'observation.tactile.main.points': Tensor[120, 3],
                            'observation.tactile.main.force': Tensor[3],
                            ...
                        }
                    这些行将键分为：
                        图像键：如 'observation.images.right' - 保存为PNG/MP4
                        触觉键：如 'observation.tactile.main.points' - 保存为张量
                        非图像键：如 'observation.state' - 保存为张量
                """


                # 异步写入图像（节省主线程，避免 I/O 阻塞）
                # 写入路径为：videos_dir / f"{key}_episode_{episode_index:06d}" / f"{frame_index:06d}.png"
                for key in image_keys:
                    futures += [
                        executor.submit(
                            save_image, observation[key], key, frame_index, episode_index, videos_dir
                        )
                    ]

                # 实时可视化采集视频
                # if not is_headless():
                #     image_keys = [key for key in observation if "image" in key]
                #     for key in image_keys:
                #         cv2.imshow(key, cv2.cvtColor(observation[key].numpy(), cv2.COLOR_RGB2BGR))
                #     cv2.waitKey(1)

                # 缓存非图像观测数据（状态信息、传感器数据等）
                for key in not_image_keys:
                    if key not in ep_dict:
                        ep_dict[key] = []
                    ep_dict[key].append(observation[key])
                
                # 缓存触觉数据（作为张量保存）
                for key in tactile_keys:
                    if key not in ep_dict:
                        ep_dict[key] = []
                    ep_dict[key].append(observation[key])
                
                # ======= 策略控制（如果有 policy) ============
                """
                    1. 将图像输入转为 Float32/标准 PyTorch 格式
                    2. 送入 policy 模型中做 select_action()
                    3. 得到动作 → 发送给 robot 执行
                    4. 最终也把动作保存在 ep_dict["action"] 中（和状态类似）
                """
                if policy is not None:
                    with (
                        torch.inference_mode(),
                        torch.autocast(device_type=device.type)
                        if device.type == "cuda" and hydra_cfg.use_amp
                        else nullcontext(),
                    ):
                        # 转换为 pytorch 格式：通道在前，float32 在 [0,1] 中，分批维度
                        for name in observation:
                            if "image" in name:
                                observation[name] = observation[name].type(torch.float32) / 255
                                observation[name] = observation[name].permute(2, 0, 1).contiguous()
                            observation[name] = observation[name].unsqueeze(0)
                            observation[name] = observation[name].to(device)

                        # 确保所有非图像输入都是 float32
                        for name in observation:
                            if observation[name].dtype != torch.float32:
                                observation[name] = observation[name].type(torch.float32)


                        # 根据当前观测结果，计算下一步行动策略
                        # 根据当前观测结果
                        action = policy.select_action(observation)

                        # 移除批次尺寸
                        action = action.squeeze(0)

                        # 如果还没有，则移至 CPU
                        action = action.to("cpu")

                    print("action:", action)

                    # # changtiao_zhong
                    # actual_pose_deg = np.array([63.20, -98.81, 98.96, -91.21, -90.53, -15.19, 0])

                    # # changtiao_right
                    # actual_pose_deg = np.array([47.0, -87.92, 108.49, -111.74, -90.30, -26.86, 0])

                    # # Changtiao_60
                    # actual_pose_deg = np.array([92.68, -93.43, 107.05, -100.77, -90.95, 15.40, 0])

                    # Fangkuai_80
                    # actual_pose_deg = np.array([81.46, -86.57, 96.98, -100.33, -90.45, 3.55, 0])

                    # mutil_Fangkuai
                    # actual_pose_deg = np.array([69.37, -90.37, 88.76, -88.36, -90.46, -4.29, 0])
                    
                    # Fenmo
                    actual_pose_deg = np.array([63.20, -98.82, 98.96, -91.21, -90.53, -8.85, 0])

                    # 转为弧度
                    leader_pos_rad = np.deg2rad(action)
                    actual_pose_rad = np.deg2rad(actual_pose_deg)

                    # 弧度相加
                    new_pose_rad = leader_pos_rad + actual_pose_rad

                    # 转回度数
                    finally_pose_deg = np.rad2deg(new_pose_rad)

                    # 命令机器人移动 TODO
                    robot.send_action(finally_pose_deg)
                    print("Action from policy:", finally_pose_deg)
                    action = {"action": action}

                for key in action:
                    if key not in ep_dict:
                        ep_dict[key] = []
                    ep_dict[key].append(action[key])

                frame_index += 1

                dt_s = time.perf_counter() - start_loop_t
                # TODO
                busy_wait(1 / fps - dt_s)

                dt_s = time.perf_counter() - start_loop_t
                # TODO
                # log_control_info(robot, dt_s, fps=fps)

                timestamp = time.perf_counter() - start_episode_t
                if exit_early:
                    exit_early = False
                    break

            if not stop_recording:
                # 在执行器完成时开始重置环境
                logging.info("Reset the environment")
                say("Reset the environment")

            timestamp = 0
            start_vencod_t = time.perf_counter()

            # 在环境重置期间，我们保存数据并对视频进行编码
            num_frames = frame_index

            # 给图像键写入引用信息（不是实际图像，而是路径+时间戳）
            """
                小处理 ！！
                    这一段把图像相关的键（如 camera0_image)在 episode 中写成列表：
                        ep_dict["camera0_image"] = [
                            {"path": "videos/camera0_image_episode_000001.mp4", "timestamp": 0.0},
                            {"path": "videos/camera0_image_episode_000001.mp4", "timestamp": 0.033},
                            ...
                        ]
                    图像不存为 Tensor,而是视频路径+时间戳 → 节省空间，推理时统一读取视频帧
            """
            for key in image_keys:
                tmp_imgs_dir = videos_dir / f"{key}_episode_{episode_index:06d}"
                fname = f"{key}_episode_{episode_index:06d}.mp4"
                video_path = local_dir / "videos" / fname
                if video_path.exists():
                    video_path.unlink()
                # 存储视频帧的引用，尽管视频尚未编码
                ep_dict[key] = []
                for i in range(num_frames):
                    ep_dict[key].append({"path": f"videos/{fname}", "timestamp": i / fps})

            # 堆叠所有非图像张量（状态 + 动作）
            for key in not_image_keys:
                ep_dict[key] = torch.stack(ep_dict[key])
            
            # 堆叠触觉数据张量
            for key in tactile_keys:
                ep_dict[key] = torch.stack(ep_dict[key])

            for key in action:
                ep_dict[key] = torch.stack(ep_dict[key])

            # 添加 frame_index / timestamp / done 标志
            ep_dict["episode_index"] = torch.tensor([episode_index] * num_frames)
            ep_dict["frame_index"] = torch.arange(0, num_frames, 1)
            ep_dict["timestamp"] = torch.arange(0, num_frames, 1) / fps

            done = torch.zeros(num_frames, dtype=torch.bool)
            done[-1] = True
            ep_dict["next.done"] = done

            # 保存当前 episode 到本地 .pth
            # .pth 文件仅保存 非图像数据，图像保存为 .png → 后续编码为 .mp4
            ep_path = episodes_dir / f"episode_{episode_index}.pth"

            torch.save(ep_dict, ep_path)
 
            # 写入采集进度 JSON， 保证程序中断/中途继续采集时，可以接着录 TODO 测试一下用处
            rec_info = {
                "last_episode_index": episode_index,
            }
            with open(rec_info_path, "w") as f:
                json.dump(rec_info, f)

            # 如果按下 ESC（即 stop_recording=True），或者达到了最大 episode 数量 num_episodes，就认为采集结束了。
            is_last_episode = stop_recording or (episode_index == (num_episodes - 1))
            # 如果是遥操作（无 policy），提示人工回车开始新轮
            if policy is None:
                print(f"保存第{episode_index}帧数据完成。一轮采集数据结束，暂停恢复环境，leader机械臂返回原点。")

                # ❌ 该逻辑当前未启用（没有监听空格的 listener），无法正常工作。
                # ✅ 建议删去，因为 input("按回车") 是更直观且可控的方式。

                # print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                # print("!!!!!!!!!!!!!!!!!!!!!!!    按空格，开始新一轮恢复采集   !!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                # while  wait_to_start is False:
                #     time.sleep(1)
                #     if wait_to_start:
                #         wait_to_start = False
                #         break
                input("按回车，开始新一轮恢复采集")
                 
            # # ✅ 若你完全手动控制采集节奏（靠 input("按回车")），这段可删。
            # # ✅ 若改为自动采集或策略驱动，可以恢复这段自动 reset。
            # with tqdm.tqdm(total=reset_time_s, desc="Waiting") as pbar:
            #     while timestamp < reset_time_s and not is_last_episode:
            #         time.sleep(1)
            #         timestamp = time.perf_counter() - start_vencod_t
            #         pbar.update(1)
            #         if exit_early:
            #             exit_early = False
            #             break

            # 跳过更新剧集索引，因为这将迫使重新录制剧集
            # 若按了左键（←），重新录当前轮（不加 index）
            if rerecord_episode:
                rerecord_episode = False
                continue

            # ============ 保存评估可视化图像 ============
            if policy is not None and hasattr(policy.diffusion.rgb_encoder, "eval_vis_acc"):
                print(f"[DEBUG] 强制保存评估图像")
                policy.diffusion.rgb_encoder.eval_vis_acc.save_episode_summary()

            episode_index += 1

            # 如果最后一轮采集完成，等待所有图像保存线程完成
            if is_last_episode:
                logging.info("Done recording")
                say("Done recording", blocking=True)
                # if not is_headless():
                #     listener.stop()

                logging.info("Waiting for threads writing the images on disk to terminate...")
                for _ in tqdm.tqdm(
                    concurrent.futures.as_completed(futures), total=len(futures), desc="Writting images"
                ):
                    pass
                break

    robot.disconnect()
    # if not is_headless():
    #     cv2.destroyAllWindows()

    num_episodes = episode_index

    # 编码所有视频
    logging.info("Encoding videos")
    say("Encoding videos")
    # 使用 ffmpeg 将以 png 格式存储的帧转换为 mp4 视频
    for episode_index in tqdm.tqdm(range(num_episodes)):
        for key in image_keys:
            tmp_imgs_dir = videos_dir / f"{key}_episode_{episode_index:06d}"
            fname = f"{key}_episode_{episode_index:06d}.mp4"
            video_path = local_dir / "videos" / fname
            if video_path.exists():
                # 如果视频已编码，则跳过。恢复数据记录时可能会出现这种情况。
                continue
            # note: `encode_video_frames` 是一个阻塞调用。使其异步不会加快编码速度、
            # 因为使用 ffmpeg 进行视频编码时已经使用了多线程。
            encode_video_frames(tmp_imgs_dir, video_path, fps, overwrite=True)
            shutil.rmtree(tmp_imgs_dir)

    # 合并所有 episode 成为单一训练数据集
    logging.info("Concatenating episodes")
    ep_dicts = []
    for episode_index in tqdm.tqdm(range(num_episodes)):
        ep_path = episodes_dir / f"episode_{episode_index}.pth"
        ep_dict = torch.load(ep_path)
        ep_dicts.append(ep_dict)
    data_dict = concatenate_episodes(ep_dicts)

    # 添加全局帧编号， 添加唯一的帧编号（全局 index）。之后可用于 HuggingFace 的统一索引
    total_frames = data_dict["frame_index"].shape[0]
    data_dict["index"] = torch.arange(0, total_frames, 1)

    # 转换为 HF Dataset + 统计指标（可选）
    hf_dataset = to_hf_dataset(data_dict, video)
    episode_data_index = calculate_episode_data_index(hf_dataset)
    info = {
        "codebase_version": CODEBASE_VERSION,
        "fps": fps,
        "video": video,
    }
    if video:
        info["encoding"] = get_default_encoding()

    # 构造 LeRobotDataset 对象，并保存统计指标（可选），若启用，计算数据的统计量（如位置均值、动作方差等）。这些在模型训练时用于归一化（normalization）。
    lerobot_dataset = LeRobotDataset.from_preloaded(
        repo_id=repo_id,
        hf_dataset=hf_dataset,
        episode_data_index=episode_data_index,
        info=info,
        videos_dir=videos_dir,
    )
    if run_compute_stats:
        logging.info("Computing dataset statistics")
        say("Computing dataset statistics")
        stats = compute_stats(lerobot_dataset)
        lerobot_dataset.stats = stats
    else:
        stats = {}
        logging.info("Skipping computation of the dataset statistics")    # if not is_headless():
    #     cv2.destroyAllWindows()
    # 保存数据集到本地磁盘（支持 resume）
    hf_dataset = hf_dataset.with_format(None)  # 删除无法保存的变换
    hf_dataset.save_to_disk(str(local_dir / "train"))

    # 保存元数据（如 stats、index）到 meta_data/，这些在未来模型加载时用来恢复归一化标准、统计特性、Hugging Face 上传状态等。
    meta_data_dir = local_dir / "meta_data"
    save_meta_data(info, stats, episode_data_index, meta_data_dir)

    # ✅ Hugging Face 上传部分（推送数据集）

    # if push_to_hub:
    #     hf_dataset.push_to_hub(repo_id, revision="main")
    #     push_meta_data_to_hub(repo_id, meta_data_dir, revision="main")
    #     push_dataset_card_to_hub(repo_id, revision="main", tags=tags)
    #     if video:
    #         push_videos_to_hub(repo_id, videos_dir, revision="main")
    #     create_branch(repo_id, repo_type="dataset", branch=CODEBASE_VERSION)

    # 最终提示 + 语音播报#
    logging.info("Exiting")
    say("Exiting")
    return lerobot_dataset

"""
    功能: 回放记录的数据
    输入:
        robot: 机器人实例
        episode: 要回放的片段索引
        fps: 回放帧率
        root: 数据存储根目录
        repo_id: 数据集ID
    注意: 从指定数据集加载动作并回放
"""
def replay(robot: Robot, episode: int, fps: int | None = None, root="data", repo_id="lerobot/debug"):
    # TODO(rcadene): Add option to record logs
    local_dir = Path(root) / repo_id
    if not local_dir.exists():
        raise ValueError(local_dir)

    dataset = LeRobotDataset(repo_id, root=root)
    items = dataset.hf_dataset.select_columns("action")
    from_idx = dataset.episode_data_index["from"][episode].item()
    to_idx = dataset.episode_data_index["to"][episode].item()

    if not robot.is_connected:
        robot.connect()

    logging.info("Replaying episode")
    say("Replaying episode", blocking=True)
    for idx in range(from_idx, to_idx):
        start_episode_t = time.perf_counter()

        action = items[idx]["action"]
        robot.send_action(action)

        dt_s = time.perf_counter() - start_episode_t
        busy_wait(1 / fps - dt_s)

        dt_s = time.perf_counter() - start_episode_t
        log_control_info(robot, dt_s, fps=fps)

"""
    功能: 评估策略模型
    输入:
        robot: 机器人实例
        policy: 策略模型
        hydra_cfg: 配置对象
    注意: 使用策略模型控制机器人
"""
def eval(robot: Robot, 
    policy: torch.nn.Module | None = None,
    hydra_cfg: DictConfig | None = None,):
    from lerobot.common.policies.act.modeling_act import ACTPolicy

    if not robot.is_connected:
        robot.connect()

    inference_time_s = 60
    fps = 30

    # policy = ACTPolicy.from_pretrained("outputs/train/act_koch_test/checkpoints/last/pretrained_model")
    # policy.to(device)

    device = get_safe_torch_device(hydra_cfg.device, log=True)

    policy.eval()
    policy.to(device)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    set_global_seed(hydra_cfg.seed)

    # override fps using policy fps
    fps = hydra_cfg.env.fps



    for _ in range(inference_time_s * fps):
        start_time = time.perf_counter()
        torch.inference_mode(),
        torch.autocast(device_type=device.type)

        # 从摄像机读取跟随者状态并访问帧数 
        observation = robot.capture_observation()

        # 转换为 pytorch 格式：通道在前，float32 在 [0,1] 中
        # 批量维度
        for name in observation:
            if "image" in name:
                observation[name] = observation[name].type(torch.float32) / 255
                observation[name] = observation[name].permute(2, 0, 1).contiguous()
            observation[name] = observation[name].unsqueeze(0)
            observation[name] = observation[name].to(device)

        # 根据当前观测结果，计算下一步行动策略
        # 根据当前观测结果
        action = policy.select_action(observation)
        # 删除批次维度
        action = action.squeeze(0)
        # 如果还没有，则移至 CPU
        action = action.to("cpu")
        # 命令机器人移动
        actual_pose_deg = np.array([92.60, -87.98, 88.32, -89.78, -90.48, 14.23, 0])

        # 转为弧度
        leader_pos_rad = np.deg2rad(action)
        actual_pose_rad = np.deg2rad(actual_pose_deg)

        # 弧度相加
        new_pose_rad = leader_pos_rad + actual_pose_rad

        # 转回度数
        finally_pose_deg = np.rad2deg(new_pose_rad)

        # 命令机器人移动 TODO
        # robot.send_action(action)
        robot.send_action(finally_pose_deg)
        print("Action from policy:", finally_pose_deg)
        print("action:",action )
        # robot.send_action(action)

        dt_s = time.perf_counter() - start_time
        busy_wait(1 / fps - dt_s)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # 为所有子解析器设置通用选项
    base_parser = argparse.ArgumentParser(add_help=False)
    base_parser.add_argument(
        "--robot-path",
        type=str,
        default="lerobot/configs/robot/gello_ur5.yaml",
        help="机器人 yaml 文件的路径，用于使用 `make_robot` 工厂函数实例化机器人。",
    )
    base_parser.add_argument(
        "--robot-overrides",
        type=str,
        nargs="*",
        help="任何 key=value 参数都可覆盖配置值（使用点来表示嵌套覆盖）。",
    )

    parser_calib = subparsers.add_parser("calibrate", parents=[base_parser])

    parser_teleop = subparsers.add_parser("teleoperate", parents=[base_parser])
    parser_teleop.add_argument(
        "--fps", type=none_or_int, default=None, help="每秒帧数（设为无则禁用）"
    )

    parser_record = subparsers.add_parser("record", parents=[base_parser])
    parser_record.add_argument(
        "--fps", type=none_or_int, default=None, help="每秒帧数（设为无则禁用）"
    )
    parser_record.add_argument(
        "--root",
        type=Path,
        default="data",
        help="数据集本地存储在“{root}/{repo_id}”的根目录（例如 “data/hf_username/dataset_name”）。",
    )
    parser_record.add_argument(
        "--repo-id",
        type=str,
        default="lerobot/test",
        help="数据集标识符。按照惯例，它应与“{hf_username}/{dataset_name}”匹配（例如，“lerobot/test”）。",
    )
    parser_record.add_argument(
        "--warmup-time-s",
        type=int,
        default=10,
        help="开始数据采集前的秒数。它允许机器人设备进行预热和同步。",
    )
    parser_record.add_argument(
        "--episode-time-s",
        type=int,
        default=60,
        help="每集数据记录的秒数。",
    )
    parser_record.add_argument(
        "--reset-time-s",
        type=int,
        default=60,
        help="每次播放后重置环境的秒数。",
    )
    parser_record.add_argument("--num-episodes", type=int, default=50, help="Number of episodes to record.")
    parser_record.add_argument(
        "--run-compute-stats",
        type=int,
        default=1,
        help="默认情况下，在数据收集结束时运行数据统计计算。计算密集，不需要只重放一集。",
    )
    parser_record.add_argument(
        "--push-to-hub",
        type=int,
        default=1,
        help="Upload dataset to Hugging Face hub.",
    )
    parser_record.add_argument(
        "--tags",
        type=str,
        nargs="*",
        help="Add tags to your dataset on the hub.",
    )
    parser_record.add_argument(
        "--num-image-writers",
        type=int,
        default=8,
        help="将帧作为 png 图像写入磁盘的线程数。不要设置太多，否则可能会因主线程被阻塞而导致帧数不稳定。",
    )
    parser_record.add_argument(
        "--force-override",
        type=int,
        default=0,
        help="默认情况下，恢复数据记录。当设置为 1 时，将删除本地目录并从头开始数据记录。",
    )
    parser_record.add_argument(
        "-p",
        "--pretrained-policy-name-or-path",
        type=str,
        help=(
            "要么是托管在 Hub 上的模型的 repo ID，要么是包含权重的目录路径 "
            "使用`Policy.save_pretrained`保存的权重"
        ),
    )
    parser_record.add_argument(
        "--policy-overrides",
        type=str,
        nargs="*",
        help="任何 key=value 参数都可覆盖配置值（使用点来表示嵌套覆盖）。",
    )

    parser_replay = subparsers.add_parser("replay", parents=[base_parser])
    parser_replay.add_argument(
        "--fps", type=none_or_int, default=None, help="每秒帧数（设为无则禁用）"
    )
    parser_replay.add_argument(
        "--root",
        type=Path,
        default="data",
        help="数据集本地存储在“{root}/{repo_id}”的根目录（例如 “data/hf_username/dataset_name”）。",
    )
    parser_replay.add_argument(
        "--repo-id",
        type=str,
        default="lerobot/test",
        help="数据集标识符。按照惯例，它应与“{hf_username}/{dataset_name}”匹配（例如，“lerobot/test”）。",
    )
    parser_replay.add_argument("--episode", type=int, default=0, help="要重播的剧集索引。")

    parser_eval = subparsers.add_parser("eval", parents=[base_parser])
    parser_eval.add_argument(
        "-p",
        "--pretrained-policy-name-or-path",
        type=str,
        help=(
            "default=outputs/train/act_ur5_test/checkpoints/last/pretrained_model"
        ),
    )
    parser_eval.add_argument(
        "--policy-overrides",
        type=str,
        nargs="*",
        help="任何 key=value 参数都可覆盖配置值（使用点来表示嵌套覆盖）。",
    )

    args = parser.parse_args()

    init_logging()

    control_mode = args.mode
    robot_path = args.robot_path
    robot_overrides = args.robot_overrides
    kwargs = vars(args)
    del kwargs["mode"]
    del kwargs["robot_path"]
    del kwargs["robot_overrides"]

    # 初始化机器人配置
    robot_cfg = init_hydra_config(robot_path, robot_overrides)
    robot = make_robot(robot_cfg) #  实例化  _target_: lerobot.common.robot_devices.robots.gello_ur5.gello_ur5Robot
 
    # 根据模式调用相应函数
    if control_mode == "calibrate":
        calibrate(robot, **kwargs)

    elif control_mode == "teleoperate":
        teleoperate(robot, **kwargs)

    elif control_mode == "record":
        pretrained_policy_name_or_path = args.pretrained_policy_name_or_path
        policy_overrides = args.policy_overrides
        del kwargs["pretrained_policy_name_or_path"]
        del kwargs["policy_overrides"]

        policy_cfg = None
        # 处理策略相关参数
        if pretrained_policy_name_or_path is not None:
            pretrained_policy_path = get_pretrained_policy_path(pretrained_policy_name_or_path)
            policy_cfg = init_hydra_config(pretrained_policy_path / "config.yaml", policy_overrides)
            policy = make_policy(hydra_cfg=policy_cfg, pretrained_policy_name_or_path=pretrained_policy_path)
            record(robot, policy, policy_cfg, **kwargs)
        else:
            record(robot, **kwargs)

    elif control_mode == "replay":
        replay(robot, **kwargs)

    elif control_mode == "eval":
        # 类似record模式的处理
        pretrained_policy_name_or_path = args.pretrained_policy_name_or_path
        policy_overrides = args.policy_overrides
        del kwargs["pretrained_policy_name_or_path"]
        del kwargs["policy_overrides"]

        policy_cfg = None
        if pretrained_policy_name_or_path is not None:
            pretrained_policy_path = get_pretrained_policy_path(pretrained_policy_name_or_path)
            policy_cfg = init_hydra_config(pretrained_policy_path / "config.yaml", policy_overrides)
            policy = make_policy(hydra_cfg=policy_cfg, pretrained_policy_name_or_path=pretrained_policy_path)
            eval(robot, policy, policy_cfg, **kwargs)
        else:
            eval(robot, **kwargs)

    if robot.is_connected:
        # 手动断开连接，以避免在进程中出现 "核心转储
        # 因摄像机线程未正确退出而终止。
        robot.disconnect()
