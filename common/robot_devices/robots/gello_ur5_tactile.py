import pickle
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from lerobot.common.robot_devices.cameras.utils import Camera
from lerobot.common.robot_devices.motors.dynamixel import (
    OperatingMode,
    TorqueMode,
    convert_degrees_to_steps,
)
from lerobot.common.robot_devices.motors.utils import MotorsBus
from lerobot.common.robot_devices.tactile.paxini import PaxiniTactile
from lerobot.common.robot_devices.utils import RobotDeviceAlreadyConnectedError, RobotDeviceNotConnectedError



########################################################################
# Calibration logic
########################################################################

URL_TEMPLATE = (
    "https://raw.githubusercontent.com/huggingface/lerobot/main/media/{robot}/{arm}_{position}.webp"
)

# In nominal degree range ]-180, +180[

# 零位置度
ZERO_POSITION_DEGREE = 0
# 转位置度数
ROTATED_POSITION_DEGREE = 90

GRIPPER_Start = 66 # 因为夹爪电机没有参与校准，所以在这里处理一个初始量
GRIPPER_OPEN_DEGREE = 54.58008 # 表示夹爪最大张开角度     测量方法：将其设置为零，在夹爪全开的状态下，读取 leader_pos[-1]（或者在归一化之前提取）


def assert_drive_mode(drive_mode):
    # `drive_mode` is in [0,1] with 0 means original rotation direction for the motor, and 1 means inverted.
    if not np.all(np.isin(drive_mode, [0, 1])):
        raise ValueError(f"`drive_mode` contains values other than 0 or 1: ({drive_mode})")


def apply_drive_mode(position, drive_mode):
    assert_drive_mode(drive_mode)
    # Convert `drive_mode` from [0, 1] with 0 indicates original rotation direction and 1 inverted,
    # to [-1, 1] with 1 indicates original rotation direction and -1 inverted.
    signed_drive_mode = -(drive_mode * 2 - 1)
    position *= signed_drive_mode
    return position


def reset_torque_mode(arm: MotorsBus):
    # To be configured, all servos must be in "torque disable" mode
    arm.write("Torque_Enable", TorqueMode.DISABLED.value)

    # Use 'extended position mode' for all motors except gripper, because in joint mode the servos can't
    # rotate more than 360 degrees (from 0 to 4095) And some mistake can happen while assembling the arm,
    # you could end up with a servo with a position 0 or 4095 at a crucial point See [
    # https://emanual.robotis.com/docs/en/dxl/x/x_series/#operating-mode11]
    all_motors_except_gripper = [name for name in arm.motor_names if name != "gripper"]
    if len(all_motors_except_gripper) > 0:
        arm.write("Operating_Mode", OperatingMode.EXTENDED_POSITION.value, all_motors_except_gripper)

    # Use 'position control current based' for gripper to be limited by the limit of the current.
    # For the follower gripper, it means it can grasp an object without forcing too much even tho,
    # it's goal position is a complete grasp (both gripper fingers are ordered to join and reach a touch).
    # For the leader gripper, it means we can use it as a physical trigger, since we can force with our finger
    # to make it move, and it will move back to its original target position when we release the force.
    arm.write("Operating_Mode", OperatingMode.CURRENT_CONTROLLED_POSITION.value, "gripper")


def run_arm_calibration(arm: MotorsBus, name: str, arm_type: str):
    """"
        ur5 -1 从上往下
            1 逆时针
            2 顺时针
            3 顺时针
            4 顺时针
            5 顺时针
            6 顺时针
            7 顺时针
            夹爪 关闭
    
    该功能可确保在特定机器人上收集的数据所训练的神经网络能够在另一个机器人上运行。
        例如，在校准之前，为两个不同机器人的每个电机设置相同的目标位置，会得到两个截然不同的位置。但在校准后，两个机器人将移动到相同的位置。为此，该函数将为给定机器人的每个电机计算归位偏移和驱动模式。

        归位偏移用于将电机位置移动到[-2048, +2048]的标称范围内（当电机使用 2048 步完成半圈时）。该范围围绕任意 "零位 "设置，对应于所有电机位置为 0。在校准过程中，需要手动将机器人移动到该 "零位"。

        驱动模式用于反转电机的旋转方向。这在某些机器人的电机装配方向相反时非常有用。在校准过程中，您需要手动将机器人移动到 “旋转位置”。
            校准后，归位偏置和驱动模式将存储在缓存中。
            使用示例
            ```python
                run_arm_calibration(arm, "left", "follower")
    ```
    """

    """
        切换所有电机到可配置的工作模式
            禁用所有电机扭矩，使其“自由移动”
            将主电机切换为 EXTENDED_POSITION 模式（无限位控制）
            将 gripper 电机切换为 CURRENT_CONTROLLED_POSITION 模式（可软抓取）
    """
    reset_torque_mode(arm) 

    # 引导用户将臂移动到标准零姿态
    # 展示参考图（URL）供视觉对照
    # 等用户按下 Enter 再继
    print(f"\nRunning calibration of {name} {arm_type}...")

    print("\nMove arm to zero position")
    print("See: " + URL_TEMPLATE.format(robot="gello_ur5", arm=arm_type, position="zero"))
    input("Press Enter to continue...")

    # 我们任意选择的零目标位置是一个笔直的水平位置，抓手向上并闭合。
    # 这很容易识别，而且所有电机都处于 “转四分之一圈 ”的位置。校准完成后，该位置将对应于每个电机角度为 0 的位置。如果将所有 0 设置为目标位置，机械臂将在该位置移动。
    
    # ZERO_POSITION_DEGREE = 0，将角度 0° 转换为对应的 Dynamixel 编码值（按型号映射） ！！！这就是“理想零位”的目标编码值
    zero_position = convert_degrees_to_steps(ZERO_POSITION_DEGREE, arm.motor_models)


    def _compute_nearest_rounded_position(position, models):
        # TODO(rcadene)： 重写此函数，因为有些电机无法旋转四分之一圈
        # 例如 Aloha 机械臂的抓手只能旋转 ~50 度）。
        quarter_turn_degree = 90
        quarter_turn = convert_degrees_to_steps(quarter_turn_degree, models)
        nearest_pos = np.round(position.astype(float) / quarter_turn) * quarter_turn
        return nearest_pos.astype(position.dtype)

    # 计算归位偏移，使 `present_position + homing_offset ~= target_position`。
    position = arm.read("Present_Position") # 读取当前所有 motor 的编码值
    position = _compute_nearest_rounded_position(position, arm.motor_models) # 将当前值“吸附”到最近的 90° 对齐点
    homing_offset = zero_position - position # 理想零位（编码值）减去当前吸附值，得到偏移量


    # 引导用户手动把臂按顺时针转动一个四分之一圈（90°），这是为了让系统判断当前电机是否“正向”运动
    print("\nMove arm to rotated target position")
    print("See: " + URL_TEMPLATE.format(robot="gello_ur5", arm=arm_type, position="rotated"))
    input("Press Enter to continue...")

    # 旋转目标位置相当于从零位旋转四分之一圈。
    # 这样就能确定每个电机的旋转方向。
    # 例如，如果电机旋转 90 度，在应用归位偏移后其值为-90，那么我们就知道其旋转方向是反向的。
    # 不过，为了校准成功，我们需要每个电机都遵循相同的目标位置。
    # 有时，只有一种可能的旋转方向。例如，如果抓手处于关闭状态，那么只有一个方向与打开抓手相对应。在旋转方向不明确的情况下，我们只能从动能链中前一个电机的角度出发顺时针旋转。
    rotated_position = convert_degrees_to_steps(ROTATED_POSITION_DEGREE, arm.motor_models) # ROTATED_POSITION_DEGREE = 90，把 90° 转换为 Dynamixel 编码值（按电机型号映射）

    # 通过将每个电机旋转四分之一圈来找到驱动模式。
    # 驱动模式指示电机旋转方向是否应反转（=1）或不应反转（=0）。

    # 再次读取电机值并吸附、对比方向
    position = arm.read("Present_Position")
    position += homing_offset   # 其实这里就是类似于0度和90度位置的对比来看出方向
    position = _compute_nearest_rounded_position(position, arm.motor_models)
    drive_mode = (position != rotated_position).astype(np.int32)

    # 重新计算归位偏移，将驱动模式考虑在内
    position = arm.read("Present_Position")
    position = apply_drive_mode(position, drive_mode)
    position = _compute_nearest_rounded_position(position, arm.motor_models)
    homing_offset = rotated_position - position

    print("\nMove arm to rest position")
    print("See: " + URL_TEMPLATE.format(robot="gello_ur5", arm=arm_type, position="rest"))
    input("Press Enter to continue...")
    print()

    return homing_offset, drive_mode


########################################################################
# Alexander gello_ur5 robot arm
########################################################################


@dataclass
class gello_ur5TactileRobotConfig:
    """
    Example of usage:
    ```python
    gello_ur5TactileRobotConfig()
    ```
    """

    # Define all components of the robot
    leader_arms: dict[str, MotorsBus] = field(default_factory=lambda: {})
    follower_arms: dict[str, MotorsBus] = field(default_factory=lambda: {})
    cameras: dict[str, Camera] = field(default_factory=lambda: {})
    tactiles: dict[str, PaxiniTactile] = field(default_factory=lambda: {})


class gello_ur5TactileRobot:
    def __init__(
        self,
        config: gello_ur5TactileRobotConfig | None = None,
        calibration_path: Path = ".cache/calibration/gello_ur5.pkl",
        **kwargs,
    ):
        if config is None:
            config = gello_ur5TactileRobotConfig()
        # Overwrite config arguments using kwargs
        self.config = replace(config, **kwargs)
        self.calibration_path = Path(calibration_path)

        self.leader_arms = self.config.leader_arms
        print("leader_arms:", self.leader_arms)
        self.follower_arms = self.config.follower_arms #  实例化从臂调用URRobot
        print("follower_arms:", self.follower_arms)
        self.cameras = self.config.cameras
        print("cameras:", self.cameras)
        self.tactiles = self.config.tactiles
        print("tactiles:", self.tactiles)
        self.is_connected = False
        self.logs = {}

    def connect(self):
        # 进行重复连接检查。
        if self.is_connected:
            raise RobotDeviceAlreadyConnectedError(
                "gello_ur5TactileRobot is already connected. Do not run `robot.connect()` twice."
            )

        if not self.leader_arms and not self.follower_arms and not self.cameras and not self.tactiles:
            raise ValueError(
                "gello_ur5TactileRobot doesn't have any device to connect. See example of usage in docstring of the class."
            )
        print("1")
        """
            连接机械臂

            self.follower_arms["main"] 是 URRobot 实例
            self.leader_arms["main"] 是 DynamixelMotorsBus 实例
        """
        for name in self.follower_arms:
            print(f"Connecting {name} follower arm.")
            self.follower_arms[name].connect()
            print(f"Connecting {name} leader arm.")
            self.leader_arms[name].connect()

        # 接下来执行的是机械臂标定逻辑(判断是否有校准文件)
        if self.calibration_path.exists():

            with open(self.calibration_path, "rb") as f:
                calibration = pickle.load(f)
        else:
            print(f"Missing calibration file '{self.calibration_path}'. Starting calibration precedure.")
            # Gello 主动臂零位、方向校准
            # 给每个 motor 写入 homing_offset 与 drive_mode
            # 然后保存 .pkl 文件到 .cache/calibration/gello_ur5.pkl
            calibration = self.run_calibration()

            print(f"Calibration is done! Saving calibration file '{self.calibration_path}'")
            self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.calibration_path, "wb") as f:
                pickle.dump(calibration, f)

        print("run_calibration :",calibration)

        # 设置电机的零点偏移
        for name in self.leader_arms:
            self.leader_arms[name].set_calibration(calibration[f"leader_{name}"])

        # 连接摄像头
        for name in self.cameras:
            self.cameras[name].connect()

        # 连接触觉传感器
        for name in self.tactiles:
            print(f"Connecting {name} tactile sensor.")
            self.tactiles[name].connect()

        # 将 self.is_connected = True
        self.is_connected = True
        print("1")

    def run_calibration(self):
        calibration = {}

        for name in self.leader_arms:
            homing_offset, drive_mode = run_arm_calibration(self.leader_arms[name], name, "follower") # 交互式手动标定流程

            # 创建以 "leader_main" 为 key 的子字典，用于存储每个 motor 的校准信息
            calibration[f"leader_{name}"] = {}
            # 遍历当前 leader 上的所有 motor 名
            for idx, motor_name in enumerate(self.leader_arms[name].motor_names):
                calibration[f"leader_{name}"][motor_name] = (homing_offset[idx], drive_mode[idx])
                # 将每个电机的校准值（offset + 方向）保存为一个二元组
                """
                结构示例：
                    calibration = {
                        'leader_main': {
                            'shoulder_pan': (offset1, direction1),
                            'shoulder_lift': (offset2, direction2),
                            ...
                        },
                        'follower_main': {
                            'shoulder_pan': (0, 0),
                            'shoulder_lift': (0, 0),
                            ...
                        }
                    }
                """

        # 标定 Follower（UR 机械臂）
        for name in self.follower_arms:
            homing_offset = np.array([0, 0, 0, 0, 0, 0, 0, 0]) # 给 follower 臂写死了全 0 的标定数据
            drive_mode = np.array([ 0, 0, 0, 0, 0, 0, 0]) # 说明目前 UR 不使用额外偏移或方向反转 ，因为 UR5 的控制是通过浮点角度（unit: rad 或 deg），不像 Dynamixel 用编码器步数
            calibration[f"follower_{name}"] = {}
            for idx, motor_name in enumerate(self.leader_arms[name].motor_names):
                calibration[f"follower_{name}"][motor_name] = (homing_offset[idx], drive_mode[idx])

        return calibration

    def teleop_step(
        self, record_data=False
    ) -> None | tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                "gello_ur5TactileRobot is not connected. You need to run `robot.connect()`."
            )

        # 准备将领导者的位置分配给追随者
        leader_pos = {}
        for name in self.leader_arms:
            before_lread_t = time.perf_counter()
            leader_pos = self.leader_arms[name].read("Present_Position") # leader_pos 是一个 7 维数组，对应 6 关节 + gripper （现在是角度）
            self.logs[f"read_leader_{name}_pos_dt_s"] = time.perf_counter() - before_lread_t

        # 映射处理（包括夹爪归一化）
        last_dim_value = leader_pos[-1]
        last_dim_value -= GRIPPER_Start
        # print("last_dim_value",last_dim_value)
        mapped_value = last_dim_value / GRIPPER_OPEN_DEGREE
        mapped_value = min(max(0, mapped_value), 1)

        leader_pos[-1] = mapped_value

        # ===== task初始位姿修改处 ========
        # 放框任务
        # actual_pose_deg = np.array([92.60, -87.98, 88.32, -89.78, -90.48, 14.23, 0])
        
        # Fangkuai_80
        # actual_pose_deg = np.array([81.46, -86.57, 96.98, -100.33, -90.45, 3.55, 0])

        # mutil_Fangkuai
        # actual_pose_deg = np.array([69.37, -90.37, 88.76, -88.36, -90.46, -4.29, 0])

        # Fenmo
        actual_pose_deg = np.array([63.20, -98.82, 98.96, -91.21, -90.53, -8.85, 0])

        # print("leader_pos",leader_pos)

        # 转为弧度
        leader_pos_rad = np.deg2rad(leader_pos)
        actual_pose_rad = np.deg2rad(actual_pose_deg)

        # 弧度相加
        new_pose_rad = leader_pos_rad + actual_pose_rad

        # 转回度数
        finally_pose_deg = np.rad2deg(new_pose_rad)
        print("finally_pose_deg",finally_pose_deg)

        # Send action 发送关节角 
        for name in self.follower_arms:
            self.follower_arms[name].set_joint_state(finally_pose_deg)

        # 不要求记录数据时提前退出
        if not record_data:
            return

        # 如果在录制数据，还会读取 follower 当前状态：
        # TODO(rcadene)： 添加速度和其他信息
        # 读取追随者位置
        follower_pos = {}
        for name in self.follower_arms:
            before_fread_t = time.perf_counter()
            #获取当前位置
            follower_pos[name] = self.follower_arms[name].get_joint_state()
            self.logs[f"follower_pos{name}"] = follower_pos[name]

        # 通过连接追随者的当前位置来创建状态
        state = []
        for name in self.follower_arms:
            if name in follower_pos:
                state.append(follower_pos[name])
        state = np.concatenate(state)

        # 通过连接追随者的目标位置来创建动作
        action = leader_pos

        # 从相机捕捉图像
        images = {}
        for name in self.cameras:
            before_camread_t = time.perf_counter()
            images[name] = self.cameras[name].async_read()

            self.logs[f"read_camera_{name}_dt_s"] = self.cameras[name].logs["delta_timestamp_s"]
            self.logs[f"async_read_camera_{name}_dt_s"] = time.perf_counter() - before_camread_t

        # 从触觉传感器读取数据
        tactile_data = {}
        for name in self.tactiles:
            before_tactile_read_t = time.perf_counter()
            tactile_data[name] = self.tactiles[name].read()
            self.logs[f"read_tactile_{name}_dt_s"] = time.perf_counter() - before_tactile_read_t

       # 填充输出字典并格式化为 pytorch
       # 并加入相机图像 observation.images.right，用于学习训练/数据存储。
        obs_dict, action_dict = {}, {}
        obs_dict["observation.state"] = torch.from_numpy(state)

        # ✅ 打印采集状态 TODO
        # print("🧩 采集的 observation.state:")
        # print("    shape:", state.shape)
        # print("    values:", np.round(state, 2))
        # print("🤖 UR5 关节角度（前6维）:", np.round(state[:6], 2))
        # print("🔧 Gripper 状态（后3维）:", np.round(state[6:], 2))
              

        action_dict["action"] = torch.from_numpy(action)
        for name in self.cameras:
            obs_dict[f"observation.images.{name}"] = torch.from_numpy(images[name])
        
        # 添加触觉数据到观测字典
        for name in self.tactiles:
            if tactile_data[name]["points"] is not None:
                obs_dict[f"observation.tactile.{name}.points"] = torch.tensor(tactile_data[name]["points"], dtype=torch.float32)
            if tactile_data[name]["force"] is not None:
                obs_dict[f"observation.tactile.{name}.force"] = torch.tensor(tactile_data[name]["force"], dtype=torch.float32)

        return obs_dict, action_dict

    def capture_observation(self):
        """
             采集机器人当前的观测数据，包括从臂状态和摄像头图像，并格式化为 PyTorch 张量格式返回
                返回的观测值没有批次维度.
        """
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                "gello_ur5TactileRobot is not connected. You need to run `robot.connect()`."
            )

        # 读取从臂位置
        follower_pos = {}
        for name in self.follower_arms:
            follower_pos[name] = self.follower_arms[name].get_joint_state()

        
        self.logs[f"follower_pos: {name}"] = follower_pos

        # 通过连接追随者的当前位置来创建状态
        state = []
        for name in self.follower_arms:
            if name in follower_pos:
                state.append(follower_pos[name])
        state = np.concatenate(state)

        # 从相机捕捉图像
        images = {}
        for name in self.cameras:
            before_camread_t = time.perf_counter()
            images[name] = self.cameras[name].async_read()
            self.logs[f"read_camera_{name}_dt_s"] = self.cameras[name].logs["delta_timestamp_s"]
            self.logs[f"async_read_camera_{name}_dt_s"] = time.perf_counter() - before_camread_t

        # 从触觉传感器读取数据
        tactile_data = {}
        for name in self.tactiles:
            before_tactile_read_t = time.perf_counter()
            tactile_data[name] = self.tactiles[name].read()
            self.logs[f"read_tactile_{name}_dt_s"] = time.perf_counter() - before_tactile_read_t

        # 填充输出字典并将其格式化为 pytorch 格式
        obs_dict = {}
        obs_dict["observation.state"] = torch.from_numpy(state)
        for name in self.cameras:
            obs_dict[f"observation.images.{name}"] = torch.from_numpy(images[name])
        
        # 添加触觉数据到观测字典
        for name in self.tactiles:
            if tactile_data[name]["points"] is not None:
                obs_dict[f"observation.tactile.{name}.points"] = torch.tensor(tactile_data[name]["points"], dtype=torch.float32)
            if tactile_data[name]["force"] is not None:
                obs_dict[f"observation.tactile.{name}.force"] = torch.tensor(tactile_data[name]["force"], dtype=torch.float32)
        
        return obs_dict

    def send_action(self, action: torch.Tensor):
        """The provided action is expected to be a vector."""
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                "gello_ur5TactileRobot is not connected. You need to run `robot.connect()`."
            )
        for name in self.follower_arms:
            self.follower_arms[name].set_joint_state(action.numpy())

    def disconnect(self):
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                "gello_ur5TactileRobot is not connected. You need to run `robot.connect()` before disconnecting."
            )

        for name in self.follower_arms:
            self.follower_arms[name].disconnect()

        for name in self.leader_arms:
            self.leader_arms[name].disconnect()

        for name in self.cameras:
            self.cameras[name].disconnect()

        for name in self.tactiles:
            self.tactiles[name].disconnect()

        self.is_connected = False

    def __del__(self):
        if getattr(self, "is_connected", False):
            self.disconnect()
            
