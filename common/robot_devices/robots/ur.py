from typing import Dict

import numpy as np


class URRobot():
    """这是对 UR 机械臂+Robotiq 夹爪的底层驱动类，主要实现对真实 UR 机器臂的控制。"""

    def __init__(self, robot_ip: str = "192.168.1.15", no_gripper: bool = False):
        import rtde_control
        import rtde_receive

        self._last_joint_state = None
        # 篮子是0.6
        # 1.4
        self._max_joint_speed = np.deg2rad(1.4)  # 每帧最多移动5度，单位是弧度

        try:
            self.robot = rtde_control.RTDEControlInterface(robot_ip)
        except Exception as e:
            print(e)
            print(robot_ip)

        self.r_inter = rtde_receive.RTDEReceiveInterface(robot_ip)
        if not no_gripper:

            from lerobot.common.robot_devices.robots.robotiq_gripper import RobotiqGripper
            self.gripper = RobotiqGripper(comport="/dev/ttyUSB1", baudrate=115200)          # ← 2⃣ 替换实例化
            self.gripper.connect(port="/dev/ttyUSB1", baudrate=115200)                      # ← 3⃣ connect参数对齐

            self.gripper.gripper.activate_gripper()  
        
            self.gripper.set_speed(130)

        [print("connect") for _ in range(4)]

        self._free_drive = False
        self.robot.endFreedriveMode()
        self._use_gripper = not no_gripper

    def num_dofs(self) -> int:
        """Get the number of joints of the robot.

        Returns:
            int: The number of joints of the robot.
        """
        if self._use_gripper:
            return 7
        return 6

    # 已经处理完归一化 
    # 全闭位置最大 231
    # 用电流值表征夹爪的力 最大0.7
    def get_gripper_Info(self) -> np.ndarray: #-> float:
        gripper_pos = self.gripper.read_current_position()
        #gripper_Speed = self.gripper.read_current_Speed()
        gripper_Force = self.gripper.read_current_Force()
        gripper_state = self.gripper.read_grip_state()

        return np.array([gripper_pos / 231, gripper_Force / 0.7, gripper_state])

    def get_joint_state(self) -> np.ndarray:
        """Get the current state of the leader robot.

        Returns:
            T: The current state of the leader robot.
        """
        robot_joints = self.r_inter.getActualQ()
        robot_joints = np.rad2deg(robot_joints)
        if self._use_gripper:
            gripper_Info = self.get_gripper_Info()
            pos = np.append(robot_joints, gripper_Info)
        else:
            pos = robot_joints
        return pos

    def set_joint_state(self, joint_state: np.ndarray) -> None:
        velocity = 0.2     # 控制器参考速度（仍然无效，但保留）
        acceleration = 0
        dt = 1.0 / 500
        lookahead_time = 0.2
        gain = 100

        robot_joints_deg = joint_state[:6]
        robot_joints_rad = np.radians(robot_joints_deg)

        # 初始化时直接设为当前目标
        if self._last_joint_state is None:
            self._last_joint_state = robot_joints_rad

        # 差值速度控制：限速移动
        delta = robot_joints_rad - self._last_joint_state
        delta_clipped = np.clip(delta, -self._max_joint_speed, self._max_joint_speed)
        smoothed_joint_state = self._last_joint_state + delta_clipped
        self._last_joint_state = smoothed_joint_state

        # 控制周期开始
        t_start = self.robot.initPeriod()
        

        self.robot.servoJ(
            smoothed_joint_state, velocity, acceleration, dt, lookahead_time, gain
        )

        # 夹爪部分
        if self._use_gripper:
            if len(joint_state) == 7:
                # 老式数据: [6关节, gripper_pos]
                gripper_pos = int(np.clip(joint_state[-1] * 231, 0, 231))
            elif len(joint_state) >= 9:
                # 新式数据: [6关节, pos, force, state]
                gripper_pos = int(np.clip(joint_state[-3] * 231, 0, 231))
            else:
                raise ValueError(f"未知joint_state长度: {len(joint_state)}")

            if len(joint_state) >= 9:
                gripper_force = int(np.clip(joint_state[-2] * 0.7, 0, 0.7))
                self.gripper.move(self.dev, pos=gripper_pos, vel=255, force=gripper_force, block=True)
            else:
                self.gripper.set_position(gripper_pos)

        self.robot.waitPeriod(t_start)


    def freedrive_enabled(self) -> bool:
        """Check if the robot is in freedrive mode.

        Returns:
            bool: True if the robot is in freedrive mode, False otherwise.
        """
        return self._free_drive

    def set_freedrive_mode(self, enable: bool) -> None:
        """Set the freedrive mode of the robot.

        Args:
            enable (bool): True to enable freedrive mode, False to disable it.
        """
        if enable and not self._free_drive:
            self._free_drive = True
            self.robot.freedriveMode()
        elif not enable and self._free_drive:
            self._free_drive = False
            self.robot.endFreedriveMode()

    def get_observations(self) -> Dict[str, np.ndarray]:
        joints = self.get_joint_state()
        pos_quat = np.zeros(7)
        gripper_pos = np.array([joints[-1]])
        return {
            "joint_positions": joints,
            "joint_velocities": joints,
            "ee_pos_quat": pos_quat,
            "gripper_position": gripper_pos,
        }


    def connect(self) -> None:
        pass
        
    def disconnect(self) -> None:
        """Disconnect from the robot."""
        if self._use_gripper:
            self.gripper.disconnect()

def main():
    ur = URRobot("192.168.1.15", no_gripper=False)
    print(ur)
    ur.set_freedrive_mode(True)
    print(ur.get_observations())


if __name__ == "__main__":
    main()
