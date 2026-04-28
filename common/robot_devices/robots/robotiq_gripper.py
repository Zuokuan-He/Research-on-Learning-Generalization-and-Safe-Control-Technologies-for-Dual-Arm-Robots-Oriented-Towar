# robotiq_pgi_compatible.py
from lerobot.common.robot_devices.robots.robtiq_binary_driver import RobotiqGripper as _RobotiqGripper
import time

class RobotiqGripper:
    def __init__(self, comport="/dev/ttyUSB1", baudrate=115200, control_hz=60):
        self.gripper = _RobotiqGripper(comport=comport, baud=baudrate, control_hz=control_hz)
        self.dev = 0

    def connect(self, port="/dev/ttyUSB1", timeout=1, baudrate=115200, stopbits=1, bytesize=8, parity='N', slave=9):
        # robotiq驱动是自动connect的，这里直接返回True以兼容PGI代码
        print("gripper connected")
        return True

    def disconnect(self):
        self.gripper.shutdown()

    def apply_action(self, position=0, force=0, speed=0):
        # robotiq动作接口
        self.gripper.move(self.dev, pos=position, vel=speed, force=force, block=True)

    def read_info(self):
        return (self.read_force(), self.read_speed(), self.read_position(), self.read_current_position(), self.read_grip_state())

    def set_force(self, force):
        pos = self.get_req_pos()
        self.gripper.move(self.dev, pos=pos, vel=255, force=force, block=True)
        print("force")

    def read_force(self):
        return self.gripper.get_current(self.dev)

    def set_position(self, position):
        self.gripper.move(self.dev, pos=position, vel=255, force=255, block=False)

    def read_position(self):
        return self.gripper.get_pos(self.dev)

    def set_speed(self, speed):
        pos = self.get_req_pos()
        # 只更新目标速度，避免在这里阻塞等待动作完成
        self.gripper.move(self.dev, pos=pos, vel=speed, force=255, block=False)
        print("speed")

    def read_speed(self):
        # Robotiq原生无速度反馈
        return None

    def calibrate(self):
        print("Robotiq 2F-85 不需要calibrate")

    def read_grip_state(self):
        # 0:运动中，1:未夹到物体，2:夹到物体，3:掉落
        return self.gripper.object_detected(self.dev)

    def read_current_position(self):
        return self.gripper.get_pos(self.dev)

    def read_current_Speed(self):
        return None

    def read_current_Force(self):
        return self.gripper.get_current(self.dev)

    def write_to_flash(self, save):
        print("Robotiq不支持写入Flash")

    def set_initialization_direction(self, direction):
        print("Robotiq不支持初始化方向")

    def read_initialization_state(self):
        return int(self.gripper.is_ready(self.dev))

    def read_initialization_direction(self):
        print("Robotiq不支持读取初始化方向")
        return None

    def set_device_id(self, device_id):
        print("Robotiq不支持设置设备ID")

    def read_device_id(self):
        print("Robotiq不支持读取设备ID")
        return None

    def set_baud_rate(self, baud_rate_index):
        print("Robotiq不支持动态波特率更改")

    def read_baud_rate(self):
        return None

    def set_stop_bits(self, stop_bits):
        return None

    def read_stop_bits(self):
        return None

    def set_parity(self, parity):
        return None

    def read_parity(self):
        return None

    def test_io_parameters(self, io_function):
        print("Robotiq不支持IO")

    def set_io_mode(self, mode):
        return None

    def read_io_mode(self):
        return None

    def set_io_level(self, io_number, level):
        return None

    def read_io_level(self, io_number):
        return None

    def set_io_parameters(self, io_param, value):
        return None

    def read_io_parameters(self, io_param):
        return None

    def get_status(self):
        return self.gripper.print_status(self.dev)

    def get_req_pos(self):
        return self.gripper.get_req_pos(self.dev)



if __name__ == "__main__":
    # 实例化（参数可根据实际改）
    gripper = RobotiqGripper(comport="/dev/ttyUSB1", baudrate=115200)

    # 兼容PGI接口
    gripper.connect(port="/dev/ttyUSB1", baudrate=115200)

    try:
        print("激活夹爪 ...")
        gripper.gripper.activate_gripper()   # 激活robotiq（robtiq_binary_driver实现）
        time.sleep(1)

        # print("打开夹爪 ...")
        # gripper.apply_action(position=0, force=100, speed=100)
        # time.sleep(2)

        # print("关闭夹爪 ...")
        # gripper.apply_action(position=255, force=100, speed=100)
        # time.sleep(2)

        print("夹爪半开 ...")
        gripper.apply_action(position=99, force=100, speed=100)
        time.sleep(2)

        # 读状态
        print("夹爪状态：")
        gripper.get_status()
        print("实际位置：", gripper.read_position())
        print("夹持状态：", gripper.read_grip_state())
        print("夹爪力：", gripper.read_force())

    finally:
        gripper.disconnect()
