import json
import os
import time
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, List

import serial
import serial.tools.list_ports

from lerobot.common.robot_devices.utils import (
    RobotDeviceAlreadyConnectedError,
    RobotDeviceNotConnectedError,
)

# 配置日志
logger = logging.getLogger(__name__)


@dataclass
class PaxiniTactileConfig:
    port: Optional[str] = None  # e.g. "/dev/ttyUSB0"; if None, auto-pick first
    baudrate: int = 460800
    timeout_s: float = 1.0
    log_path: Optional[Path] = None  # optional JSONL for raw logging


class PaxiniTactile:
    """
    基于原始 Read_A_Single_Sensor.py 的 Paxini 触觉传感器驱动
    完全复制原始代码的通信协议和数据处理逻辑
    """

    def __init__(self, config: PaxiniTactileConfig | None = None, **kwargs):
        if config is None:
            config = PaxiniTactileConfig()
        self.config = replace(config, **kwargs)
        self.ser: Optional[serial.Serial] = None
        self.is_connected: bool = False
        self._log_f = None

    # ===== 完全复制原始代码的通信函数 =====
    
    def _send_hex_data(self, hex_data: str) -> bool:
        """向串口发送16进制数据，完全复制原始代码"""
        try:
            data_bytes = bytes.fromhex(hex_data)
            bytes_sent = self.ser.write(data_bytes)
            logger.debug(f"成功发送 {bytes_sent} 字节数据: {hex_data}")
            return True
        except serial.SerialException as e:
            logger.error(f"串口发送错误（硬件层面）: {e}")
            return False
        except ValueError as e:
            logger.error(f"16进制转换错误: {e}，数据: {hex_data}")
            return False
        except Exception as e:
            logger.error(f"发送数据时发生未知错误: {e}")
            return False

    def _read_serial_response(self, timeout: float = 0.1) -> Optional[bytes]:
        """从串口读取响应数据，完全复制原始代码"""
        try:
            time.sleep(0.005)
            response = self.ser.read_all()
            
            if response:
                logger.debug(f"接收到 {len(response)} 字节响应数据")
                return response
            return None
        except serial.SerialException as e:
            logger.error(f"串口读取错误（硬件层面）: {e}")
            return None
        except Exception as e:
            logger.error(f"读取数据时发生未知错误: {e}")
            return None

    def _calculate_lrc(self, data: bytes) -> int:
        """计算LRC校验码，完全复制原始代码"""
        lrc = 0
        for byte in data:
            lrc = (lrc + byte) & 0xFF
        lrc = ((~lrc) + 1) & 0xFF
        return lrc

    def _get_ser_response(self, command: str, data_length: int = 0) -> Optional[str]:
        """向模组控制盒发送命令并获取响应，完全复制原始代码"""
        command_config = {
            "get_version": {
                "body": "0E 00 60 A0 01 00 00",
                "sleep": 1.0,
                "parse": "ascii"
            },
            "recalibration": {
                "body": "0E 00 70 B0 02 02 00 03 01",
                "sleep": 1.0,
                "parse": "text"
            },
            "set_mode": {
                "body": "0E 00 70 C0 0C 01 00 05",
                "sleep": 2.0,
                "parse": ""
            },
            "get_mode": {
                "body": "0E 00 70 C0 0D 00 00 B5",
                "sleep": 1.0,
                "parse": "text"
            },
            "choose_port": {
                "body": "0E 00 70 B1 0A 01 00 00",
                "sleep": 1.0,
                "parse": ""
            },
            "get_data": {
                "body": "0E 00 70 C0 06 05 00 7B 0E 04",
                "sleep": 0.00015,
                "parse": "hex"
            },
            "get_resultant_data": {
                "body": "0E 00 70 C0 06 05 00 7B F0 03",
                "sleep": 0.0005,
                "parse": "force"
            }
        }
        
        if command not in command_config:
            logger.error(f"未知命令: {command}")
            return None
        
        config = command_config[command]
        body = config["body"]
        sleep_time = config["sleep"]
        parse_type = config["parse"]
        frame_head = "55 AA 7B 7B"
        frame_tail = "55 AA 7D 7D"
        
        if command in ["get_data", "get_resultant_data"]:
            if data_length <= 0:
                logger.error(f"错误：{command} 命令需要指定有效数据长度")
                return None
                
            length_bytes = data_length.to_bytes(2, byteorder='little')
            body = f"{body}{length_bytes.hex()}"

        try:
            data_bytes = bytes.fromhex(body)
            lrc = self._calculate_lrc(data_bytes)
        except ValueError as e:
            logger.error(f"LRC计算错误: {e}，数据: {body}")
            return None
        
        full_frame = f"{frame_head}{body}{lrc:02X}{frame_tail}"
        
        if not self._send_hex_data(full_frame):
            return None
        
        time.sleep(sleep_time)
        
        response = self._read_serial_response()
        if not response:
            logger.warning("未收到设备响应")
            return None
        
        if len(response) >= 16:
            if response[0:4] == bytes.fromhex(frame_head) and response[-4:] == bytes.fromhex(frame_tail):
                error_code = response[9]
                if error_code == 0x00:
                    length_bytes = response[10:12]
                    data_length = int.from_bytes(length_bytes, byteorder='little')
                    
                    data_start = 12
                    data_end = data_start + data_length
                    response_data = response[data_start:data_end] if data_end <= len(response) else response[data_start:]
                    
                    if not response_data:
                        logger.warning("响应数据域为空")
                        return None
                    
                    if parse_type == "ascii":
                        try:
                            data_str = response_data.decode('ascii')
                            logger.info(f"{command} 响应: {data_str}")
                            return data_str
                        except UnicodeDecodeError:
                            logger.warning(f"ASCII解码失败，原始数据: {response_data.hex()}")
                    elif parse_type == "text":
                        return response_data.hex()
                    elif parse_type == "hex":
                        return response_data.hex()
                    elif parse_type == "force":
                        return response_data.hex()
                    else:
                        logger.info(f"{command} 执行成功")
                else:
                    logger.warning(f"设备返回错误码: {error_code:02X}")
            else:
                logger.warning("响应帧格式错误，帧头或帧尾不匹配")
        else:
            logger.warning(f"响应数据长度不足，无法解析（实际长度: {len(response)} 字节）")
        
        return None

    def _initialize_device(self) -> bool:
        """初始化设备，完全复制原始代码"""
        try:
            logger.info("开始设备初始化...")

            if not self._get_ser_response("get_version"):
                logger.error("获取设备版本信息失败")
                return False

            self._get_ser_response("set_mode")
            self._get_ser_response("get_mode")
            self._get_ser_response("choose_port")

            logger.info("设备初始化完成")
            return True
        except Exception as e:
            logger.error(f"设备初始化过程中发生异常: {e}")
            return False

    def _convert_hex_to_sensor_data(self, valid_data: str, axis_types: List[str]) -> Optional[List[int]]:
        """将16进制数据按轴类型转换为传感器数值，完全复制原始代码"""
        try:
            bytes_data = bytes.fromhex(valid_data)
            result = []
            
            if len(bytes_data) != len(axis_types):
                logger.error(f"数据长度与轴类型数量不匹配，数据长度: {len(bytes_data)}, 轴类型数量: {len(axis_types)}")
                return None
            
            for byte, axis_type in zip(bytes_data, axis_types):
                if axis_type == "signed":
                    value = byte if byte < 128 else byte - 256
                elif axis_type == "unsigned":
                    value = byte
                else:
                    logger.warning(f"未知轴类型: {axis_type}，使用默认有符号转换")
                    value = byte if byte < 128 else byte - 256
                result.append(value)
                
            return result
        
        except ValueError as e:
            logger.error(f"十六进制数据解析错误: {e}，数据: {valid_data}")
            return None
        except Exception as e:
            logger.error(f"数据转换异常: {e}")
            return None

    def _get_raw_sensor_data(self, command: str, request_length: int, trim_length: int) -> Optional[List]:
        """获取传感器原始数据并进行基础处理，完全复制原始代码"""
        if command not in ["get_data", "get_resultant_data"]:
            logger.error(f"不支持的命令类型: {command}")
            return None
        
        data = self._get_ser_response(command, request_length)
        if not data:
            logger.error(f"获取{command}传感器原始数据失败")
            return None
        
        if len(data) <= trim_length * 2:
            logger.error(f"数据长度不足，实际 {len(data)} 个字符，至少需要 {trim_length*2} 个字符")
            return None
        
        valid_data = data[trim_length*2:]
        
        expected_char_length = request_length * 2
        if len(valid_data) != expected_char_length:
            logger.error(f"裁切后数据长度不符，实际 {len(valid_data)} 个字符，期望 {expected_char_length} 个字符")
            return None
        
        if command == "get_resultant_data":
            axis_types = ["signed", "signed", "unsigned"]
            return self._convert_hex_to_sensor_data(valid_data, axis_types)
        
        elif command == "get_data":
            points = []
            bytes_data = bytes.fromhex(valid_data)
            
            if len(bytes_data) != request_length:
                logger.error(f"数据长度不符，{request_length}字节，实际{len(bytes_data)}字节")
                return None
                
            for i in range(0, request_length, 3):
                x = bytes_data[i]
                y = bytes_data[i+1]
                z = bytes_data[i+2]
                
                x_signed = x if x < 128 else x - 256
                y_signed = y if y < 128 else y - 256
                
                points.append([x_signed, y_signed, z])
                
            return points
        
        return None

    # ===== 公共接口 =====
    
    def connect(self):
        """连接触觉传感器"""
        if self.is_connected:
            raise RobotDeviceAlreadyConnectedError("PaxiniTactile already connected")

        port = self.config.port
        if port is None:
            ports = list(serial.tools.list_ports.comports())
            if not ports:
                raise OSError("No serial ports found for Paxini tactile")
            port = ports[0].device

        self.ser = serial.Serial(port, self.config.baudrate, timeout=self.config.timeout_s)
        logger.info(f"成功连接到串口: {self.ser.name}")

        if not self._initialize_device():
            self.ser.close()
            self.ser = None
            raise OSError("触觉传感器初始化失败")

        if self.config.log_path is not None:
            Path(self.config.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_f = open(self.config.log_path, "a", encoding="utf-8", buffering=1)

        self.is_connected = True

    def read(self) -> dict:
        """读取触觉数据，完全按照原始代码的逻辑"""
        if not self.is_connected or self.ser is None:
            raise RobotDeviceNotConnectedError("PaxiniTactile is not connected")

        last_points = None
        
        # 获取传感器全部测点的数据
        points = self._get_raw_sensor_data("get_data", 360, trim_length=6)
        if points:
            last_points = points

        # 读取合力（force）
        force = self._get_raw_sensor_data("get_resultant_data", 3, trim_length=6)
        
        record = {
            "points": last_points,
            "force": force,
        }

        # 只有当两个数据都成功获取时才记录到日志
        if self._log_f is not None and record["points"] is not None and record["force"] is not None:
            from datetime import datetime
            now = datetime.now().astimezone()
            ts = now.isoformat(timespec="microseconds")
            self._log_f.write(
                json.dumps({
                    "timestamp": ts, 
                    "raw_points_data": record["points"], 
                    "raw_force_data": record["force"]
                }, ensure_ascii=False) + "\n"
            )

        return record

    def async_read(self) -> dict:
        """异步读取接口"""
        return self.read()

    def disconnect(self):
        """断开连接"""
        if not self.is_connected:
            raise RobotDeviceNotConnectedError("PaxiniTactile is not connected")
        
        if self._log_f is not None:
            try:
                self._log_f.close()
            finally:
                self._log_f = None
        
        if self.ser is not None:
            try:
                self.ser.close()
            finally:
                self.ser = None
        
        self.is_connected = False

    def __del__(self):
        if getattr(self, "is_connected", False):
            try:
                self.disconnect()
            except Exception:
                pass
