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
    Minimal driver for the Paxini tactile module exposing connect/read/disconnect.

    read() returns a dict containing:
      - "points": list of 120 elements [x_signed, y_signed, z_uint]
      - "force": list [Fx_signed, Fy_signed, Fz_uint]
    """

    def __init__(self, config: PaxiniTactileConfig | None = None, **kwargs):
        if config is None:
            config = PaxiniTactileConfig()
        self.config = replace(config, **kwargs)
        self.ser: Optional[serial.Serial] = None
        self.is_connected: bool = False
        self._last_points = None
        self._log_f = None

    # ---- low-level helpers (adapted from user's script) ----
    @staticmethod
    def _calculate_lrc(data: bytes) -> int:
        lrc = 0
        for b in data:
            lrc = (lrc + b) & 0xFF
        lrc = ((~lrc) + 1) & 0xFF
        return lrc

    def _send_frame(self, body_hex: str) -> None:
        assert self.ser is not None
        frame_head = "55 AA 7B 7B"
        frame_tail = "55 AA 7D 7D"
        data_bytes = bytes.fromhex(body_hex)
        lrc = self._calculate_lrc(data_bytes)
        full_frame = f"{frame_head}{body_hex}{lrc:02X}{frame_tail}"
        self.ser.write(bytes.fromhex(full_frame))

    def _read_all(self) -> bytes:
        assert self.ser is not None
        time.sleep(0.005)
        return self.ser.read_all()

    def _request_and_parse(self, command: str, data_length: int, trim_length: int = 6) -> Optional[bytes]:
        # map commands
        if command == "get_data":
            body = "0E 00 70 C0 06 05 00 7B 0E 04"
            sleep_time = 0.00015
        elif command == "get_resultant_data":
            body = "0E 00 70 C0 06 05 00 7B F0 03"
            sleep_time = 0.0005
        else:
            return None

        # append little-endian length
        length_bytes = data_length.to_bytes(2, byteorder="little").hex()
        body = f"{body}{length_bytes}"

        self._send_frame(body)
        time.sleep(sleep_time)
        response = self._read_all()
        if len(response) < 16:
            return None
        if not (
            response[0:4] == bytes.fromhex("55 AA 7B 7B")
            and response[-4:] == bytes.fromhex("55 AA 7D 7D")
        ):
            return None
        if response[9] != 0x00:
            return None
        data_len = int.from_bytes(response[10:12], byteorder="little")
        data_start = 12
        data_end = data_start + data_len
        if data_end > len(response):
            return None
        
        # 裁切头部数据，与原始代码保持一致
        raw_data = response[data_start:data_end]
        if len(raw_data) <= trim_length:
            return None
        return raw_data[trim_length:]

    @staticmethod
    def _bytes_to_points_120x3(data: bytes) -> Optional[list[list[int]]]:
        if len(data) != 360:
            return None
        points: list[list[int]] = []
        for i in range(0, 360, 3):
            x = data[i]
            y = data[i + 1]
            z = data[i + 2]
            x_signed = x if x < 128 else x - 256
            y_signed = y if y < 128 else y - 256
            points.append([x_signed, y_signed, z])
        return points

    @staticmethod
    def _bytes_to_force_xyz(data: bytes) -> Optional[list[int]]:
        if len(data) != 3:
            return None
        fx = data[0] if data[0] < 128 else data[0] - 256
        fy = data[1] if data[1] < 128 else data[1] - 256
        fz = data[2]
        return [fx, fy, fz]

    # ---- public API ----
    def connect(self):
        if self.is_connected:
            raise RobotDeviceAlreadyConnectedError("PaxiniTactile already connected")

        port = self.config.port
        if port is None:
            ports = list(serial.tools.list_ports.comports())
            if not ports:
                raise OSError("No serial ports found for Paxini tactile")
            port = ports[0].device

        self.ser = serial.Serial(port, self.config.baudrate, timeout=self.config.timeout_s)

        # minimal init sequence from user's script
        # get_version
        self._send_frame("0E 00 60 A0 01 00 00")
        time.sleep(1.0)
        _ = self._read_all()
        # set_mode
        self._send_frame("0E 00 70 C0 0C 01 00 05")
        time.sleep(2.0)
        _ = self._read_all()
        # choose_port
        self._send_frame("0E 00 70 B1 0A 01 00 00")
        time.sleep(1.0)
        _ = self._read_all()

        if self.config.log_path is not None:
            Path(self.config.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_f = open(self.config.log_path, "a", encoding="utf-8", buffering=1)

        self.is_connected = True

    def read(self) -> dict:
        if not self.is_connected or self.ser is None:
            raise RobotDeviceNotConnectedError("PaxiniTactile is not connected")

        # 按照原始代码的逻辑：先获取 points 数据
        points_bytes = self._request_and_parse("get_data", 360, trim_length=6)
        if points_bytes is not None:
            self._last_points = self._bytes_to_points_120x3(points_bytes)

        # 然后获取合力数据
        force_bytes = self._request_and_parse("get_resultant_data", 3, trim_length=6)
        force = self._bytes_to_force_xyz(force_bytes) if force_bytes is not None else None

        record = {
            "points": self._last_points,
            "force": force,
        }

        # 只有当两个数据都成功获取时才记录到日志（与原始代码逻辑一致）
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
            self._last_points = None  # 清空，等待下一帧

        return record

    def async_read(self) -> dict:
        # For interface parity; synchronous for now
        return self.read()

    def disconnect(self):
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





