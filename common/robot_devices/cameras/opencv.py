"""
This file contains utilities for recording frames from cameras. For more info look at `OpenCVCamera` docstring.
"""

import argparse
import concurrent.futures
import math
import platform
import shutil
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Thread

import os
import cv2
import numpy as np
from PIL import Image

from lerobot.common.robot_devices.utils import RobotDeviceAlreadyConnectedError, RobotDeviceNotConnectedError
from lerobot.common.utils.utils import capture_timestamp_utc
from lerobot.scripts.control_robot import busy_wait

# Use 1 thread to avoid blocking the main thread. Especially useful during data collection
# when other threads are used to save the images.
cv2.setNumThreads(1)

# The maximum opencv device index depends on your operating system. For instance,
# if you have 3 cameras, they should be associated to index 0, 1, and 2. This is the case
# on MacOS. However, on Ubuntu, the indices are different like 6, 16, 23.
# When you change the USB port or reboot the computer, the operating system might
# treat the same cameras as new devices. Thus we select a higher bound to search indices.
MAX_OPENCV_INDEX = 60


# 扫描当前系统中可用的摄像头索引（编号）
# 一个可用摄像头索引的列表
def find_camera_indices(raise_when_empty=False, max_index_search_range=MAX_OPENCV_INDEX):
    if platform.system() == "Linux":
        # Linux uses camera ports
        print("Linux detected. Finding available camera indices through scanning '/dev/video*' ports")
        possible_camera_ids = []
        for port in Path("/dev").glob("video*"):
            camera_idx = int(str(port).replace("/dev/video", ""))
            possible_camera_ids.append(camera_idx)
    else:
        print(
            "Mac or Windows detected. Finding available camera indices through "
            f"scanning all indices from 0 to {MAX_OPENCV_INDEX}"
        )
        possible_camera_ids = range(max_index_search_range)

    camera_ids = []
    for camera_idx in possible_camera_ids:
        camera = cv2.VideoCapture(camera_idx)
        is_open = camera.isOpened()
        camera.release()

        if is_open:
            print(f"Camera found at index {camera_idx}")
            camera_ids.append(camera_idx)

    if raise_when_empty and len(camera_ids) == 0:
        raise OSError(
            "Not a single camera was detected. Try re-plugging, or re-installing `opencv2`, "
            "or your camera driver, or make sure your camera is compatible with opencv2."
        )

    return camera_ids


# 将摄像头拍到的单帧图像保存为 PNG 文件
# 把 numpy 数组转换成 PIL Image，然后存储到磁盘
def save_image(img_array, camera_index, frame_index, images_dir):
    img = Image.fromarray(img_array)
    path = images_dir / f"camera_{camera_index:02d}_frame_{frame_index:06d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path), quality=100)


# 从一个或多个摄像头连续录制图像帧，保存到指定目录
# 保存图像文件到硬盘
def save_images_from_cameras(
    images_dir: Path, camera_ids: list[int] | None = None, fps=None, width=None, height=None, record_time_s=10
):
    if camera_ids is None:
        camera_ids = find_camera_indices()

    print("Connecting cameras")
    cameras = []
    for cam_idx in camera_ids:
        camera = OpenCVCamera(cam_idx, fps=fps, width=width, height=height)
        camera.connect()
        print(
            f"OpenCVCamera({camera.camera_index}, fps={camera.fps}, width={camera.width}, "
            f"height={camera.height}, color_mode={camera.color_mode})"
        )
        cameras.append(camera)

    images_dir = Path(images_dir)
    if images_dir.exists():
        shutil.rmtree(
            images_dir,
        )
    images_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving images to {images_dir}")
    frame_index = 0
    start_time = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        while True:
            now = time.perf_counter()

            for camera in cameras:
                # If we use async_read when fps is None, the loop will go full speed, and we will endup
                # saving the same images from the cameras multiple times until the RAM/disk is full.
                image = camera.read() if fps is None else camera.async_read()

                executor.submit(
                    save_image,
                    image,
                    camera.camera_index,
                    frame_index,
                    images_dir,
                )

            if fps is not None:
                dt_s = time.perf_counter() - now
                busy_wait(1 / fps - dt_s)

            if time.perf_counter() - start_time > record_time_s:
                break

            print(f"Frame: {frame_index:04d}\tLatency (ms): {(time.perf_counter() - now) * 1000:.2f}")

            frame_index += 1

    print(f"Images have been saved to {images_dir}")


# 摄像头配置的数据结构，包含帧率、宽、高和颜色模式
# 用途：给摄像头类传入初始化参数，方便管理和复用
# 校验：初始化时会检查颜色模式，只能是 "rgb" 或 "bgr"
@dataclass
class OpenCVCameraConfig:
    """
     Intel Real Sense D405 的测试选项示例：

    ```python
        OpenCVCameraConfig(30, 640, 480)
        OpenCVCameraConfig(60, 640, 480)
        OpenCVCameraConfig(90, 640, 480)
        OpenCVCameraConfig(30, 1280, 720)
    ```
    """

    fps: int | None = None
    width: int | None = None
    height: int | None = None
    color_mode: str = "rgb"

    def __post_init__(self):
        if self.color_mode not in ["rgb", "bgr"]:
            raise ValueError(
                f"Expected color_mode values are 'rgb' or 'bgr', but {self.color_mode} is provided."
            )

# 文件的核心，封装了一个摄像头对象的操作
class OpenCVCamera:
    """
        OpenCVCamera 类可以有效地记录摄像机的图像。它依靠 opencv2 与摄像机进行通信。大多数摄像头都兼容。
        更多信息，请参阅[Video I/O with OpenCV Overview](https://docs.opencv.org/4.x/d0/da7/videoio_overview.html)。

        OpenCVCamera 实例需要一个摄像头索引（例如 `OpenCVCamera(camera_index=0)`）。
        当您只有一个摄像头（如笔记本电脑的网络摄像头）时，摄像头索引预计为 0，但也可能非常不同，如果您重启计算机或重新插入摄像头，摄像头索引
        可能会改变。这种行为取决于您的操作系统。

        要查找摄像机的索引，可以运行我们的实用程序脚本，为每台摄像机保存几帧图像：
        ```bash
            python lerobot/common/robot_devices/cameras/opencv.py --images-dir outputs/images_from_opencv_cameras
        ```

        实例化 OpenCVC 摄像头时，如果没有提供特定配置，将使用给定摄像头的默认帧频、宽度、高度和 color_mode
        使用示例
        ```python
             camera = OpenCVCamera(camera_index=0)
             camera.connect()
             color_image = camera.read()
             # 使用完相机后，请考虑断开连接
             camera.disconnect()
        ```


        更改默认帧频、宽度、高度和 color_mode 的示例：
        ```python
        camera = OpenCVCamera(0, fps=30, width=1280, height=720)
        camera = connect()  # 应用设置，如果这些设置与摄像机不兼容，可能会出错

        camera = OpenCVCamera(0, fps=90, width=640, height=480)
        camera = connect()

        camera = OpenCVCamera(0, fps=90, width=640, height=480, color_mode="bgr")
        camera = connect()
    ```
    """

    def __init__(self, camera_index: int, config: OpenCVCameraConfig | None = None, **kwargs):
        if config is None:
            config = OpenCVCameraConfig()
        # Overwrite config arguments using kwargs
        config = replace(config, **kwargs)

        self.camera_index = camera_index
        self.fps = config.fps
        self.width = config.width
        self.height = config.height
        self.color_mode = config.color_mode

        self.camera = None
        self.is_connected = False
        self.thread = None
        self.stop_event = None
        self.color_image = None
        self.logs = {}

    """
        连接并打开摄像头设备。
        尝试设置帧率、分辨率等参数。
        验证设置是否成功。
    """
    def connect(self):
        if self.is_connected:
            raise RobotDeviceAlreadyConnectedError(f"Camera {self.camera_index} is already connected.")

        # 首先创建一个临时摄像机，尝试访问 `camera_index`、
        # 并通过调用 `isOpened` 来验证它是否是一个有效的摄像机。

        # if platform.system() == "Linux":
        #     # Linux 使用端口连接摄像头
        #     tmp_camera = cv2.VideoCapture(f"/dev/video{self.camera_index}")
        # else:
        #     tmp_camera = cv2.VideoCapture(self.camera_index)

        # 判断 camera_index 是路径还是纯数字
        if isinstance(self.camera_index, str) and os.path.exists(self.camera_index):
            # 是设备路径，例如 /dev/head-cam 或 /dev/video4
            tmp_camera = cv2.VideoCapture(self.camera_index)
        elif platform.system() == "Linux":
            # 是整数 index，在 Linux 上转成 /dev/videoX
            tmp_camera = cv2.VideoCapture(f"/dev/video{self.camera_index}")
        else:
            tmp_camera = cv2.VideoCapture(self.camera_index)

        is_camera_open = tmp_camera.isOpened()
        # 释放摄像机，使其可被 `find_camera_indices` 访问
        del tmp_camera

        # 如果摄像机不工作，则显示与 # 有效摄像机相对应的摄像机索引。
        # 有效的摄像机。
        # if not is_camera_open:
        #     # 在打印回溯之前，验证所提供的 `camera_index` 是否有效
        #     available_cam_ids = find_camera_indices()
        #     if self.camera_index not in available_cam_ids:
        #         raise ValueError(
        #             f"`camera_index` is expected to be one of these available cameras {available_cam_ids}, but {self.camera_index} is provided instead. "
        #             "To find the camera index you should use, run `python lerobot/common/robot_devices/cameras/opencv.py`."
        #         )

        #     raise OSError(f"Can't access camera {self.camera_index}.")
        
        if not is_camera_open:
            # 若 camera_index 是设备路径，且文件存在，则认为合法
            if isinstance(self.camera_index, str) and os.path.exists(self.camera_index):
                raise OSError(f"Can't access camera device {self.camera_index} (path exists but cannot be opened).")

            # 否则走 index 检查逻辑
            available_cam_ids = find_camera_indices()
            if self.camera_index not in available_cam_ids:
                raise ValueError(
                    f"`camera_index` is expected to be one of these available cameras {available_cam_ids}, "
                    f"but {self.camera_index} is provided instead. To find the camera index you should use, "
                    "run `python lerobot/common/robot_devices/cameras/opencv.py`."
                )
            raise OSError(f"Can't access camera {self.camera_index}.")



        # 重新打开摄像头以防 isOpened 阻塞
        if isinstance(self.camera_index, str) and os.path.exists(self.camera_index):
            self.camera = cv2.VideoCapture(self.camera_index)
        elif platform.system() == "Linux":
            self.camera = cv2.VideoCapture(f"/dev/video{self.camera_index}")
        else:
            self.camera = cv2.VideoCapture(self.camera_index)

        # # 其次，创建下游使用的摄像头。
        # # 注意：由于某些未知原因，调用 `isOpened` 时会阻塞摄像机，然后 # 需要重新创建摄像机。
        # # 需要重新创建。
        # if platform.system() == "Linux":
        #     self.camera = cv2.VideoCapture(f"/dev/video{self.camera_index}")
        # else:
        #     self.camera = cv2.VideoCapture(self.camera_index)

        if self.fps is not None:
            self.camera.set(cv2.CAP_PROP_FPS, self.fps)
        if self.width is not None:
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        actual_fps = self.camera.get(cv2.CAP_PROP_FPS)
        actual_width = self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)

        if self.fps is not None and not math.isclose(self.fps, actual_fps, rel_tol=1e-3):
            raise OSError(
                f"Can't set {self.fps=} for camera {self.camera_index}. Actual value is {actual_fps}."
            )
        if self.width is not None and self.width != actual_width:
            raise OSError(
                f"Can't set {self.width=} for camera {self.camera_index}. Actual value is {actual_width}."
            )
        if self.height is not None and self.height != actual_height:
            raise OSError(
                f"Can't set {self.height=} for camera {self.camera_index}. Actual value is {actual_height}."
            )

        self.fps = actual_fps
        self.width = actual_width
        self.height = actual_height

        self.is_connected = True

    """
        读取当前摄像头的一帧图像（阻塞调用）。
        可临时指定输出颜色模式。
        会检测图像尺寸是否符合预期。
        记录读取时长和时间戳。
    """
    def read(self, temporary_color_mode: str | None = None) -> np.ndarray:
        """从摄像机读取帧，格式为（高度、宽度、通道）（例如（640, 480, 3）），而 pytorch 格式是通道优先。

        注意：每秒读取一帧数据的频率为 `camera.fps`，并且是阻塞的。
        如果要从其他传感器读取数据，建议使用 `camera.async_read()`，它是 `camera.read()` 的非阻塞版本。
        """
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                f"OpenCVCamera({self.camera_index}) is not connected. Try running `camera.connect()` first."
            )

        start_time = time.perf_counter()

        ret, color_image = self.camera.read()
        if not ret:
            raise OSError(f"Can't capture color image from camera {self.camera_index}.")

        requested_color_mode = self.color_mode if temporary_color_mode is None else temporary_color_mode

        if requested_color_mode not in ["rgb", "bgr"]:
            raise ValueError(
                f"Expected color values are 'rgb' or 'bgr', but {requested_color_mode} is provided."
            )

        # OpenCV 默认使用 BGR 格式（蓝绿红）进行所有操作，包括显示图像。
        # 然而，深度学习框架（如 LeRobot）默认使用 RGB 格式来训练神经网络、
        # 因此，我们将图像颜色从 BGR 转换为 RGB。
        if requested_color_mode == "rgb":
            color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)

        h, w, _ = color_image.shape
        if h != self.height or w != self.width:
            raise OSError(
                f"Can't capture color image with expected height and width ({self.height} x {self.width}). ({h} x {w}) returned instead."
            )

        # 记录读取图像所需的秒数
        self.logs["delta_timestamp_s"] = time.perf_counter() - start_time

        # 记录接收图像的 UTC 时间
        self.logs["timestamp_utc"] = capture_timestamp_utc()

        return color_image

    # 供后台线程执行的函数，循环调用 read() 不断刷新图像。
    def read_loop(self):
        while self.stop_event is None or not self.stop_event.is_set():
            self.color_image = self.read()

    """
        非阻塞异步读取摄像头图像。
        内部启动一个后台线程持续读取图像。
        返回最近读取的图像。
    """
    def async_read(self):
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                f"OpenCVCamera({self.camera_index}) is not connected. Try running `camera.connect()` first."
            )

        if self.thread is None:
            self.stop_event = threading.Event()
            self.thread = Thread(target=self.read_loop, args=())
            self.thread.daemon = True
            self.thread.start()

        num_tries = 0
        while self.color_image is None:
            num_tries += 1
            time.sleep(1 / self.fps)
            if num_tries > self.fps and (self.thread.ident is None or not self.thread.is_alive()):
                raise Exception(
                    "The thread responsible for `self.async_read()` took too much time to start. There might be an issue. Verify that `self.thread.start()` has been called."
                )

        return self.color_image

    # 关闭摄像头设备，停止线程，释放资源。
    def disconnect(self):
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                f"OpenCVCamera({self.camera_index}) is not connected. Try running `camera.connect()` first."
            )

        if self.thread is not None and self.thread.is_alive():
            # wait for the thread to finish
            self.stop_event.set()
            self.thread.join()
            self.thread = None
            self.stop_event = None

        self.camera.release()
        self.camera = None

        self.is_connected = False

    def __del__(self):
        if getattr(self, "is_connected", False):
            self.disconnect()


# 功能：
#     通过命令行接口允许用户运行此脚本来捕获摄像头图像。
#     支持参数指定摄像头列表、帧率、分辨率、保存路径、录制时间。
#     方便调试和快速采集摄像头图像。
if __name__ == "__main__":
    # 这句判断当前脚本是否是直接执行（而不是被导入为模块）。如果是直接执行，执行主函数体内代码。
    parser = argparse.ArgumentParser(
        description="Save a few frames using `OpenCVCamera` for all cameras connected to the computer, or a selected subset."
    )
    #
    parser.add_argument(
        "--camera-ids",
        type=int,
        nargs="*",
        default=None,
        help="用于实例化 `OpenCVCamera` 的摄像机索引列表。如果未提供，则查找并使用所有可用的摄像机索引。",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="设置所有摄像机每秒记录的帧数。如果未提供，则使用每台摄像机的默认帧数。",
    )
    parser.add_argument(
        "--width",
        type=str,
        default=None,
        help="设置所有摄像机的宽度。如果未提供，则使用每台摄像机的默认宽度。",
    )
    parser.add_argument(
        "--height",
        type=str,
        default=None,
        help="设置所有摄像机的高度。如果未提供，则使用每台摄像机的默认高度。",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default="outputs/images_from_opencv_cameras",
        help="指定采集图片保存的目录，为每台摄像机保存几帧图像。",
    )
    parser.add_argument(
        "--record-time-s",
        type=float,
        default=2.0,
        help="采集的总时长，单位秒。默认采集 2 秒。",
    )
    # 解析命令行传入的参数
    args = parser.parse_args()
    # 命令行传的参数直接控制摄像头采集的各种配置
    save_images_from_cameras(**vars(args))
