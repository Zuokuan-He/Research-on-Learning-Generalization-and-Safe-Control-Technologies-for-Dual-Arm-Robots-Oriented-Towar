import pyrealsense2 as rs
import numpy as np

print("🔥 RealSenseCamera LOADED")


class RealSenseCamera:
    def __init__(self, serial, width=640, height=480, fps=30):
        print(f"🔥 INIT RealSense {serial}")

        self.serial = serial
        self.width = width
        self.height = height
        self.fps = fps

        self.pipeline = rs.pipeline()
        self.config = rs.config()

        self.config.enable_device(self.serial)
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    def connect(self):
        self.pipeline.start(self.config)

    def disconnect(self):
        self.pipeline.stop()

    def read(self):
        frames = self.pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()

        if not color_frame:
            return False, None

        image = np.asanyarray(color_frame.get_data())
        return True, image