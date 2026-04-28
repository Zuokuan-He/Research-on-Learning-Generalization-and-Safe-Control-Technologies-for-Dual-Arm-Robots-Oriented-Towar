import torch
import numpy as np
from torch import Tensor, nn
import torch.nn.functional as F

class SpatialSoftmax(nn.Module):
    """
        该模块实现了 "Deep Spatial Autoencoders for Visuomotor Learning"（Finn 等人，https://arxiv.org/pdf/1509.06113）中描述的空间软参数最大值（Spatial Soft Argmax）操作，是对 robomimic 实现的一个简化移植版本。

        从整体上看，该操作接收来自卷积网络或视觉Transformer（convnet/ViT）的二维特征图，并返回每个通道激活的“质心”，即图像空间中的关键点，供策略模块聚焦。

        示例：假设输入的特征图尺寸为 (512x10x12)，我们会生成一个归一化坐标的网格（10x12x2）：
        -----------------------------------------------------
        | (-1., -1.)   | (-0.82, -1.)   | ... | (1., -1.)   |
        | (-1., -0.78) | (-0.82, -0.78) | ... | (1., -0.78) |
        | ...          | ...            | ... | ...         |
        | (-1., 1.)    | (-0.82, 1.)    | ... | (1., 1.)    |
        -----------------------------------------------------
        具体做法是：对每个通道的激活（512x120）执行softmax操作，然后与坐标网格（120x2）做点积，得到最大激活位置的期望值（即“质心”）（512x2）。

        上述示例将产生 512 个关键点（对应于512个输入通道）。我们也可以通过设置 `num_kp != None` 来控制关键点的数量，方式是先通过一个可学习的线性映射将原始特征图从 (in_channels, H, W) 映射到 (num_kp, H, W)。
    """

    def __init__(self, input_shape, num_kp=None):
        """
        Args:
            input_shape (list): (C, H, W) input feature map shape.
            num_kp (int): number of keypoints in output. If None, output will have the same number of channels as input.
        """
        super().__init__()

        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape

        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # 我们可以直接使用 torch.linspace，但它的行为似乎与 numpy 稍有不同，会导致预训练模型的 pc_success 稍有下降。
        # 比如 举个例子，假设特征图是 H = 3, W = 5，则生成的坐标网格：
        # （均匀分布	linspace 生成，保证空间坐标平滑）
            # 坐标网格 (Y朝下，X朝右)：
            # [(-1.00, -1.00), (-0.50, -1.00), (0.00, -1.00), (0.50, -1.00), (1.00, -1.00)]
            # [(-1.00,  0.00), (-0.50,  0.00), (0.00,  0.00), (0.50,  0.00), (1.00,  0.00)]
            # [(-1.00,  1.00), (-0.50,  1.00), (0.00,  1.00), (0.50,  1.00), (1.00,  1.00)]
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        # 注册为缓冲区，以便移动到正确的设备上。
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features: Tensor) -> Tensor:
        """
        Args:
            features: (B, C, H, W) input feature maps.
        Returns:
            (B, K, 2) image-space coordinates of keypoints.
        """
        if self.nets is not None:
            features = self.nets(features)

        # [B、K、H、W] -> [B*K、H*W]，其中 K 是关键点的数量
        features = features.reshape(-1, self._in_h * self._in_w)
        # 2d softmax 最大归一化
        attention = F.softmax(features, dim=-1)

        # [B * K, H * W] x [H * W, 2] -> [B * K, 2] 表示 x 维和 y 维的空间坐标平均值
        # 算加权平均（注意力加权坐标）
        expected_xy = attention @ self.pos_grid
        # 重塑为 [B、K、2]
        feature_keypoints = expected_xy.view(-1, self._out_c, 2)

        return feature_keypoints