import torchvision
import torch
from torch import Tensor, nn
from matplotlib import cm
import numpy as np
import cv2
from typing import Callable
from einops import rearrange
from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.common.policies.diffusion.core.SpatialSoftmax import SpatialSoftmax
from lerobot.common.policies.diffusion.vision.mamba_vision import mamba_vision_T2

class RgbEncoder(nn.Module):
    """将 RGB 图像编码为一维特征向量。

    包括首先对图像进行归一化和裁剪的功能。
    """

    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.use_mamba = config.use_mamba
        self.image_log_interval = config.train_images_log_interval
        self.num_samples = config.num_samples
        self.crop_shape = config.crop_shape

        # 解析输入分辨率（支持 observation.image* 与 observation.images*）
        image_keys = [k for k in config.input_shapes or {} if k.startswith("observation.image")]
        if not image_keys:
            image_keys = [k for k in config.input_shapes or {} if k.startswith("observation.images")]
        if not image_keys:
            raise ValueError("config.input_shapes 里没有 observation.image* / observation.images* 键")
        first_key = image_keys[0]
        in_c, in_h, in_w = config.input_shapes[first_key]
        if config.crop_shape is not None:
            self.image_size = config.crop_shape
        else:
            self.image_size = (in_h, in_w)


        # 统一设备：优先读配置里的 device，否则用 cuda:0（可回退到 cpu）
        _cfg_device = getattr(config, "device", "cuda:0")
        if torch.cuda.is_available():
            self.device = torch.device(_cfg_device)
        else:
            self.device = torch.device("cpu")


        # 设置可选的预处理。
        if config.crop_shape is not None:
            self.do_crop = True
            # 始终使用中心裁剪进行评估
            self.center_crop = torchvision.transforms.CenterCrop(config.crop_shape)
            # TODO 训练时用的随机裁剪是什么意思，是不是有可能采集的边缘
            if config.crop_is_random:
                self.maybe_random_crop = torchvision.transforms.RandomCrop(config.crop_shape)
            else:
                self.maybe_random_crop = self.center_crop
        else:
            self.do_crop = False

        # 统一目标维度（与 ResNet+SpatialSoftmax 对齐）
        self.D_target = config.spatial_softmax_num_keypoints * 2

        if config.use_mamba:
            # === 只用 MambaVision 主干，无 Slot/Decoder ===
            # 是否加载 ImageNet 预训练：用新键 'imagenet_pretrained'（若配置里没有，默认 True）
            imagenet_pretrained = getattr(config, "imagenet_pretrained", True)
            self.backbone = mamba_vision_T2(pretrained=imagenet_pretrained).to(self.device)

            # 探测输出维度
            with torch.inference_mode():
                dummy = torch.zeros(1, in_c, *self.image_size, device=self.device)
                y = self.backbone.forward_features(dummy)   # [1, Dm] 或 [1, Dm, h, w]
                if y.ndim == 4:
                    y = y.mean(dim=(-2, -1))
                Dm = int(y.shape[-1])

            self.proj_to_target = nn.Linear(Dm, self.D_target) if Dm != self.D_target else nn.Identity()
            self.feature_dim = self.D_target
            self.decoder = None  # 保持接口干净
        else:
            # ============= ✅ ResNet + SpatialSoftmax 分支 =========
            # 图像主干：ResNet 特征提取
            # 截断掉后面的 FC 层、全局池化层，只保留卷积部分
            #
            # 通常输出 shape 为 [B, 512, H', W']，例如 [B, 512, 10, 10]
            backbone_model = getattr(torchvision.models, config.vision_backbone)(
                weights=config.pretrained_backbone_weights
            )

            # 注：假定 layer4 的特征地图是 children()[-3]
            # TODO(alexander-soare)： 使用更安全的替代方案。
            self.backbone = nn.Sequential(*(list(backbone_model.children())[:-2]))

            # 为了稳定小批量训练，部分模型会将 BatchNorm 替换成 GroupNorm
            # 如果加载了 pretrained 权重，不能替换（会破坏 scale） ！！！！！
            if config.use_group_norm:
                if config.pretrained_backbone_weights:
                    raise ValueError(
                        "You can't replace BatchNorm in a pretrained model without ruining the weights!"
                    )
                self.backbone = _replace_submodules(
                    root_module=self.backbone,
                    predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                    func=lambda x: nn.GroupNorm(num_groups=x.num_features // 16, num_channels=x.num_features),
                )

            # 干跑拿到特征图 shape
            self.backbone.to(self.device)  # 先在正常模式下移动到设备
            dummy_input = torch.zeros(size=(1, in_c, *self.image_size), device=self.device)
            with torch.inference_mode():    # 只把“干跑拿 shape”的 forward 包进来
                dummy_feature_map = self.backbone(dummy_input)
            feature_map_shape = tuple(dummy_feature_map.shape[1:])  # (C', h', w')

            # 原版头：SpatialSoftmax(k) -> flatten(2k) -> Linear(2k) + ReLU
            self.pool = SpatialSoftmax(feature_map_shape, num_kp=config.spatial_softmax_num_keypoints)
            self.out = nn.Linear(self.D_target, self.D_target)
            self.relu = nn.ReLU()
            self.feature_dim = self.D_target


    def forward(self, x: Tensor, cam_i: int = 0, step: int = 0) -> Tensor:
        """
        Args:
            x: (B, C, H, W) image tensor with pixel values in [0, 1].
        Returns:
            (B, D) image feature.
        """
        orig_x = x.clone()

        # ----- 预处理：裁剪+偏移 -----
        if self.do_crop:
            if self.training:
                x = self.maybe_random_crop(x)
                offset = (0, 0) if self.use_mamba else self.maybe_random_crop.get_last_crop_offset()
            else:
                x = self.center_crop(x)
                if self.use_mamba:
                    offset = (0, 0)
                else:
                    H, W = orig_x.shape[-2:]
                    Hc, Wc = self.crop_shape
                    offset = ((H - Hc) // 2, (W - Wc) // 2)
        else:
            offset = (0, 0)

        if x.device != self.device:
            x = x.to(self.device, non_blocking=True)

        # ----- MambaVision 路线 -----
        if self.use_mamba:
            y = self.backbone.forward_features(x)      # [B, Dm] 或 [B, Dm, h, w]
            if y.ndim == 4:
                y = y.mean(dim=(-2, -1))
            feat = self.proj_to_target(y)              # [B, D_target]

            return feat
        else:
            # ----- ResNet + SpatialSoftmax 路线（与原版对齐） -----
            feat_map = self.backbone(x)                 # [B, C', h', w']
            keypoints = self.pool(feat_map)             # [B, K, 2]
            y = torch.flatten(keypoints, start_dim=1)   # [B, 2K]
            y = self.relu(self.out(y))                  # [B, 2K]
            feat = y

            return feat

        
    @staticmethod
    def _seg_to_rgb(seg_mask):
        argmax = np.argmax(seg_mask, axis=0)
        cmap = cm.get_cmap('tab20')
        return (cmap(argmax / max(1, seg_mask.shape[0]-1))[:, :, :3] * 255).astype(np.uint8)



def _replace_submodules(
    root_module: nn.Module, predicate: Callable[[nn.Module], bool], func: Callable[[nn.Module], nn.Module]
) -> nn.Module:
    """
    Args:
        root_module: The module for which the submodules need to be replaced
        predicate: Takes a module as an argument and must return True if the that module is to be replaced
        func: Takes a module as an argument and returns a new module to replace it with
    Returns:
        The root module with its submodules replaced
    """
    if predicate(root_module):
        return func(root_module)

    replace_list = [k.split(".") for k, m in root_module.named_modules(remove_duplicate=True) if predicate(m)]
    for *parents, k in replace_list:
        parent_module = root_module
        if len(parents) > 0:
            parent_module = root_module.get_submodule(".".join(parents))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)
    # verify that all BN are replaced
    assert not any(predicate(m) for _, m in root_module.named_modules(remove_duplicate=True))
    return root_module