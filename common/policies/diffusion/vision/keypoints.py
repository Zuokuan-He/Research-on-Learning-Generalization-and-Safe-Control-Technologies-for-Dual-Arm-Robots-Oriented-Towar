import matplotlib
matplotlib.use('Agg')  # ✅ 使用非交互式后端，避免线程崩溃

import os
import matplotlib.pyplot as plt
import os, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

def visualize_keypoints_batch(images, keypoints, save_root, step, cam_i, offset=(0, 0), crop_shape=(84, 84),num_samples: int = 3):
    """
    在原图像上可视化关键点，支持裁剪后坐标反映射

    Args:
        images: 原图像张量 [B, C, H, W]
        keypoints: [-1, 1] 范围的关键点，shape: [B, N, 2]
        offset: tuple, 裁剪偏移量 (top, left)，用于反映射关键点
        crop_shape: 裁剪后的尺寸，默认 84x84
    """
    B, C, H_orig, W_orig = images.shape
    top, left = offset

    # ✅ 兜底：未裁剪时用原图尺寸
    if crop_shape is None:
        Hc, Wc = H_orig, W_orig
    else:
        Hc, Wc = crop_shape


    kps_all = keypoints.detach().cpu().numpy()
    if np.max(np.abs(kps_all)) > 1.05:
        raise ValueError(
            f"keypoints expected in [-1,1], got range "
            f"[{kps_all.min():.2f}, {kps_all.max():.2f}]"
        )

    B, C, H_orig, W_orig = images.shape
    top, left = offset
    Hc, Wc   = crop_shape

    out_dir = f"{save_root}/train_step_{step}/cam_{cam_i}"
    os.makedirs(out_dir, exist_ok=True)

    n_save = min(num_samples, B)
    for i in range(n_save):
        img = images[i].permute(1, 2, 0).detach().cpu().numpy()
        kp = keypoints[i].detach().cpu().numpy()

        # [-1,1](裁剪域) → 裁剪像素 → 原图像素（x 用 Wc，y 用 Hc）
        kp_x = (kp[:, 0] + 1.0) * (Wc / 2.0) + left
        kp_y = (kp[:, 1] + 1.0) * (Hc / 2.0) + top
        kp_xy = np.stack([kp_x, kp_y], axis=1)
        kp_xy = np.clip(kp_xy, [0, 0], [W_orig - 1, H_orig - 1])

        fig, ax = plt.subplots()
        ax.imshow(np.clip(img, 0, 1))

        # ✅ 绿色裁剪框（可视化验证 offset/crop 是否正确）
        rect = Rectangle((left, top), Wc, Hc, linewidth=2, edgecolor='g', facecolor='none')
        ax.add_patch(rect)

        # 红点
        ax.scatter(kp_xy[:, 0], kp_xy[:, 1], c='r', s=20)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Sample {i}")
        plt.tight_layout()
        plt.savefig(f"{out_dir}/sample_{i}.png")
        plt.close()

def plot_episode_keypoints_summary(frames, save_path, t_values=None):

    N = len(frames)
    t_values = t_values if t_values is not None else list(range(N))

    fig, axs = plt.subplots(1, N, figsize=(N * 2, 2))

    for i, frame in enumerate(frames):
        print(f"[DEBUG] Saving to ")
        img = np.array(Image.open(frame["keypoints"]))
        axs[i].imshow(img)
        axs[i].axis('off')
        axs[i].set_title(f"t = {t_values[i]}", fontsize=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
