#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SAM2.1 批量生成伪 mask（原分辨率、多相机自动检测、可选稳定 ID、面积过滤、预览图）

使用示例：

python /home/xh/lerobot/lerobot/common/datasets/sam2_gen_masks.py \
  --dataset mutil_Fangkuai/MutilC_60 \
  --ckpt sam2.1_hiera_small.pt \
  --cfg sam2.1_hiera_s.yaml \
  --slot-num 6 \
  --seed-mode auto \
  --stable-id \
  --min-area-ratio 0.003 \
  --save-preview \
  --vos-optimized

参数解释见 argparse 定义处。注意：
- 不再在生成阶段缩放，直接按视频原分辨率导出 PNG（0/255）。
- 自动从 dataset_root/videos/ 下检测相机列表（observation.images.<cam>_episode_*.mp4）。
- --ckpt/--cfg/--dataset 支持：绝对路径；或仅文件名/子目录，脚本会拼接默认前缀。
"""

import os, re, glob, json, math
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

# SAM-2 imports（确保你已安装 sam2 项目）
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor

# -------------------------
# 路径解析（支持相对/绝对；相对时拼默认前缀）
# -------------------------
def _xp(p: str) -> str:
    return os.path.expanduser(p)

def resolve_dataset_root(dataset_arg: str) -> str:
    """
    数据集根目录规则：
    - 若传入绝对路径：直接使用；
    - 若传入相对路径：拼到固定根 ~/lerobot/data/ 后。
      例如 --dataset mutil_Fangkuai/MutilC_60
      → ~/lerobot/data/mutil_Fangkuai/MutilC_60
    """
    if os.path.isabs(dataset_arg):
        return _xp(dataset_arg)
    return _xp(os.path.join("~/lerobot/data", dataset_arg))


def resolve_ckpt(ckpt_arg: str) -> str:
    if os.path.isabs(ckpt_arg):
        return _xp(ckpt_arg)
    return _xp(os.path.join("~/lerobot/sam2/checkpoints", ckpt_arg))

def resolve_cfg(cfg_arg: str) -> str:
    """
    返回 Hydra 可识别的“包内相对路径”：
    - 如果用户传了绝对路径（/home/.../sam2/sam2/configs/sam2.1/xxx.yaml），
      自动裁剪成 'configs/sam2.1/xxx.yaml'；
    - 如果用户只传文件名（sam2.1_hiera_s.yaml），
      自动补成 'configs/sam2.1/<文件名>'；
    - 如果用户自己传了 'configs/...'，原样返回。
    """
    cfg_arg = os.path.expanduser(cfg_arg)
    # 情况1：已经是包内相对路径
    if cfg_arg.startswith("configs/"):
        return cfg_arg
    # 情况2：绝对路径，裁剪出 'configs/...' 子串
    if os.path.isabs(cfg_arg):
        marker = os.sep + "configs" + os.sep
        if marker in cfg_arg:
            return "configs" + cfg_arg.split(marker, 1)[1]
        # 找不到 'configs/'，那就走默认前缀
    # 情况3：只给了文件名
    return os.path.join("configs", "sam2.1", os.path.basename(cfg_arg))


# -------------------------
# 工具函数
# -------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def to_uint8_mask(x: np.ndarray) -> np.ndarray:
    # 将 bool/0-1 float/uint8 统一成 0/255 uint8
    if x.dtype != np.uint8:
        x = (x > 0.5).astype(np.uint8) * 255
    return x

def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union + 1e-9)

def detect_cameras(videos_dir: str):
    """
    在 videos_dir 下扫描 observation.images.<cam>_episode_*.mp4
    返回相机名列表（按文件数降序，稳定）
    """
    cams_count = defaultdict(int)
    pat = re.compile(r"^observation\.images\.(?P<cam>[a-zA-Z0-9_]+)_episode_\d+\.mp4$")
    if not os.path.isdir(videos_dir):
        raise RuntimeError(f"未找到目录：{videos_dir}")
    for name in os.listdir(videos_dir):
        m = pat.match(name)
        if m:
            cams_count[m.group("cam")] += 1
    cams = sorted(cams_count.keys(), key=lambda c: -cams_count[c])
    if len(cams) == 0:
        raise RuntimeError(f"在 {videos_dir} 下未发现 observation.images.<cam>_episode_*.mp4")
    print(f"[Detect] cameras: {cams}  counts={dict(cams_count)}")
    return cams

def can_decode_video(video_path: str) -> bool:
    """优先用 decord 快速探测（SAM2 下游也用它），失败再回退 OpenCV。"""
    try:
        import decord
        decord.bridge.set_bridge("torch")
        vr = decord.VideoReader(video_path)
        _ = vr[0]  # 读第一帧
        return True
    except Exception:
        pass
    try:
        cap = cv2.VideoCapture(video_path)
        ok, _ = cap.read()
        cap.release()
        return bool(ok)
    except Exception:
        return False

def ensure_decodable_h264(video_path: str, transcode_dir: str, crf: int = 20, preset: str = "veryfast") -> str:
    """
    若当前视频不可解码（比如 AV1），用 ffmpeg 临时转成 H.264，
    返回可解码的视频路径（原视频或转码后路径）。
    """
    os.makedirs(transcode_dir, exist_ok=True)
    if can_decode_video(video_path):
        return video_path

    stem = Path(video_path).stem  # observation.images.xxx_episode_000000
    out_path = os.path.join(transcode_dir, f"{stem}_h264.mp4")
    if os.path.exists(out_path) and can_decode_video(out_path):
        return out_path

    import subprocess
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", preset,
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        out_path,
    ]
    print(f"[ffmpeg] transcode -> {out_path}")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        print(proc.stderr.decode("utf-8", errors="ignore")[-1000:])
        raise RuntimeError(f"ffmpeg transcode failed for {video_path}")
    if not can_decode_video(out_path):
        raise RuntimeError(f"transcoded file still not decodable: {out_path}")
    return out_path


def get_first_frame(video_path: str, bgr=True) -> np.ndarray:
    """
    多后端读取首帧：
      1) OpenCV
      2) torchvision.io.read_video
      3) imageio.v3
      4) ffmpeg 子进程（pipe出第一帧PNG）
    """
    # Try 1: OpenCV
    try:
        cap = cv2.VideoCapture(video_path)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            return frame if bgr else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception:
        pass

    # Try 2: torchvision.io
    try:
        import torchvision.io as tvio
        frames, _, _ = tvio.read_video(video_path, pts_unit="sec")
        if frames is not None and frames.shape[0] > 0:
            f0 = frames[0].numpy()  # HWC, RGB
            return cv2.cvtColor(f0, cv2.COLOR_RGB2BGR) if bgr else f0
    except Exception:
        pass

    # Try 3: imageio.v3
    try:
        import imageio.v3 as iio
        f0 = iio.imread(video_path, index=0)  # HWC, RGB
        if f0 is not None:
            return cv2.cvtColor(f0, cv2.COLOR_RGB2BGR) if bgr else f0
    except Exception:
        pass

    # Try 4: ffmpeg pipe -> PNG
    try:
        import subprocess, numpy as np
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-i", video_path,
            "-frames:v", "1",
            "-f", "image2pipe", "-vcodec", "png", "pipe:1",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode == 0 and len(proc.stdout) > 0:
            img_arr = np.frombuffer(proc.stdout, dtype=np.uint8)
            frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)  # BGR
            if frame is not None:
                return frame if bgr else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception:
        pass

    raise RuntimeError(f"Cannot read first frame via OpenCV/torchvision/imageio/ffmpeg: {video_path}")


def can_decode_video(video_path: str) -> bool:
    """尝试快速探测能否读取几帧（OpenCV）。失败则认为当前后端不可解。"""
    try:
        cap = cv2.VideoCapture(video_path)
        ok, _ = cap.read()
        cap.release()
        return bool(ok)
    except Exception:
        return False

def ensure_decodable_h264(video_path: str, transcode_dir: str, crf: int = 20, preset: str = "veryfast") -> str:
    """
    若当前视频无法解码，则用 ffmpeg 临时转码为 H.264，返回可解码的视频路径。
    不修改分辨率/帧率；音频直接copy；输出放在 transcode_dir 下，命名与源一致。
    需系统可调用 ffmpeg。
    """
    os.makedirs(transcode_dir, exist_ok=True)
    if can_decode_video(video_path):
        return video_path  # 已可解，直接用

    # 构造输出路径
    stem = Path(video_path).stem  # observation.images.xxx_episode_000000
    out_path = os.path.join(transcode_dir, f"{stem}_h264.mp4")
    if os.path.exists(out_path) and can_decode_video(out_path):
        return out_path  # 之前转过且可解

    import subprocess, shlex
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", preset,
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        out_path,
    ]
    print(f"[ffmpeg] transcode -> {out_path}")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        # 打印一点错误信息帮助定位
        print(proc.stderr.decode("utf-8", errors="ignore")[-1000:])
        raise RuntimeError(f"ffmpeg transcode failed for {video_path}")
    if not can_decode_video(out_path):
        raise RuntimeError(f"transcoded file still not decodable: {out_path}")
    return out_path




def pick_topk_regions_by_area(masks_bool: np.ndarray, k: int, min_area_px: int = 0):
    """
    masks_bool: [M,H,W] or [H,W] -> 选面积 Top-K；不足 K 则补零；过滤 < min_area_px 的候选
    """
    if masks_bool.ndim == 2:
        masks_bool = masks_bool[None, ...]
    # 过滤小面积
    filtered = []
    for m in masks_bool:
        if m.sum() >= min_area_px:
            filtered.append(m)
    if len(filtered) == 0:
        filtered = [np.zeros_like(masks_bool[0], dtype=bool)]
    arr = np.stack(filtered, 0)
    areas = arr.reshape(arr.shape[0], -1).sum(1)
    order = np.argsort(-areas)
    chosen = arr[order[:k]]
    if chosen.shape[0] < k:
        pad = np.zeros((k - chosen.shape[0],) + arr.shape[1:], dtype=bool)
        chosen = np.concatenate([chosen, pad], 0)
    return chosen  # [K,H,W] bool

def draw_contours_on(image_bgr: np.ndarray, masks_bool_list, color=(0,255,0)) -> np.ndarray:
    out = image_bgr.copy()
    for mb in masks_bool_list:
        cnts,_ = cv2.findContours((mb.astype(np.uint8)*255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 2)
    return out

# -------------------------
# 首帧种子生成（auto / box）
# -------------------------
def auto_seed_masks(image_rgb: np.ndarray, img_predictor: SAM2ImagePredictor,
                    k: int, center_ratio: float, min_area_ratio: float) -> np.ndarray:
    """
    在首帧用中心点弱提示，取中心窗口内面积 Top-K 的候选；返回 [K,H,W] bool
    """
    img_predictor.set_image(image_rgb)
    H, W = image_rgb.shape[:2]
    # 中心窗口
    cx0, cy0 = int((1-center_ratio)/2*W), int((1-center_ratio)/2*H)
    cx1, cy1 = int((1+center_ratio)/2*W), int((1+center_ratio)/2*H)

    # 单点弱提示（中心）
    points = np.array([[W//2, H//2]], dtype=np.float32)
    labels = np.array([1], dtype=np.int32)
    masks, _, _ = img_predictor.predict(point_coords=points, point_labels=labels, multimask_output=True)

    # 过滤中心窗口
    picked = []
    for m in masks:
        mb = (m > 0.5)
        if mb[cy0:cy1, cx0:cx1].sum() > 50:
            picked.append(mb)
    if len(picked) == 0:
        picked = [(m > 0.5) for m in masks]  # 退化：不过滤中心

    # 面积下限（像素）
    min_area_px = int(min_area_ratio * H * W)
    return pick_topk_regions_by_area(np.stack(picked, 0), k, min_area_px=min_area_px)

def default_center_box(image_rgb: np.ndarray, ratio=0.5):
    H, W = image_rgb.shape[:2]
    bw, bh = int(W*ratio), int(H*ratio)
    return [ (W-bw)//2, (H-bh)//2, (W+bw)//2, (H+bh)//2 ]

# -------------------------
# 稳定 ID：按帧间贪心 IoU 匹配
# prev: [N,H,W] bool   curr_pairs: [(obj_id, [H,W] bool), ...]
# 返回当前帧稳定后的 [N,H,W]，不足补零
# -------------------------
def greedy_match_by_iou(prev_masks: np.ndarray, curr_pairs, N: int) -> np.ndarray:
    H, W = prev_masks.shape[1], prev_masks.shape[2]
    curr_masks = [m for (_, m) in curr_pairs]
    if len(curr_masks) == 0:
        return np.zeros((N, H, W), dtype=bool)
    # 构造 IoU 矩阵 [N_prev, N_curr]
    iou_mat = np.zeros((N, len(curr_masks)), dtype=np.float32)
    for i in range(N):
        for j, m in enumerate(curr_masks):
            iou_mat[i, j] = iou(prev_masks[i], m)
    # 贪心：每次取全局最大 IoU，分配并屏蔽对应行列
    assigned = [-1] * N
    used_cols = set()
    for _ in range(min(N, len(curr_masks))):
        i, j = divmod(iou_mat.argmax(), iou_mat.shape[1])
        if iou_mat[i, j] <= 0:  # 没有有意义的匹配
            break
        if assigned[i] == -1 and j not in used_cols:
            assigned[i] = j
            used_cols.add(j)
        iou_mat[i, :] = -1
        iou_mat[:, j] = -1
    # 生成稳定顺序
    out = []
    for i in range(N):
        if assigned[i] == -1:
            out.append(np.zeros((H, W), dtype=bool))
        else:
            out.append(curr_masks[assigned[i]])
    return np.stack(out, 0)  # [N,H,W]

# -------------------------
# 单视频处理主流程
# -------------------------
def process_one_video(
    video_path: str,
    out_dir: str,
    ckpt: str,
    cfg: str,
    slot_num: int,
    seed_mode: str = "auto",
    center_ratio: float = 0.6,
    min_area_ratio: float = 0.0,
    stable_id: bool = False,
    vos_optimized: bool = True,
    device: str = "cuda",
    save_preview: bool = False,
    max_frames: int | None = None,
):
    ensure_dir(out_dir)

    # (A) 首帧 image predictor（用于种子）
    model_img = build_sam2(cfg, ckpt, device=device)
    img_predictor = SAM2ImagePredictor(model_img)

    # (B) 视频 predictor
    video_predictor = build_sam2_video_predictor(
        cfg, ckpt, device=device, vos_optimized=vos_optimized
    )

    # 若不可解码（如 AV1），先临时转成 H.264；转码文件放到 masks/<cam>/_transcoded_tmp/
    trans_dir = os.path.join(Path(out_dir).parent, "_transcoded_tmp")
    video_path_dec = ensure_decodable_h264(video_path, transcode_dir=trans_dir, crf=20, preset="veryfast")


    # 1) 首帧 + 种子
    first_bgr = get_first_frame(video_path_dec, bgr=True)
    first_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    H, W = first_rgb.shape[:2]

    if seed_mode == "auto":
        # 取 min(slot_num, 4) 个初始对象（通常夹爪+工件够用）
        seed_masks = auto_seed_masks(
            first_rgb, img_predictor,
            k=min(slot_num, 4),
            center_ratio=center_ratio,
            min_area_ratio=min_area_ratio,
        )  # [K,H,W] bool
        seed_masks_u8 = (seed_masks.astype(np.uint8) * 255)
    else:
        # 兜底 box（中心框）
        box = np.array(default_center_box(first_rgb, ratio=0.5), dtype=np.float32)
        seed_masks_u8 = None

    # 2) 初始化视频状态 + 喂种子
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        state = video_predictor.init_state(video_path_dec)

        if seed_mode == "auto":
            for obj_id, m in enumerate(seed_masks_u8[:slot_num]):
                video_predictor.add_new_mask(state, frame_idx=0, obj_id=int(obj_id), mask=m)
        else:
            video_predictor.add_new_points_or_box(state, frame_idx=0, obj_id=0, box=box)

        # 3) 传播
        frame_buf = {}  # {fi: [(obj_id, mask_bool), ...]}
        for iter_idx, (frame_idx, obj_ids, masks) in enumerate(video_predictor.propagate_in_video(state)):
            if max_frames is not None and iter_idx >= max_frames:
                break
            # 将 masks 统一成 numpy.bool_ 的 [K,H,W]
            if torch.is_tensor(masks):
                mb = (masks > 0.5).detach().cpu().numpy()   # [K,H,W] bool
            else:
                # numpy 数组的情况
                mb = (masks > 0.5) if masks.dtype != bool else masks

            pairs = []
            # obj_ids 有可能是 list[int] 或 Tensor
            if torch.is_tensor(obj_ids):
                obj_ids_np = obj_ids.detach().cpu().numpy().tolist()
            else:
                obj_ids_np = [int(x) for x in obj_ids]

            for oid, mm in zip(obj_ids_np, mb):
                # 这里的 mm 已经是 numpy.bool_ 的 [H,W]
                if min_area_ratio > 0.0 and mm.sum() < int(min_area_ratio * H * W):
                    continue
                pairs.append((int(oid), mm.astype(bool)))  # 冗余 astype(bool) 也 OK
            frame_buf[int(frame_idx)] = pairs


    if len(frame_buf) == 0:
        raise RuntimeError(f"No masks produced for {video_path_dec}")

    # 4) 导出（按 slot_num 对齐；可选稳定ID）
    max_f = max(frame_buf.keys())
    prev_stable = None

    for fi in range(max_f + 1):
        pairs = frame_buf.get(fi, [])

        # 默认策略：按面积排序→截断/补零
        if not stable_id or prev_stable is None:
            pairs_sorted = sorted(pairs, key=lambda x: x[1].sum(), reverse=True)
            canv = []
            for k in range(slot_num):
                if k < len(pairs_sorted):
                    canv.append(pairs_sorted[k][1])
                else:
                    canv.append(np.zeros((H, W), dtype=bool))
            stable = np.stack(canv, 0)  # [N,H,W]
        else:
            # 稳定ID：基于上一帧做贪心 IoU 匹配
            stable = greedy_match_by_iou(prev_stable, pairs, slot_num)

        # 保存 PNG（原分辨率）
        ep_dir = Path(out_dir)
        ensure_dir(ep_dir)
        for si in range(slot_num):
            out_path = ep_dir / f"frame_{fi:06d}_slot_{si:02d}.png"
            cv2.imwrite(str(out_path), to_uint8_mask(stable[si]))

        prev_stable = stable

    # 5) 可选预览图（首/中/末三帧叠加）
    if save_preview:
        first = 0
        mid = max_f // 2
        last = max_f
        def load_masks(idx):
            ms = []
            for si in range(slot_num):
                p = Path(out_dir)/f"frame_{idx:06d}_slot_{si:02d}.png"
                im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if im is None: 
                    ms.append(np.zeros((H,W), dtype=bool))
                else:
                    ms.append(im > 127)
            return ms
        # 读原视频帧可视化
        cap = cv2.VideoCapture(video_path_dec)
        frames = {}
        for target in [first, mid, last]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, f = cap.read()
            frames[target] = f if ok else first_bgr
        cap.release()

        img_first = draw_contours_on(frames[first], load_masks(first), (0,255,0))
        img_mid   = draw_contours_on(frames[mid],   load_masks(mid),   (255,0,0))
        img_last  = draw_contours_on(frames[last],  load_masks(last),  (0,0,255))
        preview = np.concatenate([img_first, img_mid, img_last], axis=1)
        cv2.imwrite(str(Path(out_dir)/"_preview_triptych.png"), preview)

# -------------------------
# 主入口
# -------------------------
def main():
    ap = argparse.ArgumentParser(description="SAM-2.1 批量生成伪mask（原分辨率，多相机自动）")
    # 必要参数（仅 3 个）
    ap.add_argument("--dataset", type=str, required=True,
                    help="数据集名或绝对路径。相对时会拼 ~/lerobot/data/mutil_Fangkuai/<dataset>")
    ap.add_argument("--ckpt", type=str, required=True,
                    help="权重文件名或绝对路径。相对时拼 ~/lerobot/sam2/checkpoints/<ckpt>")
    ap.add_argument("--cfg", type=str, required=True,
                    help="yaml 文件名或绝对路径。相对时拼 ~/lerobot/sam2/sam2/configs/sam2.1/<cfg>")

    # 常用参数
    ap.add_argument("--slot-num", type=int, default=6, help="每帧导出 slot 数，需与训练一致")
    ap.add_argument("--cameras", type=str, default="auto",
                    help="相机名列表 'right,head'；默认为 auto 从 videos/ 自动检测")
    ap.add_argument("--seed-mode", type=str, choices=["auto","box"], default="auto")
    ap.add_argument("--center-ratio", type=float, default=0.6,
                    help="auto 模式下中心窗口比例（0~1）")
    ap.add_argument("--min-area-ratio", type=float, default=0.0,
                    help="过滤小面积候选（相对整帧面积），如 0.003")
    ap.add_argument("--stable-id", action="store_true", help="启用基于 IoU 的跨帧稳定ID")
    ap.add_argument("--vos-optimized", action="store_true", help="启用视频传播加速（torch.compile）")
    ap.add_argument("--save-preview", action="store_true", help="保存首/中/末三帧叠加预览图")
    ap.add_argument("--episodes", type=str, default="",
                    help="仅处理部分 episode，格式如 '0,1,5-9'（闭区间）")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="每个视频最多处理前 N 帧（调试加速用）")
    args = ap.parse_args()

    dataset_root = resolve_dataset_root(args.dataset)
    ckpt = resolve_ckpt(args.ckpt)
    cfg  = resolve_cfg(args.cfg)

    videos_dir = os.path.join(dataset_root, "videos")
    if args.cameras.strip().lower() == "auto":
        cameras = detect_cameras(videos_dir)
    else:
        cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
        print(f"[Run] cameras (manual): {cameras}")

    # 解析 episodes 子集
    wanted_eps = None
    if args.episodes.strip():
        wanted_eps = set()
        for token in args.episodes.split(","):
            token = token.strip()
            if "-" in token:
                a,b = token.split("-",1)
                wanted_eps.update(range(int(a), int(b)+1))
            else:
                wanted_eps.add(int(token))

    print(f"[Paths]\n  dataset_root = {dataset_root}\n  ckpt = {ckpt}\n  cfg  = {cfg}")

    for cam in cameras:
        pattern = os.path.join(videos_dir, f"observation.images.{cam}_episode_*.mp4")
        videos = sorted(glob.glob(pattern))
        if len(videos) == 0:
            print(f"[Warn] no videos for camera={cam}, skip.")
            continue

        for vp in videos:
            stem = Path(vp).stem  # observation.images.cam_episode_XXXXXX
            ep_str = stem.split("_episode_")[-1]
            ep_idx = int(ep_str)
            if wanted_eps is not None and ep_idx not in wanted_eps:
                continue

            out_dir = os.path.join(dataset_root, "masks", cam, f"episode_{ep_str}")
            print(f"[SAM2] cam={cam} episode={ep_idx} -> {out_dir}")
            process_one_video(
                video_path=vp,
                out_dir=out_dir,
                ckpt=ckpt,
                cfg=cfg,
                slot_num=args.slot_num,
                seed_mode=args.seed_mode,
                center_ratio=args.center_ratio,
                min_area_ratio=args.min_area_ratio,
                stable_id=args.stable_id,
                vos_optimized=args.vos_optimized,
                device="cuda" if torch.cuda.is_available() else "cpu",
                save_preview=args.save_preview,
                max_frames=args.max_frames,
            )

if __name__ == "__main__":
    main()
