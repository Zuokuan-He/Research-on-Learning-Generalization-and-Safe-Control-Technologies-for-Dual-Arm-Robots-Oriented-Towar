import os
import torch
import argparse
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset
from lerobot.common.datasets.utils import calculate_episode_data_index
from lerobot.common.datasets.push_dataset_to_hub.aloha_hdf5_format import to_hf_dataset
from lerobot.common.datasets.compute_stats import compute_stats
import shutil

"""
    rebuild_lerobot_index.py
    ➜ 用来在删除/合并后，生成新的索引、保证训练、可视化都正常。

    python lerobot/scripts/rebuild_lerobot_index.py \
    --root data \
    --repo-id myf/act_Fangkuai \
    --fps 30 \
    --encoding av1

"""

def rebuild_index(root, repo_id, fps, encoding, video=True):
    local_dir = Path(root) / repo_id
    episodes_dir = local_dir / "episodes"
    videos_dir = local_dir / "videos"
    meta_data_dir = local_dir / "meta_data"
    train_dir = local_dir / "train"

    ep_files = sorted(list(episodes_dir.glob("episode_*.pth")), key=lambda p: int(p.stem.split('_')[-1]))
    print(f"✅ Found {len(ep_files)} episodes to rebuild index under {episodes_dir}")

    if len(ep_files) == 0:
        print("⚠ No episodes found. Exiting.")
        return

    ep_dicts = []
    for f in ep_files:
        ep_dicts.append(torch.load(f))

    # 自动处理 Tensor 或 list
    data_dict = {}
    for k in ep_dicts[0].keys():
        if isinstance(ep_dicts[0][k], torch.Tensor):
            data_dict[k] = torch.cat([d[k] for d in ep_dicts], dim=0)
        elif isinstance(ep_dicts[0][k], list):
            data_dict[k] = sum([d[k] for d in ep_dicts], [])
        else:
            raise TypeError(f"Unsupported type for key '{k}': {type(ep_dicts[0][k])}")

    total_frames = data_dict["frame_index"].shape[0]
    data_dict["index"] = torch.arange(0, total_frames, 1)

    # 转换为 huggingface dataset
    hf_dataset = to_hf_dataset(data_dict, video)
    episode_data_index = calculate_episode_data_index(hf_dataset)

    info = {
        "codebase_version": CODEBASE_VERSION,
        "fps": fps,
        "video": video,
        "encoding": encoding
    }

    # 构建 LeRobotDataset
    lerobot_dataset = LeRobotDataset.from_preloaded(
        repo_id=repo_id,
        hf_dataset=hf_dataset,
        episode_data_index=episode_data_index,
        info=info,
        videos_dir=videos_dir,
    )

    # 计算统计量
    print("⚙ Computing dataset statistics...")
    stats = compute_stats(lerobot_dataset)
    lerobot_dataset.stats = stats

    # 保存 train
    print("💾 Saving dataset to disk...")
    hf_dataset = hf_dataset.with_format(None)
    if train_dir.exists():
        print("🧹 Removing old train dir...")
        shutil.rmtree(train_dir)
    hf_dataset.save_to_disk(str(train_dir))

    # 保存 meta_data
    from lerobot.scripts.push_dataset_to_hub import save_meta_data
    save_meta_data(info, stats, episode_data_index, meta_data_dir)

    print("✅ Done. Dataset rebuilt successfully.")


"""
    你的真实 ffmpeg 参数	需要写的 --encoding    这个在lerobot/common/datasets/video_utils.py里面设置
    -vcodec libsvtav1	av1
    -vcodec libx264	h264
    -vcodec libvpx-vp9	vp9
"""
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="data", help="Root folder containing datasets.")
    parser.add_argument("--repo-id", type=str, required=True, help="Subfolder with the dataset.")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second.")
    parser.add_argument("--encoding", type=str, default="h264", help="Video encoding format (default: h264).")
    args = parser.parse_args()

    rebuild_index(args.root, args.repo_id, args.fps, args.encoding)
