1.用ur5示教器找到task合适的初始位姿
export PYTHONPATH=$(pwd):$PYTHONPATH

2.将示教器的6维关节角度直接抄入脚本gello_ur5.py 的     
  # ===== task初始位姿修改处 ========

3.运行指令
  python scripts/control_robot.py record \
    --fps 30 \
    --root data \
    --repo-id test_rice/test_rice \
    --num-episodes 100 \
    --warmup-time-s 10 \
    --episode-time-s 120 \
    --reset-time-s 10

    !!!!!! 请在10s内将遥操主臂抬至初始位置 !!!!!!
    
    注：repo-id 保存数据集的文件名
    
       num-episodes 采集的回合数
       warmup-time-s 预热时间（s）
       episode-time-s 回合时间（任务要在多少s内完成）

    #  监听方向键和 Esc：
        右键：提前终止当前 episode；
        左键：提前终止并重新采集该 episode；
        Esc：完全退出采集。
        回车：开始下一轮采集

遥操作指令
python scripts/control_robot.py teleoperate --robot-path configs/robot/gello_ur5.yaml 

可视化
python scripts/visualize_dataset_html.py --root data --repo-id Fenmo/ceshi_194

检测摄像头index----查找好头部（head） 和 全局（right）对应的编号填入gello_ur5.yaml文件的camera_index处
python common/robot_devices/cameras/opencv.py --fps 30 --record-time-s 3
python -m common.robot_devices.cameras.opencv --fps 30 --record-time-s 3



conda activate robot
cd 单臂项目目录

- 在机器人上运行预训练策略
python scripts/control_robot.py record \
  --robot-path configs/robot/gello_ur5.yaml \
  --fps 30 \
  --root data \
  --repo-id test/ceshi \
  --tags tutorial eval \
  --warmup-time-s 10 \
  --episode-time-s 20 \
  --reset-time-s 20 \
  --num-episodes 50 \
  -p outputs/train/Scoop/mamba_pertrain/checkpoints/last/pretrained_model

  2500 有夹取动作但不准


python common/datasets/generate_pseudo_masks_with_sam.py \
  --data_root data/mutil_Fangkuai/singleC_60 \
  --checkpoint common/datasets/motrv2_dancetrack.pth \
  --slot_num 5 \
  --visualize
