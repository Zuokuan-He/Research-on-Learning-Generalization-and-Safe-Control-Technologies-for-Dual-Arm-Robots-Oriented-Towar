
## 目录结构

```text
.
├── __init__.py                     # Python 包入口
├── __version__.py                  # 版本信息
├── common/                         # 核心库代码
│   ├── datasets/                   # 数据集读写、转换、统计、视频处理
│   ├── envs/                       # 环境构建
│   ├── policies/                   # 策略模型（ACT / Diffusion / TDMPC / VQBeT）
│   ├── robot_devices/              # 机器人、相机、夹爪、触觉等硬件接口
│   └── utils/                      # 通用工具
├── configs/                        # 机器人 / 环境 / 策略配置
├── docs/                           # 项目说明文档
├── scripts/                        # 训练、控制、评估、可视化入口脚本
└── templates/                      # HTML 模板
```

## 常用入口

- 机器人控制与数据采集: `scripts/control_robot.py`
- 带触觉版本控制脚本: `scripts/control_robot_tactile.py`
- 单卡训练: `scripts/train_single.py`
- 多卡训练: `scripts/train_multi.py`
- 策略评估: `scripts/eval.py`
- 数据集可视化: `scripts/visualize_dataset.py`
- HTML 可视化: `scripts/visualize_dataset_html.py`

## 运行前准备

通常需要先设置：

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
```

```bash
python -m scripts.control_robot teleoperate --robot-path configs/robot/gello_ur5.yaml
```

## 文档

- 中文数据采集说明见 [docs/data_collection_guide_zh.md](docs/data_collection_guide_zh.md)



## 依赖安装

核心依赖见 [requirements.txt](requirements.txt)。

如果需要真实机器人、相机或额外研究组件，可按需再安装：

- [requirements-hardware.txt](requirements-hardware.txt)
- [requirements-optional.txt](requirements-optional.txt)

建议先安装 PyTorch，再安装其余依赖：

```bash
pip install torch torchvision
pip install -r requirements.txt
```
