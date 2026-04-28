# Repository Overview

这个单臂机器人仓库可以粗分成四层：

## 1. 使用入口

`scripts/` 里的文件是最常直接运行的入口：

- `control_robot.py`: 机器人控制、数据采集、回放
- `control_robot_tactile.py`: 带触觉版本的控制入口
- `train_single.py`: 单卡训练
- `train_multi.py`: 多卡训练
- `eval.py`: 模型评估
- `visualize_dataset*.py`: 数据可视化

## 2. 配置层

`configs/` 里放的是 Hydra / YAML 配置：

- `configs/robot/`: 机器人硬件配置
- `configs/env/`: 环境配置
- `configs/policy/`: 策略配置

## 3. 核心实现

`common/` 是项目主体：

- `datasets/`: 数据集格式、统计、视频编码、上传转换
- `envs/`: 环境实例化与工具函数
- `policies/`: 各类策略模型实现
- `robot_devices/`: 机器人本体、相机、触觉、夹爪、驱动
- `utils/`: 通用基础工具

## 4. 模板与文档

- `templates/`: 可视化 HTML 模板
- `docs/`: 人类可读说明文档

## 适合继续整理的方向

目前已经做过一轮适合公开分享的整理。后续如果准备长期维护，比较值得继续做的是：

1. 补许可证与项目来源说明
2. 为真实硬件配置提供脱敏示例
3. 给训练与采集流程补最小测试
4. 把硬件相关的私有配置与通用代码进一步拆开
