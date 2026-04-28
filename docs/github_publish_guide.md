# GitHub Publish Guide

这个仓库已经初始化为 Git 仓库，并补好了适合公开分享的基础文件。

## 首次提交

在仓库根目录执行：

```bash
git add .
git commit -m "Initial open-source cleanup"
```

## 连接 GitHub 远程仓库

先在 GitHub 上创建一个空仓库，例如 `lerobot-ur5-project`，然后执行：

```bash
git remote add origin git@github.com:<your-name>/single-arm-robot-project.git
git branch -M main
git push -u origin main
```

如果你使用 HTTPS，也可以换成：

```bash
git remote add origin https://github.com/<your-name>/single-arm-robot-project.git
git branch -M main
git push -u origin main
```

## 上传前自检

建议在第一次 push 前确认：

1. `git status --ignored` 中没有误提交数据集、模型权重和本地缓存
2. 配置文件里没有真实内网 IP、账号、口令或绝对路径
3. `README.md` 中的项目名、用途和示例命令与你想公开分享的版本一致
4. 如果仓库基于上游项目修改，README 中最好补充来源说明，但避免写成“官方仓库镜像”这类容易误解的表述
