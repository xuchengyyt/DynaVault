# DynaVault · 踏界

DynaVault v1 在 MuJoCo 里让 Unitree G1 根据躯干深度相机和速度指令走上楼梯、穿过平台，再走下楼梯。它保留 Hiking in the Wild 的感知策略、AMP 步态判别器和 26 项任务奖励，用 SuperMimic 的可微世界模型更新控制策略。运行时只需要导出的策略和深度编码器。

## 多地形专家实验

在仓库目录运行 `./run.sh --circuit --live`，同一台 G1 会从平地上楼、经过平台再下楼，接着连续面对三种高度的跨栏、两种短杆和两种长顶。窗口右侧显示相机输入和赛道位置，窗口标题显示实际调用的专家。加 `--overview` 可固定全景，传 `--seed 97` 可换布局。[默认回放](training/multi_terrain/results/circuit/terrain.mp4) · [逐障碍实测](training/multi_terrain/results/circuit/metrics.json)

运行 `./run.sh --bars --live --overview` 可以在同一个 MuJoCo 视野里看多高度栏杆和 G1 连续跨栏。第 04 类正向跨越按低、中、高栏选择动作子专家。每根栏通过得 1 分，零接触通过另加 0.25 分。

多地形分支包含 12 个命名专家，首轮启用 6 个，覆盖平地、上下楼、矮栏和两种钻行。固定前进速度下可查看视觉门控切换、物理碰撞与逐场通过率。[训练、回放与评估](training/multi_terrain/README.md)

## 观看第一版

```bash
git clone https://github.com/xuchengyyt/DynaVault.git
cd DynaVault
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh --live
```

实时窗口左侧是机器人，右侧是深度相机和策略实际接收的深度图。运行 `./run.sh` 可在无窗口模式下生成统计，`./run.sh --video --output replays/v1` 可录制视频。已有兼容 Python 环境时可通过 `DYNAVAULT_PYTHON` 指定解释器。

## 第一版验证场景

默认前进指令为 0.5 m/s，路线包含六级 15 cm 台阶、一段平台和下行台阶。仿真根据机器人位姿和楼梯中线生成航向指令。一次 14 秒确定性回放中，双脚在 6.68 秒到达顶层，11.24 秒下楼落地，全程最大横移 6.74 cm。当前版本验证的是固定楼梯场景，移动障碍物避让仍是后续实验方向。[示例录像](training/official_supermimic/results/stairs-15cm.mp4) · [回放统计](training/official_supermimic/results/video-metrics.json)

在相同地形和航向反馈下对比原始 Hiking 权重，可运行 `./run.sh --agent original --course up-down --straight`。用 `./run.sh --no-straight` 可以单独看第一版策略关闭中线反馈后的横移。

## 代码与权重

| 路径 | 内容 |
|---|---|
| [replay.py](replay.py) | MuJoCo 地形、G1 执行器、深度相机、ONNX 推理和接触统计 |
| [training/amp_world/play.py](training/amp_world/play.py) | 回放入口，默认加载第一版 Actor，兼容原版及早期对照策略 |
| [training/official_supermimic](training/official_supermimic) | 接入官方训练循环的代码、离线与在线采样、评估和传感器核对 |
| [training/official_supermimic/results](training/official_supermimic/results) | 部署用 Actor、选中轮次的训练检查点、动力学权重、录像及评估 |
| [training/official_supermimic/samples](training/official_supermimic/samples) | 八条初始训练轨迹与一条留出轨迹 |
| [training/amp_world](training/amp_world) | AMP 和奖励适配、早期四步微调实验及对照权重 |

## 复跑训练

训练所用的 SuperMimic、mjlab、InstinctLab 奖励和 AMP 实现都随仓库提供，代码、权重及训练样本使用仓库内路径。用 Python 3.13 和 uv 在同一个虚拟环境中安装训练依赖。在仓库根目录执行：

```bash
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --project third_party/supermimic --frozen --no-dev
uv pip install --python .venv/bin/python -r requirements.txt onnx==1.20.1
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python training/official_supermimic/train.py training/official_supermimic/samples training/official_supermimic/my_run --rounds 1
```

在仓库根目录按训练说明运行采样、更新或评估命令。奖励代码随仓库提供，如需切换 InstinctLab 源码版本，可设置 `HIKING_INSTINCTLAB`。[训练说明与实验结果](training/official_supermimic/README.md)

## 上游来源

- Hiking in the Wild 项目组发布了原始站立和楼梯策略、深度编码器及人体运动参考。原始 ZIP 的 SHA-256 为 `bbba90bdb77bbab19e74cbe9f556ea0b9330ea9d125ad8271d431aa0e37a6609`。[作者发布包](https://drive.google.com/file/d/10tQylYHdKLVDVnmVHrygLB70neHnPdoF/view) · [原始说明](data%26model/README.md)
- 奖励配置和函数来自 InstinctLab，随附的四个源文件取自同一提交，按 CC BY-NC 4.0 提供。AMP 实现和 IsaacLab 通用奖励的许可证保存在对应目录内。[InstinctLab](https://github.com/project-instinct/InstinctLab/tree/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057) · [许可证](third_party/InstinctLab/LICENSE) · [instinct_rl](training/amp_world/upstream_rl/LICENSE) · [IsaacLab](training/amp_world/LICENSE-IsaacLab)
- 仓库内的 G1 关节顺序和腰部符号按 instinct_onboard 的 torso-root 配置核对。MuJoCo 模型和网格来自 mjlab_research。[关节配置](https://github.com/project-instinct/instinct_onboard/tree/b6965a4202d8dceaf163dd95edb7742ed5d65e38) · [G1 模型](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/xmls)
- 训练依赖随附固定提交的源码、项目元数据及上游许可证。[SuperMimic 源码版本](https://github.com/HybridRobotics/supermimic/tree/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) · [SuperMimic 许可证](third_party/supermimic/LICENSE) · [mjlab 许可证](third_party/mjlab_research/LICENSE)
