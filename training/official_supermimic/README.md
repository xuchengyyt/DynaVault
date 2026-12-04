# Hiking 感知策略接入 SuperMimic 官方训练循环

楼梯任务沿用 Hiking 的本体历史、深度相机、深度编码器、29 维关节目标与 PD、26 项任务奖励和 AMP。Actor 从作者发布的 Hiking 楼梯 MLP 初始化。可微动力学权重用本机 MuJoCo 楼梯轨迹重新拟合。官方源代码来自本机 HybridRobotics/supermimic 提交 `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`。

## 回放

```bash
.venv/bin/python training/amp_world/play.py --agent world_amp --live
```

默认以 0.5 m/s 前进，经过六级上楼、1.2 m 平台和六级下楼，落地后继续走。窗口标题显示骨盆横移和躯干航向，右侧显示相机输入。用 `--seconds 60` 延长到一分钟。用 `--course up` 单独测试旧的上楼地形。用 `--no-straight` 关闭面向中线的反馈，观察相同权重在固定零偏航指令下的表现。`--agent world_amp_legacy` 加载此前的四步微调权重，该选项默认重放旧的上楼、零偏航模式。`--straight` 可给旧权重启用同样的反馈。

[默认 15 cm 上下楼录像](results/stairs-15cm.mp4)

## 训练接口

- `train.py` 的 `Runner` 继承 `SuperMimicRunner`，由原版 `run()` 执行采样、更新世界模型、更新 Actor/Critic 的循环。实际调用官方 `ReplayBuffer`、`WorldModelLearner` 和 `ActorCriticPolicyLearner`。本地适配的部分是 MuJoCo 楼梯采样、Hiking 策略和奖励接口、AMP 更新、检查点保存。训练全程在本机进行。
- `hiking_env.py` 的 `StairDynamics` 把预测躯干位置附近的 11 个地面高度传给官方 `Dynamics.forward`。官方 `GenCoordRepresentation` 预测速度增量，再积分出姿态和位置。网络有三层、每层 256 个隐藏单元，供这次 CPU 小实验使用。记录窗口为 8 帧，官方损失在每个窗口内核对 7 次连续状态预测。策略沿模型自身的 32 步预测闭环反传，末端使用官方 Critic 和 GAE。
- 原版的平地动作跟踪任务没有 Hiking 所用的视觉和全部接触传感器。一个单独的传感器网络用 MuJoCo 实测记录学习缺少的相机、足部、接触和执行器读数。模型推演时把预测的深度帧按原间隔组成八帧，再调用冻结的 Hiking 深度编码器。实际 MuJoCo 采样与部署使用原相机的真实射线读数。
- 在仿真中用实测传感器计算全部 26 项原版奖励。在模型推演中，用预测传感器和几何计算出的足缘穿透、足部测高调用同一套 26 个函数与原系数。AMP 分数来自原版判别器算法，系数为 0.25。使用先前在官方人体动作上拟合的判别器起点，每轮用新采机器人片段和人体参考继续更新判别器，策略更新时冻结它的权重。所有策略的评估共用一个固定判别器。
- 8 条有探索扰动的仿真轨迹提供 5,200 个初始行走控制步，另留一整条轨迹检验预测。之后 4 轮各用当轮的 Actor 回 MuJoCo 新采 650 步、更新传感器与判别器，再进行官方世界模型和策略更新。使用两条选模路线（13.5、15.5 cm）检查未摔倒、双脚落地、最大横移小于 0.2 m、最大航向绝对值小于 12°，从通过者中选原任务加风格回报最高的一轮，本次为第 4 轮。
- 传感器核对使用留出轨迹，同时给两套接口输入实测物理量，各项奖励的最大绝对差小于 0.000001。在同一轨迹的实测状态上改用预测传感器，每控制步的任务总分平均绝对误差为 0.00257。将实测动作在模型中连续推演 32 步，留出轨迹的躯干位置平均误差为 2.44 cm，关节角平均绝对误差 0.0323 rad。

[官方主循环](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L574) · [官方动力学网络](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/models.py#L46) · [Hiking 训练接口](train.py) · [传感器及奖励审计](results/sensor_audit.json)

## 直行与上下楼

旧脚本一直给偏航角速度 0。Hiking 原训练根据目标方位与当前朝向之差生成转速，楼梯配置系数为 2，偏航指令限于 ±1 rad/s。这里把目标点放在当前躯干前方世界 X 方向 1.5 m、楼梯中线 y=0 的位置，保留用户给定的前进速度和零侧向速度，训练与回放采用同一规律。仿真位姿仅用于生成这条速度指令。Actor 仍通过原有的三维速度接口、本体感觉和相机接收输入。在硬件上使用这种中线跟随需要可用的定位和相对航向。

15 cm 上下楼路线，0.5 m/s，持续 60 秒，每组从相同状态启动。下表为骨盆到世界直线 y=0 的全程最大距离。

| 权重 | 零偏航指令 | 中线航向反馈 |
|---|---:|---:|
| 此前的四步微调 | 24.558 m | 0.075 m |
| 本次官方循环微调 | 3.137 m | 0.067 m |

新权重加反馈时，60 秒末向前 35.94 m，最大航向绝对值 2.29°。新旧权重的起点不同，本次从 Hiking 公布的 Actor 起步；不能把两个权重在零偏航指令下的差距全部归于更新算法。反馈本身的效果可通过同一行比较。

| 台阶高度 | 双脚到顶 | 下楼后双脚落地 | 最大横移 | 摔倒 |
|---|---:|---:|---:|---|
| 12 cm | 6.74 s | 11.28 s | 0.083 m | 否 |
| 15 cm | 6.68 s | 11.24 s | 0.067 m | 否 |
| 17 cm | 6.68 s | 11.28 s | 0.047 m | 否 |

每项为一条确定性的 14 秒原生 MuJoCo 回放，具有真实的下行踏面与地面接触。与之前相同的 15 cm 纯上楼用例中，旧权重开环最大偏移 1.833 m，新权重加反馈为 0.058 m。完整记录也包含作者发布的原版 Actor 加同一反馈的对照。本次只验证固定阶高、宽度和单一前进指令的仿真效果。

[真实仿真评估与各奖励分项](results/evaluation.json) · [60 秒横移对照](results/straight_60s.json) · [各轮更新与预测误差](results/training.json)

## 从本机数据重跑

```bash
cd training/official_supermimic
PY=../../.venv/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PY" train.py samples my_run
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PY" evaluate.py my_run
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PY" check_sensors.py samples/valid-08.npz my_run/sensor_audit.json --checkpoint my_run/training_selected.pt
```

`samples` 保存本次初始采样和留出轨迹，每轮在线数据会在训练时重新生成。需要重新采集初始数据时，使用同一 Python 执行 `observations.py my_samples`，再把训练和审计的数据路径改成新目录。`results/hiking_actor.onnx` 是部署用的 Actor。`results/training_selected.pt` 保存同一轮的 Actor、Critic、AMP、动力学和预测传感器，`results/world_model_selected.pt` 是该轮动力学单独导出的权重。
