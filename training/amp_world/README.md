# Hiking 楼梯策略的世界模型微调

在本机原有的原生 MuJoCo 回放中，从作者发布的楼梯 MLP 出发，比较一次世界模型梯度更新对步态的影响。模拟器仍每 2 ms 执行 PD 控制，每 20 ms 调用策略。策略输入仍为 8 帧本体历史、原深度编码器的 128 维特征和速度指令。公开的重定向人体动作只参与判别器训练。

新的 `--agent world_amp` 会加载官方 SuperMimic 循环训练的策略。本文记录的早期四步实验可通过 `--agent world_amp_legacy` 重放。[新实验与上下楼结果](../official_supermimic/README.md)

## 直接观看

```bash
.venv/bin/python training/amp_world/play.py --agent world_amp_legacy --live
```

`--agent original` 为作者公布的 Actor。`--agent world_amp_legacy` 用任务奖励与 AMP 做一次更新。`--agent world_task` 用相同初始权重和世界模型，仅按任务回报做一次更新。三者都加载同一个原版深度编码器并先用相同的站立策略启动。加上 `--video` 可录制，各组默认写入本实验目录下各自的回放子目录。`results/comparison-15cm.mp4` 为同一速度、同一楼梯和模拟时钟下的三路同步录像。

## 训练与评分

1. `stair_rollout.py` 调用已有的 `replay.run`，记录真正输入到 Actor ONNX 的向量、实际执行的动作和控制步结束后的状态。通过 MuJoCo 子步读取接触力、接触时长、关节加速度、扭矩及本体速度。在原有六级方形楼梯上，按鞋版 G1 任务的两脚采样网格、边缘圆柱和足部高度扫描规则计算传感器读数。原生回放的碰撞模型、地形和终止逻辑与 Isaac 训练环境存在差异。在本实验训练和验证的 11 条采样轨迹上，原版躯干接触、倾角和高度终止条件均未触发。
2. `hiking_scores.py` 从本机 InstinctLab 加载 G1Rewards 的全部 26 项声明和原版 Torch 奖励函数。IsaacLab 提供的通用项取自随目录保存的上游源码。每项乘原权重和 0.02 秒。零侧向、零偏航、恒定向前的命令使部分奖励在本实验中恒为零。各项实际被触发的次数见 `results/audit.json`。
3. `experiment.py` 直接调用作者的 Discriminator、Wasabi 判别损失和优化步骤。发布的这套楼梯 MLP 部署包只有 Actor 和视觉网络。这里从随机初始化开始，用配套 50 Hz 人体参考文件和原生仿真的机器人轨迹训练判别器 120 个 minibatch。按关节名重排，按官方规则利用前向差分计算参考速度，以 10 帧的投影重力、相对关节角、关节速度和基座线／角速度打分。数据记录以楼梯策略启用为起点，起始历史用首帧补齐。判别器训练和判别验证均跳过填充窗口。
4. 可微世界模型拟合 4,032 个训练转移，另用独立两条带探索扰动的轨迹验证（896 个有效转移）。它预测下一步运动学、原视觉编码器的输出变化、AMP 观测变化和每个已加权的任务奖励。历史滚动、速度命令与上一动作的传递显式完成。仿真用原函数给训练标签，反传用模型对这些量的导数。对 26 项的逐步任务和，留出集 MAE 为 0.00896，始终预测训练集均值的 MAE 为 0.01111。
5. 在三条无探索噪声的初始策略轨迹上取 423 个四步窗口。前向按记录的真实轨迹对齐，每一步用相同 Actor 重新计算动作；梯度沿世界模型穿过后续观测、动作和奖励。带 AMP 的每步目标为 26 项任务奖励之和加 `0.25 × max(0, 1 − (D−1)²/4)`。末端价值用真实仿真折扣回报分别拟合任务与风格。消融分支同时移除即时风格奖励和末端风格价值。两支各做一次全 Actor 梯度更新，用训练观测把动作变化 RMS 校准到约 0.008。
6. `audit.py` 关闭末端价值单独验证即时风格奖励的反传，带权风格梯度范数 0.194，任务梯度范数 0.472。加入末端估值后，带 AMP 的总梯度范数达到 82.75，说明本次更新受短时域末端估值主导。两种导出的 ONNX 对各自 PyTorch Actor 的最大动作绝对误差均低于 0.000001。

## 仿真结果

每个条件只跑一次确定性 14 秒回放，前 1 秒站立，其余使用 0.5 m/s 前进命令。训练台阶高 13、15、16 cm；验证用 14、15.5 cm；最终评估用 12、15、17 cm。各组共同使用同一个冻结的评估判别器。全程任务分仅含 26 项任务奖励，楼梯段风格分取骨盆在首级前 0.2 m 至顶级起点后 0.35 m 的控制步均值。

| 台阶 | 策略 | 双足同时到顶时间（s） | 楼梯段风格分 | 全程任务分 | 末端横移（m） |
|---|---|---:|---:|---:|---:|
| 12 cm | 原版 | 6.60 | 0.6170 | 87.14 | 0.017 |
| 12 cm | 世界模型＋AMP | 6.78 | 0.6402 | 81.19 | 2.327 |
| 12 cm | 世界模型仅任务 | 6.70 | 0.6260 | 81.38 | 2.246 |
| 15 cm | 原版 | 6.52 | 0.6070 | 87.16 | 0.006 |
| 15 cm | 世界模型＋AMP | 6.82 | 0.6187 | 85.94 | 1.833 |
| 15 cm | 世界模型仅任务 | 6.82 | 0.6196 | 85.08 | 1.797 |
| 17 cm | 原版 | 6.50 | 0.6035 | 87.18 | 0.084 |
| 17 cm | 世界模型＋AMP | 6.78 | 0.6095 | 82.32 | 2.714 |
| 17 cm | 世界模型仅任务 | 6.80 | 0.6104 | 80.77 | 2.695 |

三组在三种高度都抵达过顶部。17 cm 仅任务组在 14 秒末触发回放跌倒判据。12 cm 和 17 cm 两个微调策略的末端骨盆横坐标均超出台面半宽 1.8 m；15 cm 带 AMP 组末端横移也略超出台面半宽。因此到顶时间、在台面保持直行及跌倒应分别查看。15 cm 台阶的带 AMP 微调楼梯段接触足滑动速度和为 0.077 m/s，原版为 0.075 m/s。分数与接触统计见 `results/results.json`。

原版和两个微调分支都继承了原策略的步态。此次结果能验证速度输入下风格梯度是否抵达 Actor，无法测量从随机策略学出步态的能力。此次使用本机固定前向命令和固定楼梯，未复现论文全套目标点生成、地形课程、域随机化或并行 PPO 训练，也未试验下楼。

## 在本机重跑

回放使用仓库根目录的虚拟环境。训练和审计使用同一环境，先按仓库首页安装训练依赖。已保存本次采集的小样本，可直接跳到第二条 Python 命令。

```bash
cd training/amp_world
PY=../../.venv/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PY" collect.py my_samples
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PY" experiment.py samples my_results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PY" audit.py samples my_results
```

使用重新采集的数据时，将后两行的 `samples` 换成 `my_samples`。作者的 MLP 与运动文件来自 `data&model`。InstinctLab 奖励源码默认从仓库内的 `third_party/InstinctLab` 读取，也可用 `HIKING_INSTINCTLAB` 指定位置。训练所用的官方 instinct_rl 包、IsaacLab 通用奖励源文件及其许可证随本目录保存。

[InstinctLab 楼梯奖励配置](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/config/parkour_env_cfg.py#L654) · [G1 的判别器训练配置](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/instinctlab/tasks/parkour/config/g1/agents/instinct_rl_amp_cfg.py#L43) · [官方 Wasabi 代码](https://github.com/project-instinct/instinct_rl/blob/574c8d50cdd16618cf8f4e0df553f84759c1d837/instinct_rl/algorithms/wasabi.py) · [IsaacLab 通用奖励](https://github.com/isaac-sim/IsaacLab/blob/f73c331738/source/isaaclab/isaaclab/envs/mdp/rewards.py)
