# DynaVault 多地形 MoE · 第一阶段

同一个前进速度指令下，视觉门控每 0.1 秒选一个专家。每个专家在冻结的 Hiking/SuperMimic v1 策略上输出 29 维关节动作修正，以 50 Hz 控制 G1，MuJoCo 用 500 Hz 解算接触。门控读取 Hiking 的深度嵌入、同一相机完整视野池化后的 6×8 深度和重力方向。回放保留 v1 基于仿真位姿的中线航向反馈。地形标签只供训练、统计和指定专家的对照使用。

| 专家编号 | 动作 | 本轮状态 |
|---|---|---|
| 01 / 02 / 03 | 平地行走、上楼、下楼 | 启用 |
| 04 | 抬脚跨矮栏 | 启用 |
| 05 / 06 | 侧身跨越、手撑翻越 | 尚待建立接触任务 |
| 07 / 08 | 短杆下屈膝、低顶下持续蹲行 | 启用 |
| 09 / 10 / 11 / 12 | 手撑侧钻、手脚爬、手膝爬、匍匐 | 尚待建立接触任务 |
| 13–16 | 预留 | 屏蔽 |

### 连续综合赛道

```bash
./run.sh --circuit --live
./run.sh --circuit --seed 97 --live
./run.sh --circuit --seed 3 --bar-heights-cm 7 16 24 --live
```

默认种子 2 的赛道约 21.93 m，每级楼梯高 12.3 cm。下楼后依次是 5 cm 栏、短杆、14 cm 栏、长顶、21 cm 栏、第二段短杆和第二段长顶。两段短杆的净高 / 长度约为 121.0 / 39.2 cm 和 117.3 / 27.7 cm，两段长顶约为 120.5 / 96.3 cm 和 116.8 / 65.5 cm。长度沿前进方向测量。换种子会改变台阶高度、栏杆厚度、各段间距以及顶杆净高和长度。三个实体栏高可以分别指定，每个须大于 0、小于 30 cm。

一次回放只创建一台 G1、一个物理场景。GRU、相机历史和低姿态控制状态跨障碍连续运行。默认使用学习到的门控、头顶障碍记忆和已调好的短杆低速步态，前进指令为 0.5 m/s。标题显示实际执行的专家，底部路线条标注物理地形和机器人位置。短杆用 S1/S2，长顶用 L1/L2，数字是实体跨栏高度。加 `--overview` 固定全景，录制用 `./run.sh --circuit --video --output replays/circuit`。

完赛需要双脚登顶并下楼落地、在栏宽内双脚越过三根栏、从四段顶杆下方穿过，最后双脚到达终点线且保持站立。各障碍的接触单独记录。默认回放在 35.24 s 完赛，三根栏和第一段长顶有接触。第三条命令将三根栏改为 7、16、24 cm，种子 3 在 35.74 s 完赛。另用连续种子 49–124 复跑，76 个布局中 13 个完赛，63 个摔倒。这次使用既有权重，演示种子是从实测中选出的。[录像](results/circuit/terrain.mp4) · [默认指标](results/circuit/metrics.json) · [7、16、24 cm 路线指标](results/circuit/alternate.json) · [逐种子结果](results/circuit/layout_sweep.json)

### 连续多高度栏杆与第 04 类子专家

```bash
./run.sh --bars --live --overview
```

当前演示的种子为 23，实体栏高按行进顺序为 5、21、14 cm。G1 一次连续通过三根栏杆并保持站立，三根均有接触，得 3/3.75 分。全景显示整条路线，去掉 `--overview` 会在开场全景后跟拍机器人。画面下方的数字是各栏实际高度（厘米），白色箭头是机器人位置，已通过的栏带有加号。窗口标题显示当前动作和被选中的跨越子专家。要自己排栏，使用 `.venv/bin/python training/multi_terrain/simulator.py --course bars --bar-heights-cm 4 8 13 18 22 27 --seed 977 --live`。省略高度时，随机路线在 0–30 cm 内的六个高度区间各抽一根，再随机排列。显式高度接受任何大于 0、小于 30 cm 的有限值。策略接收的深度图默认向上膨胀 3 cm。

原先 12 个动作类别中，第 04 类正向抬脚跨越有三个独立动作网络，分别覆盖低栏（小于 10 cm）、中栏（10 至不足 20 cm）、高栏（20 至不足 30 cm）。子专家从原跨越动作的网络参数初始化，各自保有完整的特征层、几何输入层、29 维动作输出层、优化器和训练样本起点。沿用原有 12 类上层门控。只有它选择第 04 类时，才根据视觉估计的实体高度选择子专家。对同一条栏杆的观测进行平滑并锁定选中的档位，短时看不到栏杆时用前进指令估计剩余距离。暂时没有可用的栏高估计时，第 04 类沿用原跨越输出。图像、重力、本体观测和前进指令用于部署。真实几何只供训练和评测。

训练时保留 Hiking 的任务奖励、AMP 和 SuperMimic 可微动力学，在预测足尖至脚跟与栏重叠时鼓励净空，脚仍在栏上方时提前下落会有额外扣分。通过的进度只奖励一次。每个子专家负责整个动作过程。实际评测以 MuJoCo 事件计分：双脚的碰撞体完整越过远端且在栏宽内通过得 1 分；全程无碰该栏另加 0.25 分；未通过得 0 分。随后跌倒会单独记录，保留之前通过的分数。

使用同一批 30 条训练、6 条动力学验证轨迹，按距离分布从各高度的近栏状态启动 32 步世界模型反传。三组子专家各更新 8 轮，另训练一个共用跨越专家做对照，两种架构使用相同的样本起点、奖励和总动作优化次数。在独立开发路线上选权重，在 8 条新路线、48 根栏上评测。原跨越策略通过 20 根，共用专家通过 15 根，三个子专家通过 17 根，三者在这些连续路线均无零碰栏通过。独立单栏对照中，共用专家通过 10/16，分高度专家通过 11/16。精选演示路线与盲测结果分开记录。[逐栏数据与演示种子](results/bar_experts/evaluation.json) · [训练记录](results/bar_experts/bar_training.json) · [演示视频](results/bar_experts/demo/terrain.mp4)

```bash
mt=training/multi_terrain
out="$mt/runs/bars-reproduction"
.venv/bin/python "$mt/sample_bars.py" "$out/samples"
.venv/bin/python "$mt/train_bar_experts.py" "$out/samples" "$out/checkpoints"
.venv/bin/python "$mt/evaluate_bars.py" "$out/checkpoints" "$out/results"
```

### 本机看效果

下面的钻行命令针对第一阶段。从仓库根目录运行。多地形回放使用仓库的训练环境，其中含 PyTorch，安装方式见根目录 README 的「复跑训练」。

```bash
.venv/bin/python training/multi_terrain/simulator.py --course duck --speed 0.5 --seed 7229 --live
```

课程可选 `flat`、`stairs`、`step`、`duck`、`crouch`、`step-duck`、`duck-step`、`step-crouch`、`crouch-step`。默认 `--mode learned` 用相机选专家。加 `--mode oracle` 用已知障碍位置指定专家，加 `--mode baseline` 用 v1。去掉 `--live` 可无窗口回放，加 `--video --output replays/terrain` 可保存视频及逐条轨迹的指标。默认前进速度和地形均由种子设定，传 `--speed 0.5` 可复现基准速度。

### 如何训练

1. 从 MuJoCo 采样 45 个训练布局，并另留 9 个验证布局。用于初始化的采样控制器在 v1 的关节目标上加入姿态修正。门控由场景几何自动标注监督，专家先拟合采样控制器的修正。
2. 运行随仓库固定版本的 SuperMimic `SuperMimicRunner`、`WorldModelLearner` 和 `ActorCriticPolicyLearner`。在真实仿真转移上训练广义坐标动力学。每轮再采一条在线轨迹，更新动力学，在模型内滚动 24 步，沿可微回报更新所选专家。训练时可读取地面和头顶净空，两类几何分别编码。推理只用策略、相机和本体观测。
3. 行走、上下楼沿用 v1 的全身 AMP 和 Hiking 的 26 项任务奖励。跨栏和钻行增加按技能选用的腿部 AMP，钻行另有头部与顶板间隙惩罚。PHP 的两条镜像跨栏片段各有 129 帧，MoRE 的蹲行片段有 85 帧，统一为 50 Hz。新增风格判别器只采用可核对对应关系的 12 个腿部关节和连续 10 帧。两个钻行专家共享同一条低姿态示范。
4. 在开发集比较每轮权重，固定动作专家，再采 45 个新闭环布局，按原几何标签、提前 0.2 / 0.4 / 0.6 秒三组目标重训视觉门控。按开发集实际通过率选择，最后换全新的评测种子。所有障碍在一次仿真中静止。

本机已配好腿部参考。新环境可从以下原始发布文件重建。转换脚本校验两个文件的 SHA-256，并按原始片段边界重采样。

```bash
cd training/multi_terrain
mkdir -p runs/phase1
curl -fL https://github.com/amazon-far/php_parkour/releases/download/motion-matching-assets-v1/php-motion-matching-database-v1.tar.gz -o runs/phase1/php.tar.gz
curl -fL https://raw.githubusercontent.com/TeleHuman/MoRE/fcfe4f700acd2893fecb15a4cd63fb3e5b75c589/resources/g1_amp_data/lafan_squat_50FPS/squat_35_3770-3820_arm_down_50FPS.npy -o runs/phase1/squat.npy
../../.venv/bin/python references.py runs/phase1/php.tar.gz runs/phase1/squat.npy data/leg_clips.npz
```

以下命令在仓库根目录运行，重训练结果写入独立目录。

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mt=training/multi_terrain
samples="$mt/runs/phase1/samples"
out="$mt/runs/reproduction"
.venv/bin/python "$mt/sample_courses.py" "$samples" --workers 6
.venv/bin/python "$mt/warmstart.py" "$samples" "$out"
.venv/bin/python "$mt/train_world.py" "$samples" "$out" --rounds 6
.venv/bin/python "$mt/benchmark.py" --results "$out"
.venv/bin/python "$mt/refine_gate.py" "$samples" "$mt/runs/reproduction-router" "$out"
.venv/bin/python "$mt/benchmark.py" --results "$out" --evaluate-only --fresh
```

### 第一阶段的历史验收标准与数据

每项测试固定前进速度 0.5 m/s。跨栏和钻行要求双脚过障、沿中线前进、全程横移小于 0.30 m、没有跌倒，且机器人身体与矮栏或顶板零接触。楼梯要求双脚下楼落地。失败和成功都计入分母。日志中的接触数累计物理子步上的接触点，单次持续触碰可以贡献多个计数。短杆、长顶的净高在 1.15–1.22 m，矮栏高 4.5–8.5 cm。立姿任务使用 v1 的跌倒终止条件，手撑和爬行动作需要单独定义允许接触部位及姿态。

- [世界模型训练指标](results/world_training.json)与[首轮检查点选择](results/selection.json)
- [初次独立评测](results/initial_evaluation.json)、[门控补训选择](results/router_selection.json)和[最终逐次评测](results/evaluation.json)
- [PHP 作者发布的动作库](https://github.com/amazon-far/php_parkour/releases/tag/motion-matching-assets-v1)和[关节转换对应的源代码版本](https://github.com/amazon-far/php_parkour/tree/c7c9ce3fc75a8754a7e403c58de3b6933254d01b)
- [MoRE 提供的 G1 低姿态示范](https://github.com/TeleHuman/MoRE/tree/fcfe4f700acd2893fecb15a4cd63fb3e5b75c589/resources/g1_amp_data)来自 LAFAN1。原始数据的 Ground 类含爬行和蹲行，可作为后续重映射的来源。原始轨迹及本地转换件按上游条款使用。[LAFAN1 数据与许可](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)

### 首轮结果

两组不同的盲测各包含 9 门课程、每门 5 个布局。视觉门控在两组均通过 10/45，全部来自平地和上下楼。闭环补训后的四个门控都在 18 个开发布局上通过 5 个；按跌倒次数等次要指标选择，保留了第 1 轮专家和原门控。最终盲测中，直接按真实地形指定同一组专家通过 18/45，具体为平地 5/5、上下楼 5/5、短杆 4/5、长顶 3/5、先长顶后矮栏 1/5。单独跨矮栏为 0/5。

在种子 439 的短杆回放中，几何标签在距杆 0.49 m 处触发。用完全相同的机器人姿态重算深度，仅屏蔽横杆的相机射线，原始完整画面在距杆 0.23 m 处才首次出现大于 2 mm 的像素差异。矮栏在距机器人 2.01 m 时已经可见，当次碰撞来自右踝所属刚体。可运行 `training/multi_terrain/visibility.py` 复测。[各布局的可见距离与接触部位](results/visibility.json)

同一短杆布局分别使用相机与地形标签选择专家。录像左上角显示当前专家，右上角显示 Hiking 的策略深度输入。[视觉门控，触杆](results/duck439-learned/terrain.mp4) · [指定专家，通过](results/duck439-oracle/terrain.mp4)

### 矮栏的视觉高度裕量

同一组权重可以直接比较原始深度和高度膨胀。从仓库根目录运行：

```bash
.venv/bin/python training/multi_terrain/simulator.py --course step --seed 439 --speed 0.5 --hurdle-height-margin 0.10 --live
```

原高度对照试验使用 0 作为基线。当前普通回放默认加高 0.03 m，可传入 0 重现原始深度。处理器用相机标定和重力方向把原始深度还原为三维点，估计地面，提取有远侧地面可见的低矮凸起，将这些观测点向上延伸，再按最近深度投影回图像。处理位于图像裁剪和历史堆叠之前，动作策略和视觉门控都能收到变化。实时窗口上图显示原始深度，下图显示策略输入。实体高度、摩擦、速度指令和策略权重在配对试验中相同。

在 6 个开发布局比较 0、3、6、10、15 cm，随后用 5 个已有布局和 12 个新布局对照 0 与选中的正裕量。通过要求保持直行、双脚过栏且全身零碰栏。日志记录双脚各自的峰值、栏中心截面最小净空、首次接触处的高度和竖直速度；峰值取脚部碰撞胶囊中心平均位置距栏中心 23 cm 以内的足底最低点。负竖直速度表示该接触点正向下运动。

种子 439 的实体矮栏高 6.61 cm。相机门控下，视觉增加 10 cm 时，右脚足底峰值为 15.70 cm。达到峰值时脚部中心还在栏前约 18.7 cm，约 0.22 秒后右脚下降并触及栏的上沿。[回放录像](results/step439-height10/terrain.mp4) · [单次接触记录](results/step439-height10/metrics.json) · [配对试验结果](results/hurdle_height.json)

复跑整组对照可执行 `.venv/bin/python training/multi_terrain/benchmark_hurdle_height.py /tmp/dynavault-hurdle-height.json`。

### 中栏第一步落点重训

`./run.sh --bars --live` 默认加载 `results/footfall/policy.pt`。种子 23 的三根栏依次高 5、21、14 cm。旧版左脚在第三根栏前沿挂住，又落回栏前。新版先用左脚踏稳栏顶，再把右脚迈过去。原版可用 `./run.sh --bars --live --checkpoint training/multi_terrain/results/bar_experts/policy.pt` 对照。

这轮只优化第 04 类的中栏子专家。世界模型预测脚的位置、竖直速度和支撑力。当前脚掌仍主要在栏前时，足尖靠近前沿并低位下落或承重会扣分。脚掌中心进入栏顶或栏后落地区后开始承重会加分。训练沿用 10,930 个 MuJoCo 转移，抽取 825 个中栏起始状态，在 SuperMimic 中每次向前展开 36 步，执行 16 轮动作优化。开发集选中第 9 轮权重。Hiking 原有的任务奖励、速度指令、AMP 和 3 cm 视觉膨胀继续使用。

实测从最先到达栏前沿的脚尖开始追踪同一只脚。脚与地面或栏顶产生连续 3 个控制采样、每次超过 35 N 的近竖直法向支撑，算首次持续承重。此时脚部碰撞体中心位于栏前沿或更前方，记第一步落点成功。16 条独立路线有 12 次实际到达中栏，第一步落点成功从 4 次增至 7 次，中栏最终通过从 9 次增至 11 次。原 8 条六栏路线中，逐栏通过从 17/48 增至 18/48，完整跑完均为 0/8。[配对评测及录像路线落点](results/footfall/evaluation.json)

从仓库根目录复现本轮训练与独立评测：

```bash
mt=training/multi_terrain
.venv/bin/python "$mt/sample_bars.py" "$mt/runs/bars-v1/samples"  # 已有样本可跳过
.venv/bin/python "$mt/train_mid_footfall.py" "$mt/runs/bars-v1/samples" "$mt/runs/footfall"
.venv/bin/python "$mt/evaluate_footfall.py" "$mt/runs/footfall/holdout.json" "$mt/results/bar_experts/policy.pt" "$mt/runs/footfall/mid-09.pt" --split holdout
```

### 屈膝钻短杆与近距离视觉

从仓库根目录回放同一布局：

```bash
.venv/bin/python training/multi_terrain/simulator.py --course duck --seed 439 --speed 0.5 --mode learned --live
```

短杆沿行进方向的长度现为 32–44 cm，横跨路径的总跨度为 3.2 m。可用 `--duck-length 0.40 --duck-span 3.2` 设定这两个尺寸，单位为米。沿行进方向需小于 0.5 m，长顶场景用 `--course crouch`。seed 439 的杆长从 17.4 cm 增至 39.4 cm，净高仍为 1.187 m。

命令行的 `learned` 模式默认启用 `--duck-routing memory`。路由在 64×36 的原始深度图里检测横跨画面中央、下方有明显深度断层的近处悬空边缘，有观测时显示 `ROOF SEEN`。边缘出画后显示 `ROOF MEMORY`，利用关节编码器、重力方向和支撑脚运动学估计已走距离。记忆按观察到的前沿距离、0.49 m 短杆长度上界和 0.13 m 余量释放。GRU 连续 15 个控制帧选择长顶专家时，记忆也可切到持续蹲行。这是前沿触发和保守的距离估计，单次观测不能给出不可见后沿的实际位置。策略调用只需仿真中原有的深度相机和本体观测。射线的障碍物 ID 仅用于离线可见性评测。

触发期间，屈膝动作残差的增益为 1.25，每个控制周期混入 40% 的新残差。两项数值用闭环开发布局校准，动作专家和 GRU 沿用原权重。加 `--duck-routing gru` 可复现加长几何上的原门控。Python 评测脚本调用 `simulator.run(..., overhead_memory=True)` 可显式启用新路由。

seed 439 的原门控到距离 12 cm 才选择短杆专家。新路由在首次可见的 23 cm 处调用屈膝，从 4.20 秒出画后持续到 5.30 秒，零接触通过。动作网络裁剪后的画面全程没有杆像素。独立的 16 条短杆路线中，原门控严格通过 0 条，新版通过 13 条，2 条碰杆，1 条跌倒。三根跨栏回归保留 seed 23 的通过结果。[相机实测](results/duck_memory/visibility.png) · [录像](results/duck_memory/terrain.mp4) · [开发与独立评测](results/duck_memory/evaluation.json)

要导出原杆、只加跨度、只加纵向长度及两个方向都加长时的 50 Hz 像素数与专家序列，可运行：

```bash
.venv/bin/python training/multi_terrain/duck_visibility.py /tmp/duck-visibility.json --seeds 439 --trace
```

### 第 07 类屈膝钻短杆的低重心减速实验

从仓库根目录运行。实验保留上一版视觉记忆路由，使用原来的 0.5 m/s 外部指令：

```bash
.venv/bin/python training/multi_terrain/simulator.py --course duck --seed 439 --speed 0.5 --mode learned --duck-gait stable --live
```

`--duck-gait legacy` 是相同路由下的原步态，也是默认选项。新版在相机确认悬杆且 MoE 调用短杆屈膝后启动。基于关节编码器、IMU 重力方向和近地脚的运动学估计全身重心高度与前进速度。估计重心低于 0.66 m 时，减速分支把内部前进指令降下来，实际速度过快时允许短暂反向制动。根据重心上升趋势和视觉估计的头顶净空调节屈膝幅度，在两个膝关节的平均角度恢复到 1.1 rad 以下后再以 0.4 m/s² 恢复速度指令。外部速度和内部门控指令与实测重心速度分别解释。

用 96 个布局各试验三种制动强度，按跌倒、碰杆、未完成、重心速度及躯干角速度计算各次实际回放代价。划分规则在入杆时根据右膝角度和角速度确定一次。右膝接近伸直时沿用原步态，其他相位选择中等或较强的制动。12 个额外布局用于选定规则。动作网络和上层 MoE 使用现有权重，动力学仿真的真实位姿和接触数据只用于这里的稳定性评测。

32 条新布局上，新旧版本均严格通过 28 条、跌倒 0 次，碰杆的布局数为旧版 4 条、新版 2 条。各布局先计算本次路线指标，再对 32 条路线等权平均。实测重心低于 0.55 m 时的平均前进速度从 1.07 降到 0.72 m/s，出杆恢复段峰值速度从 1.72 降到 0.79 m/s。速度仍会超过 0.5 m/s。在地面和足底滑动摩擦系数均降至原值 70% 的另一组 12 条路线上，原版严格通过 9 条，新版 8 条，各有 0 次跌倒。

`stable` 仅用于显式启用的仿真。seed 23 跨栏、seed 439 平地和楼梯的回归轨迹与原版一致。在长顶 seed 439 上，路由也会先调用第 07 类，显式使用 `stable` 会碰顶；长顶和混合线路保留默认步态。[等速播放对比](results/duck_stable/comparison.mp4) · [逐路线实测](results/duck_stable/evaluation.json)

可从仓库根目录复现配对评测与入杆规则拟合：

```bash
mt=training/multi_terrain
.venv/bin/python "$mt/duck_stability_eval.py" /tmp/short-duck-test.jsonl --seeds $(seq 81013 113 84516)
.venv/bin/python "$mt/duck_stability_eval.py" /tmp/short-duck-train.jsonl --profiles legacy moderate strong --seeds $(seq 31013 113 41748)
.venv/bin/python "$mt/calibrate_duck_braking.py" /tmp/short-duck-train.jsonl
```
