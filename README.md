# RoboAdapt

**ManiSkill 上的机械臂运行时容错与恢复实验平台。**

RoboAdapt 用 Franka Panda 执行桌面抓取与搬运，在同一组初始状态下比较策略面对目标偏移、横向力脉冲和执行延迟时的表现。典型用途是仿真中的工位控制器回归测试，例如检查抓取前零件被拨动后能否重新定位，以及命令滞后导致失抓后需要多久重新拾取。

**用操作阶段区分异常信号，再按需触发恢复，能否在给定时间预算内缩短恢复时间，同时维持无扰动成功率？** 项目提供按观测触发的物理干预、同种子策略对照、阶段条件异常检测、限幅残差 PPO，以及逐回合可复查的轨迹。 [实验协议与相关工作](docs/protocol.md)

## 实验图谱

![不同冲击方向和幅值下，标准方块在冲击后 50 毫秒内的失抓率](examples/grasp-directional/grasp_direction.png)

![抓取居中的跨工件配对效果和各控制器的无扰动节拍](examples/grasp-transfer/grasp_summary.png)

[方向热图 PDF](examples/grasp-directional/grasp_direction.pdf) · [跨工件对照 PDF](examples/grasp-transfer/grasp_summary.pdf) · [接触力曲线 PDF](examples/grasp-transfer/grasp_contacts.pdf) · [实验结果与复现协议](docs/grasp-stress.md)

## 快速运行

推荐 Linux 和 Python 3.12。无头仿真、训练和评测可用 CPU。本机使用 ManiSkill 3.0.1、SAPIEN 3.0.3、Torch 2.7.1 和 Gymnasium 1.4.0。

```bash
git clone https://github.com/genglele96-pixel/RoboAdapt.git
cd RoboAdapt
python -m pip install -e .
roboadapt demo --policy gated --scenario shift --severity 0.7 --seed 100
```

视频和实验绘图依赖可用 `python -m pip install -e '.[video,analysis]'` 安装。复现实验使用的 ManiSkill 上游提交为 `a4a4f9272ad64b1564035874b605ceb687b63ed8`。 [ManiSkill3 论文](https://www.roboticsproceedings.org/rss21/p021.html) · [PickCube 源码](https://github.com/mani-skill/ManiSkill/blob/a4a4f9272ad64b1564035874b605ceb687b63ed8/mani_skill/envs/tasks/tabletop/pick_cube.py)

### 演示与对照实验

```bash
roboadapt demo --scenario shift --severity 0.7 --seed 100 --video runs/shift.mp4
roboadapt demo --scenario shift --severity 0.7 --viewer --manual
roboadapt benchmark --seed-start 100 --seeds 24 --trace-seeds 2 --output runs/scripted
```

带显示服务时，原生 SAPIEN 窗口支持用 **I** 注入所选扰动、用 **Q** 退出。MP4 可在支持 Vulkan 的无头环境生成。打开输出的 `report.html` 即可筛选策略、扰动强度和种子，拖动时间轴检查事件和告警。评测输出还包含 `summary.csv`、`summary.json`、`episodes.jsonl` 和 `traces.jsonl`。用 `--cases clean,shift@0.7,combined@0.55` 可自选条件。

HTML 报告可下载后用本地浏览器交互查看。 [试验结果与判读](docs/results.md) · [脚本策略报告](examples/scripted-pilot/report.html) · [学习策略报告](examples/learned-pilot/report.html) · [Panda 位移恢复录像](examples/panda-shift.mp4)

### 夹爪旧指令重放

带序号的接收端可以拒绝已过时的夹爪指令并保持最近的夹爪目标。用下面的命令复现夹爪、机械臂及两者同时保护的对照。分析程序按种子匹配扰动和策略，并核对各回合的搬运起始状态与扰动前指令。

```bash
roboadapt demo --policy guard-gripper --scenario combined --severity 0.85 --seed 101
roboadapt benchmark --policies gated,guard-arm,guard-gripper,guard-both \
  --cases clean,impulse@0.85,delay@0.85,combined@0.55,combined@0.85,combined@1 \
  --seed-start 300 --seeds 32 --rebuild-scene --baseline gated --output runs/replay
roboadapt factorial runs/replay --severity 0.85 --output runs/replay-analysis.json
```

用 `ordered-combined@0.85` 可以复测相同力脉冲下保持指令到达顺序的延迟条件。 [配置、局限与留出结果](docs/replay.md) · [实际仿真对照录像](examples/panda-replay-comparison.mp4)

### 夹持稳定性与冲击方向

`grasp-stress` 对照抓取居中、限制抬升增量和两者组合，在 100 Hz 下记录双指接触力与工件相对夹爪的运动。实验支持按夹爪坐标设置冲击方向、幅值、注入时刻和工件参数。

```bash
roboadapt grasp-stress --seeds 4 --output runs/grasp
```

[完整实验协议和复现命令](docs/grasp-stress.md)

### 策略与训练

| 策略 | 作用 |
| --- | --- |
| `nominal` | 冻结抓取参考点，闭环控制末端执行器，作为共同对照 |
| `retry` | 进度超时或连续丢失夹持后重试 |
| `gated` | 用阶段条件告警触发重定位，掉落后等待工件落稳，再重新拾取 |
| `guard-gripper` | 在 `gated` 基础上对夹爪拒绝旧序号，保持最近的夹爪目标 |
| `guard-arm` | 在 `gated` 基础上把旧序号对应的机械臂平移增量清零 |
| `guard-both` | 同时启用夹爪和机械臂旧指令过滤 |
| `ppo` | 用 PPO 输出 XYZ 增量和夹爪指令 |
| `residual` | 在 `gated` 的恢复时间窗内，用 PPO 补偿 XYZ 命令，补偿量限幅 |
| `residual-always` | 评测时持续应用同一模型的残差，用于观察门控的作用 |

```bash
roboadapt train --policy ppo --seed 42 --steps 16384 --output runs/ppo.pt
roboadapt train --policy residual --seed 42 --steps 16384 --output runs/residual.pt
roboadapt benchmark --policies gated,ppo,residual,residual-always \
  --ppo-checkpoint runs/ppo.pt --residual-checkpoint runs/residual.pt \
  --seed-start 100 --seeds 24 --baseline gated --output runs/learned
```

默认训练和评测使用分开的种子区间。默认训练只采样干净条件和单扰动，默认评测还包含力脉冲与延迟同时出现的复合条件。残差策略训练仅在门控生效的控制步更新策略头。短程单种子训练适合验证流程和探索设计，算法比较需要多个独立训练种子和训练预算。可以将命令中的检查点路径换成仓库内的 `examples/checkpoints/ppo.pt` 和 `examples/checkpoints/residual.pt` 复跑已归档的策略。 [实验协议](docs/protocol.md)

## 代码与测试

- `experiment.py`、`scenarios.py` 将注入条件、ManiSkill 循环和逐步日志接起来。
- `control.py`、`ppo.py` 实现脚本策略、阶段条件检测和学习策略。
- `benchmark.py`、`report.py`、`media.py` 提供配对评测、交互式回放和视频。

```bash
python -m unittest discover -s tests -v
```

当前验证范围为 Panda 单臂、刚性工件和仿真状态观测。RoboAdapt 源码采用 Apache-2.0 许可。示例录像包含 ManiSkill 的 Panda 和桌面素材，素材适用 CC BY-NC 4.0。 [源码许可证](LICENSE) · [录像署名与素材许可](examples/MEDIA.md)
