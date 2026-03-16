# 冰船 AI 工作台

这个仓库现在只负责 Python 侧的三件事：

- 训练脚本
- 赛道编辑与网页工作台
- 与外部 Java 模拟器通信

Java 模拟器已经从 Python 仓库中解耦，不再由 `workbench_server.py` 自动构建或启动。

## 当前目录

- `train.py`: PPO 训练入口
- `workbench_server.py`: 工作台网页服务入口
- `boat_train/`: 模型、环境封装、回放与预览工具
- `workbench_static/`: 前端页面与脚本
- `examples/`: 示例赛道和网络配置
- `tracks/`: 你自己保存的赛道
- `artifacts/`: 训练预览、回放和临时文件
- `checkpoints/`: 模型权重输出目录

## 双仓库结构

你当前的工程拆分为两个仓库：

- Python 工作台：`D:\Develop\Other\python\boat-python`
- Java 模拟器：`D:\Develop\Minecraft\boat`

工作方式现在是：

1. 先在 Java 仓库里手动编译并启动模拟器。
2. 再在 Python 仓库里启动 `workbench_server.py`。
3. 浏览器里打开工作台网页。
4. 训练页和交互页会连接已运行的模拟器。

## 安装 Python 依赖

```powershell
pip install -r requirements-windows.txt
```

如果你使用独立虚拟环境，先激活环境再执行安装。

## 启动工作台

默认启动：

```powershell
python .\workbench_server.py
```

如果模拟器不是默认地址，也可以显式指定：

```powershell
python .\workbench_server.py --host 127.0.0.1 --port 8765 --sim-host 127.0.0.1 --sim-port 45999
```

启动后访问：

- `http://127.0.0.1:8765/`：赛道编辑器
- `http://127.0.0.1:8765/training.html`：训练页
- `http://127.0.0.1:8765/interactive.html`：交互调试页

## 重要变化

与旧版本相比，当前行为有这些区别：

- `workbench_server.py` 不再自动启动 Java。
- Python 端不再尝试构建 `jar`。
- 训练页已经移除了“Simulator Batch”这类旧流程控件。
- 页面状态栏只负责显示模拟器是否已连接。
- 如果模拟器未启动，训练或交互会直接报错并提示你先启动 Java 端。

## 当前设计与本轮改动

这一版不是只做界面调整，而是把训练、交互、奖励和观测按当前双仓库结构重写到了同一套逻辑上。

### 赛道与奖励

- 示例赛道 `examples/oval_track.json` 现在使用 `generated_layout + centerline` 生成长距离 S / I 串接冰道。
- 冰道宽度按 `road_half_width = 7` 生成，实际可行驶宽度约 15 格。
- `examples/oval_track.json` 现在作为“持续迭代主赛道”：
  - 奖励权重已经从之前那种极端大数值拉回到更稳定的量级。
  - 更适合连续比较不同模型版本，而不是让 checkpoint / goal reward 直接淹没其它奖励分量。
- 新增 `examples/mixed_challenge_track.json` 作为“综合考验赛道”：
  - 同时包含长直道、斜切线、连续转角、左右变向和末段发卡回头。
  - 用来检查模型是否真的学会跟线，而不是只会记住单一 S 型赛道。
- 船不能离开冰道。超出可行驶区域时，模拟器会按碰撞处理并卡住，不允许违反物理规律穿出去。

当前奖励思路是：

- 正奖励：前进距离、沿赛道方向速度、靠近中线、弯道中的受控漂移。
- 负奖励：撞墙、反向、停止、朝向偏离赛道方向、直道高速乱转。
- 结束判定除了到达终点 / 超时 / 长时间无推进之外，又新增了两条硬失败：
  - 连续停车超过 1 秒（20 tick）直接结束，`terminal_reason = stopped`。
  - 掉头失败不再是单次角度越界立刻结束。
  - 现在改成“后向重复失控”判定：
    - 当船头进入“正后方 30° 扇区”时，记一次后向事件；
    - 直道内如果 0.5 秒内出现两次这样的事件，就直接失败；
    - 弯道内放宽到 0.5 秒内出现四次这样的事件才失败；
    - 当前 `terminal_reason = rear_repeat`。
- 当前训练目标从“先学保守贴线”往前推进了一步：
  - 仍然优先完成赛道；
  - 但会开始鼓励有控制的高速过弯，而不是只会低速挪线。
- `heading_penalty` 现在按“船头和赛道前进方向的对齐度”计算：
  - 朝向前方时惩罚最小。
  - 偏到侧面时惩罚明显增加。
  - 背向赛道时惩罚最大。
- 额外新增了 `heading_bonus`：
  - 当模型高速且稳定面向前进方向时，会给正奖励。
- `straight_turn_penalty` 会在“当前位置仍然属于直道”时生效：
  - 根据局部中心线转角判断是不是还在直道。
  - 如果这时仍然有转向输入，或偏航角速度过大，会按沿赛道前向速度额外惩罚。
- `u_turn_penalty` 和 `spin_penalty` 现在默认关闭：
  - 因为掉头和长时间停车都已经改成了硬失败；
  - 继续保留软惩罚，容易把“可控侧滑”和“坏掉头 / 坏空转”混在一起。
- `drift_reward` 只在弯道生效：
  - 需要 forward speed 足够高；
  - 需要有一定 lateral speed；
  - 仍然要求朝向大体跟赛道一致，且不能离中线太远；
  - 目标是鼓励“可控漂移”，不是鼓励原地甩尾。

### 方向语义

- 当前版本不再往状态里塞一整组 planner token 或前瞻路线锚点。
- 路线语义现在直接折叠进低维环形扫描本身：
  - 普通值表示该方向的最近墙距；
  - 最大墙距上限是 `50` 格；
  - 赛道前进方向会被直接标成 `51`；
  - 与之相反的反向方向会被直接标成 `-1`。
- 这样模型不需要再额外理解“算法规划建议动作”。
- 控制目标更直接：
  - 看到 `51` 在哪一侧，就把它转回到正前方；
  - 同时利用整圈墙距决定什么时候该收方向、什么时候该稳住船身。
- 这次改动的重点就是把“认路信号”和“障碍边界信号”统一到一条环形扫描里，而不是继续维护一套额外的路线规划特征。

调试信息里现在会额外提供这些字段，方便看奖励有没有真正生效：

- `progress_delta`
- `forward_speed`
- `center_distance`
- `heading_alignment`
- `heading_error_deg`
- `spin_ticks`
- `stationary_ticks`
- `straight_turn_penalty`
- `drift_reward`
- `track_turn_angle_deg`
- `spin_loop_count`
- `spin_loop_limit`
- `spin_loop_straight_limit`
- `spin_loop_curve_limit`

### 控制语义

- 控制已经按 Minecraft 直觉对齐：
  - `W` 加速 / 前进
  - `S` 减速 / 后退
  - `A` 左转
  - `D` 右转
- Java 模拟器、Python 交互调试、Fabric mod 现在都按这组键位统一。
- 更早那批在反向转向语义下训练出来的旧 checkpoint / ONNX 已经不再兼容，应删除后重新训练并重新导出。
- 另外现在有两层“转圈 / 掉头”保护：
  - 后向重复进入限制：直道 `2` 次，弯道 `4` 次；
  - 原地低速整圈旋转限制：默认直道 `2` 圈、弯道 `4` 圈，触发后直接失败。
- 其中“原地低速整圈旋转限制”已经进入赛道 `reward_config`：
  - `spin_loop_straight_limit`
  - `spin_loop_curve_limit`
- 现在可以直接在工作台编辑器里分别改直道 / 弯道的转圈失败上限，不需要再改 Java 常量。

### 观测与预览

- 模型不再直接吃局部地图 patch。
- 当前主观测改成 `1x120` 的环形距离扫描：
  - 每个 bin 对应约 3° 方向；
  - 普通值表示这条射线上离墙还有多远；
  - 墙距上限固定为 `50` 格；
  - 赛道前进方向用 `51` 标记；
  - 赛道反向方向用 `-1` 标记。
- 这一步的目标不是让模型“看一张小地图”，而是让它像激光雷达控制器那样，直接读取：
  - 哪些方向空间还大；
  - 墙离自己有多远；
  - 赛道前进方向现在落在视角环的什么位置。
- 状态向量进一步精简，只保留最基本的动力学量：
  - 当前总速度；
  - 偏航角速度；
  - 碰撞标记；
  - 船体坐标系下的前向速度；
  - 船体坐标系下的横向速度；
  - 最近一步的前进距离。
- Java 侧现在直接构造这条低维距离序列，不再把周围地图裁成局部方块给模型。
- 训练页和交互页的“观测窗口”显示逻辑已经统一：
  - 不再画局部地图采样框。
  - 改成直接显示模型当前实际使用的低维扫描图。
- 这个观测窗口现在显示的就是模型真正的输入，不再是“方便理解的替代图”。
- 训练页在训练进行中只显示实时预览，不再为了补画面而回退显示旧 replay。
  这样可以避免把上一轮旧观测常量（例如旧的 `31` 标记）误认成当前训练的实时输入。
- 实时预览和交互调试页都会从模拟器状态里读取：
  - `observation_layout=scan_ring_distance_v2`
  - `scan_bins`
  - `scan_max_distance_tiles`
- Python 训练循环仍然只复制预览环境自己的那一小块观测。
- 训练页左侧“地图预览”和右侧“观测窗口 / 当前状态”现在已经拆开：
  - 右侧详细信息仍然绑定一个预览环境，方便看奖励、动作、局部观测。
  - 左侧地图预览现在优先读取 Java 模拟器直接推送过来的整批环境快照，不再跟单个预览模型绑死。
  - Python 工作台只负责转发和缓存这份快照，不再自己根据训练预览重建地图。
  - 即使某个预览环境刚好 reset，地图上也会继续显示其它正在跑的环境。
- 因为单帧扫描只有 `120` 个值，所以训练实时预览和回放现在会直接把这条扫描序列发到网页，观测窗口显示的就是原始输入。

### Batch 并行与 GPU

- 现在只保留单策略训练。
- 并行能力直接来自 Java 模拟器的 `batch_size`：
  - Java 一次同时维护多条船 / 多个环境槽位。
  - Python 只维护一套模型参数，对整批环境统一采样和更新。
- 对应参数：
  - `--hidden-size`：策略隐层宽度
  - `--encoder-dim`：卷积/状态编码宽度
- checkpoint 保存规则：
  - 磁盘里只保留一个文件：`checkpoints/boat_policy_latest.pt`
  - 这个文件名虽然叫 `latest`，但内容语义已经改成“截至当前训练为止的最佳模型”，不是“最后一步模型”。
  - 最佳模型判定现在只看“单回合达到过的最远前进距离”，不再看回合 reward / return。
  - 训练时只保留当前历史最佳版本；策略退步不会覆盖掉更好的旧版本。
- `--resume-latest` 现在优先恢复 `checkpoints/boat_policy_latest.pt`。
  - 如果目录里还残留旧版多模型子目录，当前版本不会再使用那套多模型恢复逻辑。
- checkpoint 恢复时，`grid_size` 现在重新作为硬性阻断条件。
  只要观测分辨率变了，就不允许继续沿用旧权重。
- 需要注意：
  - 真正决定 GPU 工作量的是“总环境样本量 + 模型宽度”。
  - 如果你希望一次喂给策略更多并行样本，就提高 Java 端 `--batch-size`。
  - Python 侧现在已经把实时预览改成按需构造并后台发布，`population` 也只发送地图预览真正需要的精简状态，固定卡顿会比旧版明显减轻。
  - 当前默认模型已经切到 `scan_ring_v2`：
    - 输入不是二维图片，而是一条低维的距离环；
    - 编码器内部会先把原始值拆成“墙距 / 前向标记 / 反向标记”；
    - 再叠加固定角度基底，并在一开始就做 `120 -> 60 -> 30` 的环形一维下采样；
    - 主干改成 depthwise-separable ring conv，而不是旧版那种整段高宽度卷积堆叠；
    - 动力学状态不再只在最后简单拼接，而是先编码成 context，再对扫描特征做 FiLM 调制和注意力池化；
    - actor / critic 现在各自走独立 head，避免 value 学习把控制 head 一起拖偏。
  - 这套结构更接近自动驾驶和移动机器人里对激光雷达扫描做控制的思路，不再把距离序列硬塞进二维地图卷积网络。
  - actor 头现在回到直接输出，不再额外叠加 planner action prior。
  - 当前默认宽度是 `160 / 80`，但主要提速点已经从“继续砍宽度”改成“换更合适的扫描编码结构”。
  - 因为 `scan_ring_v2` 更轻，PPO 在 GPU 上的 minibatch 上限也同步放宽，减少频繁小 batch 带来的断续感。
  - 这次开始不再优先保留旧 checkpoint 兼容路径；观测结构改了，就按新模型 fresh start 重新训练。
  - 更早那批 LSTM checkpoint 仍然不能继续复用。
  - 当前默认 `ppo_epochs` 已经从 `4` 下调到 `2`，优先换取更短的优化停顿和更高的实时吞吐。
  - rollout 现在会在达到最小步数后，按当前仍在活动的环境占比自适应提前收尾，不再把 update 的后半段全部浪费在等待帧上。
  - 当一轮 update 的 `valid` 明显偏低时，PPO 会自动减少实际 epoch 数，优先缩短冻结时间，避免对少量有效样本反复回放。
  - `--rollout-steps` 现在默认走自动值，会根据当前批环境规模自动选择相对稳妥的长度。
  - CUDA 自动混合精度现在会优先使用 `bf16`，只有硬件不支持时才退回 `fp16`；启动日志里的 `amp=` 会直接显示当前实际模式。

### 草稿、临时赛道与来源优先级

- 编辑器草稿保存在浏览器本地存储里。
- 如果训练页 / 交互页当前选择的是“编辑器草稿”，启动时不会直接读取磁盘赛道文件，而是会把草稿内容写到：
  - `artifacts/workbench_training_track.json`
  - `artifacts/workbench_interactive_track.json`
- 这两个文件是工作台给 Python / Java 通信用的临时赛道快照。
- 本地草稿格式已经升级，旧草稿会在加载时自动补齐新的奖励配置字段，避免继续沿用一批 `0.0` 的旧参数。

### 页面与服务刷新规则

- 工作台现在会给 `styles.css`、`shared.js`、`training.js`、`interactive.js` 这类静态资源附带版本戳，避免浏览器继续吃旧缓存。
- 训练页地图下方会直接显示 `前端版本` 和批环境摘要，方便确认当前标签页到底是不是新版脚本。
- 训练页实时预览轮询已经提高到接近后端发布频率；如果你改了前端后仍觉得不连贯，先确认标签页已经强刷到最新版脚本。
- Java 模拟器现在可以直接把整批环境地图快照推回工作台 `/api/simulator-preview`：
  - 训练页左侧地图优先使用这条直通流。
  - 右侧观测窗口、奖励和日志仍然来自 Python 训练/交互端。
- 交互调试链路现在优先走“Java 实时循环 + Python 只发动作 / 拉状态”的模式，不再由 Python 自己定时推进模拟器。
- 训练页参数输入不再在状态轮询时反复回填；只有后端确实返回了一组新的已启动参数，表单才会同步，避免你刚输入的值被自动顶回去。
- 当训练页顶部显示“模拟器：训练占用”时，表示训练进程已经拿住了模拟器连接，工作台自己的探测连接暂时让位，这不是模拟器真的断开。
- 如果你改了前端 JS / HTML，但浏览器标签页本身没有重新加载，旧脚本还是会继续运行；这时要手动强刷：`Ctrl + F5`
- 改了 `workbench_server.py` 之后，需要重启 Python 工作台服务。
- 停止训练只会停止 Python 训练进程，不会关闭 Java 模拟器。

## 训练流程

1. 在编辑器中创建或修改赛道。
2. 打开训练页。
3. 选择赛道来源和网络配置。
   - 如果你是要持续迭代当前模型，优先用 `examples/oval_track.json`
   - 如果你是要测试泛化和转向控制，切到 `examples/mixed_challenge_track.json`
   - 如果你是要跑长距离、交叉路段和连续多形态弯道压测，切到 `examples/coordinate_crossing_long_track.json`
4. 设置训练更新数、checkpoint 目录、回放保存间隔。
5. 点击“开始训练”。

训练页会显示：

- 当前赛道地图预览
- 地图预览现在优先显示整批环境的实时位置快照，不再只盯着单个预览模型
- Java `batch_size` 大于 1 时，地图预览会同时画出各环境槽位当前在赛道上的位置
- 已经结束并等待重开的船，会继续保留自己的真实位置状态
- 地图绘制不再做人为环形展开；如果多条船真的完全重叠，画面上就会直接重叠显示
- 地图下方的摘要面板会列出当前前端版本、批环境数、等待重开数，以及 Java 实时推送状态
- 当前观测窗口
- 训练实时状态
- 最近一次保存的回放摘要
- 当前训练日志
  - 训练日志中的 `best_distance=` 表示当前历史最佳 checkpoint 对应的最远前进距离。

## 交互调试

打开 `interactive.html` 后：

1. 选择赛道来源和网络配置。
2. 点击“开始”。
3. 聚焦页面后使用 `W / A / S / D` 控制小船。
4. 页面只会持续上传“当前正在按住哪些键”，不会再用前端定时 `step` 一拍一拍驱动模拟器。
5. 交互服务端会在后台按真实 Tick 节奏持续推进模拟器，更接近人类长按按键的操控逻辑。
6. 按 `R` 可以直接重置当前交互会话。

交互页中的“观测预览”已经和训练页使用同一套局部地图旋转视图，不再是旧版的独立低像素 patch 显示。

## 赛道编辑器

编辑器仍然支持这些核心能力：

- 地块绘制
- 起点 / 终点 / 检查点编辑
- 中心线编辑
- 撤销 / 重做
- 保存与另存为
- 本地草稿缓存
- 服务端赛道校验

## 手动训练

如果你不通过网页启动训练，也可以直接运行：

```powershell
python .\train.py `
  --track .\examples\oval_track.json `
  --net-profile .\examples\net_profile_low_latency.json `
  --host 127.0.0.1 `
  --port 45999 `
  --checkpoint-dir .\checkpoints
```

如果你刚修改过控制语义、动作语义、观测通道数、观测分辨率、状态特征数或模型宽度，不要继续复用旧 checkpoint，直接重新训练。

另外，当前训练进程启动时会自动带上 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，优先减少 CUDA 显存碎片导致的额外 OOM。

如果你希望手动训练仍然把实时预览和回放发回到已经打开的工作台页面：

```powershell
python .\train.py `
  --track .\examples\oval_track.json `
  --net-profile .\examples\net_profile_low_latency.json `
  --host 127.0.0.1 `
  --port 45999 `
  --hidden-size 160 `
  --encoder-dim 80 `
  --checkpoint-dir .\checkpoints `
  --workbench-url http://127.0.0.1:8765
```

如果你准备让策略一次看到更多并行环境，建议 Java 端不要继续用默认 `batch_size=32`。
无论你是用 IDEA 直接运行，还是自己写启动命令，都建议把模拟器的 `--batch-size` 一起调大；例如调到 `320`，这样一次 PPO rollout 就能积累更多样本。
如果你现在把 Java `batch_size` 设到了 `256` 或更高，而网页里仍然出现“运动一会固定卡一下”，先看训练日志里的 `valid=` 和 `ppo=`：

- `valid` 很低，说明大量样本都落在已经结束或等待重开的环境上，当前版本已经会跳过这些无效样本，不再继续浪费 GPU。
- `rollout=x/y` 里的前一个数字如果小于后一个，说明训练器已经提前截断了这轮 rollout，用来压缩等待尾巴。
- `ppo_ep=` 表示这一轮真正执行的 PPO epoch 数；当 `valid` 低时它会自动下降。
- `ppo` 很高，则说明冻结主要来自 PPO 优化阶段，不是前端绘制；这时优先缩短 `rollout_steps` 或进一步减小模型宽度。

## 评估与导出

评估：

```powershell
python .\eval.py `
  --checkpoint .\checkpoints\boat_policy_latest.pt `
  --track .\examples\oval_track.json `
  --net-profile .\examples\net_profile_low_latency.json `
  --record-path .\artifacts\episodes.json
```

导出 ONNX：

```powershell
python .\export_onnx.py `
  --checkpoint .\checkpoints\boat_policy_latest.pt `
  --output .\artifacts\boat_policy.onnx
```

## 备注

- 当前默认模拟器地址仍然是 `127.0.0.1:45999`。
- 工作台只会停止 Python 训练进程，不会停止 Java 模拟器。
- 训练预览和回放优先走内存 HTTP 回传；如果你手动运行训练脚本，也可以退回到 `artifacts/` 文件。
- `artifacts/workbench_training_track.json` 与 `artifacts/workbench_interactive_track.json` 是工作台临时产物，不是主赛道源文件。

## 参考文献

下面这些文献不是“原样照搬”的实现说明，而是这次观测、编码器和训练结构改造时直接参考过的主思路来源：

1. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. *Proximal Policy Optimization Algorithms*. arXiv, 2017.
   链接：<https://arxiv.org/abs/1707.06347>
   对应关系：当前训练主算法仍然是 PPO，rollout + minibatch update 的训练骨架直接建立在这篇工作上。

2. Karl W. Cobbe, Jacob Hilton, Oleg Klimov, John Schulman. *Phasic Policy Gradient*. ICML 2021.
   链接：<https://proceedings.mlr.press/v139/cobbe21a.html>
   对应关系：虽然当前实现不是 PPG，但 actor / critic 分塔、尽量降低 value 对 policy 干扰的思路，参考了这类“策略和值函数解耦”的方向。

3. Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018.
   链接：<https://openaccess.thecvf.com/content_cvpr_2018/html/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.html>
   对应关系：`scan_ring_v2` 里早期下采样、轻量主干、depthwise-separable 卷积这类“优先保证吞吐和连续算力占用”的结构取向，主要参考这类高效卷积网络设计。

4. Ethan Perez, Florian Strub, Harm de Vries, Vincent Dumoulin, Aaron Courville. *FiLM: Visual Reasoning with a General Conditioning Layer*. AAAI 2018.
   链接：<https://aaai.org/papers/11671-film-visual-reasoning-with-a-general-conditioning-layer/>
   对应关系：当前 `scan_ring_v2` 没有只把状态向量在末尾简单拼接，而是先编码成 context，再对扫描特征做 feature-wise modulation，这部分思路直接参考了 FiLM。

5. Wenyuan Zeng, Wenjie Luo, Simon Suo, Abbas Sadat, Bin Yang, Sergio Casas, Raquel Urtasun. *End-To-End Interpretable Neural Motion Planner*. CVPR 2019.
   链接：<https://openaccess.thecvf.com/content_CVPR_2019/html/Zeng_End-To-End_Interpretable_Neural_Motion_Planner_CVPR_2019_paper.html>
   对应关系：这次 break change 的整体方向不是继续把问题当“图像分类”做，而是更接近自动驾驶 / 运动规划中的“传感输入 + 低维控制”思路；尤其是把观测压到更接近传感环扫描、把重点放在控制稳定性而不是重建局部地图。

6. 另外，本项目当前使用的是“Minecraft 冰船控制”这一强约束任务，所以最终实现只借鉴了上述论文中的局部思想：
   - 没有复刻它们的完整任务定义；
   - 没有照搬它们的原始网络结构；
   - 也没有引入额外的多传感器、高清地图或监督标签流水线。
   当前代码中的结构调整，本质上还是围绕本项目自己的 Java 物理模拟器、环形距离观测和 PPO 训练链路做的工程化改写。
