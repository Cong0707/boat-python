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

- 正奖励：前进距离、沿赛道方向速度、靠近中线。
- 负奖励：撞墙、反向、停止、原地转圈、朝向偏离赛道方向、掉头。
- 当前训练目标优先级已经明确偏向“先学走线”，不是先追求极限速度。
- `heading_penalty` 现在按“船头和赛道前进方向的对齐度”计算：
  - 朝向前方时惩罚最小。
  - 偏到侧面时惩罚明显增加。
  - 背向赛道时惩罚最大。
- `u_turn_penalty` 专门负责惩罚掉头。
- `straight_turn_penalty` 会在“当前位置仍然属于直道”时生效：
  - 根据局部中心线转角判断是不是还在直道。
  - 如果这时仍然有转向输入，或偏航角速度过大，会按沿赛道前向速度额外惩罚。
- `spin_penalty` 不再只是简单看角速度，而是同时看：
  - 总速度
  - 沿赛道前进速度
  - 实际前进距离
  - 是否是纯转向输入
  - 连续空转 tick 数

调试信息里现在会额外提供这些字段，方便看奖励有没有真正生效：

- `progress_delta`
- `forward_speed`
- `center_distance`
- `heading_alignment`
- `heading_error_deg`
- `spin_ticks`
- `straight_turn_penalty`
- `track_turn_angle_deg`

### 控制语义

- 控制已经按 Minecraft 直觉对齐：
  - `W` 前进
  - `S` 后退
  - `A` 左转
  - `D` 右转
- 这一点和更早那版相反。旧 checkpoint 在反向转向语义下训练出来后已经不再兼容，应删除后重新训练。

### 观测与预览

- 模型输入仍然是局部 patch 观测，不是整张地图。
- 当前局部观测已经改成 `8x8` 区块网格。
- 每个观测格覆盖 `16x16` 个世界格，用来给模型更大范围的前方路线信息。
- 观测总通道仍然是 `6` 个：
  - 前 `5` 个通道仍然是地块/检查点/终点覆盖信息。
  - 第 `6` 个通道现在专门写入“路线引导强度”，按该位置到中心线的距离衰减。
- 这样做的目的，是在不改网络主干参数形状的前提下，优先把“哪里是赛道主路线”直接喂给模型。
- Java 侧局部 patch 现在对每个格子做 `2x2` 子采样平均，斜墙不会再像早期那样完全是硬楼梯块。
- 训练页和交互页的“观测窗口”显示逻辑已经统一：
  - 不再直接显示一块低像素小屏幕。
  - 改成“局部地图裁片 + 采样窗口姿态”的旋转视图。
  - 地图和采样窗口一起转，方向和实际控制一致。
- 这个观测窗口是为了帮助你理解 agent 当前看到的位置与方向，不等于把模型输入直接升级成高清地图。
- 实时预览和交互调试页都会从模拟器状态里读取：
  - `observation_cell_world_size`
  - `observation_layout=8x8_chunks_route`
- Python 训练循环已经移除了给预览/回放做“整批观测 clone”的旧写法。
  现在只会复制预览环境自己的那一小块观测，减少无意义的 CPU 抖动。

### 并行模型与 GPU

- 训练器现在支持在一轮训练里同时维护多个独立策略模型：
  - 每个模型都有自己的权重、优化器和 checkpoint。
  - Python 会把模拟器返回的 `batch_size` 环境切成多份，分别交给不同模型采样和更新。
- 多模型模式现在按 `cohort` 同步重开：
  - 同一个 slot 上的多模型会同时起跑。
  - 先结束的模型不会立刻 reset，而是停在终点状态等待。
  - 直到同组最后一个也结束，这一组才会一起 reset 再开下一轮。
- 对应参数：
  - `--model-count`：并行模型数
  - `--hidden-size`：策略隐层宽度
  - `--encoder-dim`：卷积/状态编码宽度
- checkpoint 保存规则：
  - 现在无论单模型还是多模型，磁盘里都只保留一个最新文件：`checkpoints/boat_policy_latest.pt`
  - 单模型训练时，这个文件就是当前最新策略。
  - 多模型训练时，其它模型只保留在内存里；周期保存会覆盖当前最新策略，训练结束或手动停止时会再用本轮收益最高的冠军模型覆盖一次。
- `--resume-latest` 现在优先恢复 `checkpoints/boat_policy_latest.pt`。
  - 如果根目录还没有这个文件，但目录里存在旧版多模型子目录，训练器才会回退到兼容旧格式的公共快照恢复逻辑。
  - 如果目录里只有一个旧的单模型 checkpoint，而你现在把 `--model-count` 调大，训练器会把这个最新单模型 checkpoint 复制成整组模型的共同起点，再进入并行训练与冠军继承。
- checkpoint 恢复时，`grid_size` 不再作为硬性阻断条件。
  只要 `grid_channels`、`state_features`、`action_space` 和模型宽度仍然匹配，就可以在新的 `8x8` 区块观测下继续沿用旧权重。
- 需要注意：
  - “10 个模型并行”本身不等于 GPU 一定满载。
  - 真正决定 GPU 工作量的是“总样本量 + 模型宽度”。
  - 如果 Java 端还是默认 `--batch-size 32`，那 `10` 个模型只是在切分这 `32` 个环境。
  - 如果你希望 10 个模型都各自拿到足够环境，Java 模拟器启动时要把 `--batch-size` 一起拉高。
  - Python 侧现在已经把实时预览改成按需构造并后台发布，`population` 也只发送地图预览真正需要的精简状态，固定卡顿会比旧版明显减轻。
  - 当前默认模型已经升级为轻量 `CNN + Transformer` 混合编码器：
    - 卷积分支负责提取局部冰道几何。
    - 小型 token mixer 负责聚合 `8x8` 观测里的全局路线关系。
    - 新训练默认宽度也下调到了 `160 / 80`，优先换取更高吞吐。
  - 旧 checkpoint 会继续按老的 `conv_v1` 架构恢复，因此你仍然可以接着训当前模型，不会因为这次换主干而直接失效。
  - 更早那批 LSTM checkpoint 仍然不能继续复用。
  - 当前默认 `ppo_epochs` 已经从 `4` 下调到 `2`，优先换取更短的优化停顿和更高的实时吞吐。
  - 当前 PPO 更新会先剔除“同组里已经结束、但还在等其他模型一起重开”的无效样本，再做前向和反向；并行模型越多，这条优化越重要。
  - 每轮 PPO update 结束后，训练器会选出最近表现最好的模型，把它的参数、优化器状态同步给其它模型，作为下一轮并行采样的共同起点；日志里的 `inherit_best=` 就是这一轮继承来源。
  - rollout 现在会在达到最小步数后，按当前仍在活动的环境占比自适应提前收尾，不再把 update 的后半段全部浪费在等待帧上。
  - 当一轮 update 的 `valid` 明显偏低时，PPO 会自动减少实际 epoch 数，优先缩短冻结时间，避免对少量有效样本反复回放。
  - `--rollout-steps` 现在默认走自动值：单模型仍偏向较长 rollout，多模型尤其是 `8+` 模型时会自动缩短，优先把“跑一阵卡一下”的冻结窗口压短。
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
- 训练页地图下方会直接显示 `前端版本` 和 `同组快照`，方便确认当前标签页到底是不是新版脚本。
- 训练页实时预览轮询已经提高到接近后端发布频率；如果你改了前端后仍觉得不连贯，先确认标签页已经强刷到最新版脚本。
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
4. 设置训练更新数、checkpoint 目录、回放保存间隔。
5. 点击“开始训练”。

训练页会显示：

- 当前赛道地图预览
- 当并行模型数大于 1 时，地图预览会同时画出每个模型的一条代表船
- 已经结束但还在等待同组最后一个结束的船，会保留在地图上并以等待重开的状态显示
- 如果多条船在预览中真实位置完全重叠，前端会自动做可视化展开，避免你只看见一个点
- 地图下方的 `同组快照` 面板会直接列出当前前端版本、同组可见模型数、等待重开的模型数，以及 `M1:运行` 这类同组状态摘要
- 当前观测窗口
- 训练实时状态
- 最近一次保存的回放摘要
- 当前训练日志
- 当前预览对应的模型编号（当并行模型数大于 1 时）

## 交互调试

打开 `interactive.html` 后：

1. 选择赛道来源和网络配置。
2. 点击“开始”。
3. 聚焦页面后使用 `W / A / S / D` 控制小船。
4. 按 `R` 可以直接重置当前交互会话。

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

如果你刚修改过控制语义、动作语义、观测通道数、状态特征数或模型宽度，建议不要继续复用旧 checkpoint，先清空 `checkpoints/` 再重新训练。

如果你只是把局部观测从旧版小格改成当前 `8x8` 区块路线观测，或者只是继续调奖励权重，当前版本已经允许继续沿用旧 checkpoint 做后续训练。

如果你希望手动训练仍然把实时预览和回放发回到已经打开的工作台页面：

```powershell
python .\train.py `
  --track .\examples\oval_track.json `
  --net-profile .\examples\net_profile_low_latency.json `
  --host 127.0.0.1 `
  --port 45999 `
  --model-count 10 `
  --hidden-size 160 `
  --encoder-dim 80 `
  --checkpoint-dir .\checkpoints `
  --workbench-url http://127.0.0.1:8765
```

如果你准备同时训练 10 个模型，建议 Java 端不要继续用默认 `batch_size=32`。
无论你是用 IDEA 直接运行，还是自己写启动命令，都建议把模拟器的 `--batch-size` 一起调大，例如调到 `320`，这样 10 个模型才不是去争用同一小批环境。
如果你现在把 Java `batch_size` 设到了 `256` 或更高，而网页里仍然出现“运动一会固定卡一下”，先看训练日志里的 `valid=` 和 `ppo=`：

- `valid` 很低，说明大量样本都耗在同组等待重开上，当前版本已经会跳过这些无效样本，不再继续浪费 GPU。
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
