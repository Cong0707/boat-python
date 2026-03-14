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

## 训练流程

1. 在编辑器中创建或修改赛道。
2. 打开训练页。
3. 选择赛道来源和网络配置。
4. 设置训练更新数、checkpoint 目录、回放保存间隔。
5. 点击“开始训练”。

训练页会显示：

- 当前赛道地图预览
- 当前观测窗口
- 训练实时状态
- 最近一次保存的回放摘要
- 当前训练日志

## 交互调试

打开 `interactive.html` 后：

1. 选择赛道来源和网络配置。
2. 点击“开始”。
3. 聚焦页面后使用 `W / A / S / D` 控制小船。
4. 按 `R` 可以直接重置当前交互会话。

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

如果你希望手动训练仍然把实时预览和回放发回到已经打开的工作台页面：

```powershell
python .\train.py `
  --track .\examples\oval_track.json `
  --net-profile .\examples\net_profile_low_latency.json `
  --host 127.0.0.1 `
  --port 45999 `
  --checkpoint-dir .\checkpoints `
  --workbench-url http://127.0.0.1:8765
```

## 评估与导出

评估：

```powershell
python .\eval.py `
  --checkpoint .\checkpoints\boat_policy_000100.pt `
  --track .\examples\oval_track.json `
  --net-profile .\examples\net_profile_low_latency.json `
  --record-path .\artifacts\episodes.json
```

导出 ONNX：

```powershell
python .\export_onnx.py `
  --checkpoint .\checkpoints\boat_policy_000100.pt `
  --output .\artifacts\boat_policy.onnx
```

## 备注

- 当前默认模拟器地址仍然是 `127.0.0.1:45999`。
- 工作台只会停止 Python 训练进程，不会停止 Java 模拟器。
- 训练预览和回放优先走内存 HTTP 回传；如果你手动运行训练脚本，也可以退回到 `artifacts/` 文件。
