# 运行27575余弦实验

这个入口面向Great Lakes + Slurm。先准备一次环境、数据和个人机器配置，再用一条命令提交完整流程。默认是15000步正式训练、最终固定子集验证、四任务各24回合WidowX评测，不在10000步暂停。首次使用先跑短测试。

## 1. 准备环境和数据

选一个自己有写权限且容量足够的工作目录：

```bash
export SALT_WORK=/your/project/work
```

查看安装计划（不安装）：

```bash
SALT_SETUP_PYTHON=python3.10 bash setup.sh --work "$SALT_WORK" --profile training --plan
```

安装已固定版本的第三方代码与两个独立Python环境：

```bash
SALT_SETUP_PYTHON=python3.10 bash setup.sh --work "$SALT_WORK" --profile training
```

这会联网下载公开依赖，需要Python3.10、git、网络以及足够空间。若系统没有名为python3.10的命令，先加载对应Python环境，或将SALT_SETUP_PYTHON设为实际Python3.10解释器的路径。已有同名依赖目录但commit不符时会停止，不会重置用户目录。训练环境为torch2.7.1+cu128，仿真环境为torch2.2.0+cu121；不安装旧flash-attn扩展。

以下文件需要自行从有权提供它们的来源获取，不会由安装脚本猜测或随机替代：

- BridgeV2 TFDS目录：`datasets/bridge_orig/1.0.0`。
- 原27575选择清单：JSON至少包含`num_selected`、`original_train_episodes`、`indices`。必须匹配实验配置记录的SHA256。
- 已冻结的原始全训练集归一化统计。
- MiniVLA基础VLM（包含`checkpoints/latest-checkpoint.pt`）及Bridge VQ-VAE（包含`config.json`、`checkpoints/model.pt`）。
- SimplerEnv WidowX资产；按固定版本上游说明准备到`sim_assets`目录。仅克隆代码不等于资产已齐全。

## 2. 配置自己的机器

```bash
cp runner/configs/machine.example.json runner/configs/machine.local.json
```

编辑`machine.local.json`，填写自己的Slurm账户、可选通知邮箱，核对所有路径、GPU分区、内存和时限。`${SALT_WORK}`在运行时展开；也可使用绝对路径或相对于机器配置文件的路径。虚拟环境Python路径会保留，不解析到基础Python。

实验设置位于`runner/configs/bridge27575_cosine.json`：前10000步恒定2e-5，后5000步余弦下降到1e-5，batch128=微批32×累积4，全参数BF16训练，shuffle4096。

检查环境和输入：

```bash
bash run.sh check --machine runner/configs/machine.local.json
```

查看正式流程和资源申请，不创建实验、不申请GPU：

```bash
bash run.sh experiment --machine runner/configs/machine.local.json --dry-run
```

`check`核对模块、版本、输入文件、选择清单SHA256和统计格式。它不会在登录节点加载大模型，也不能替代实际GPU/Vulkan兼容性测试。

## 3. 先做短测试

CPU测试实际保存并恢复优化器、随机数及TensorFlow数据迭代器，比较8步连续训练与中间恢复的loss和样本顺序：

```bash
bash run.sh smoke --machine runner/configs/machine.local.json
```

真实GPU短测试会申请计费资源：实际模型训练4步，在2步保存并换作业恢复，再评测1个WidowX勺子回合。它使用独立输出目录、缩小batch，不是论文实验或正式成功率：

```bash
bash run.sh smoke --gpu --machine runner/configs/machine.local.json
```

提交后通过终端输出和新目录`chain.json`查看当前job；不会一直轮询Slurm。`smoke-result.json`是CPU测试结果，GPU流程最终生成`summary.json`。

## 4. 一条命令提交正式实验

```bash
bash run.sh experiment \
  --machine runner/configs/machine.local.json \
  --config runner/configs/bridge27575_cosine.json
```

默认输出在`output_root/bridge27575_cosine`。若目录已存在，会拒绝覆盖；需要续训时使用`resume`，新实验则修改名称或指定全新`--run-dir`。

自动流程：

```text
训练到15000步
  ├─ 每500步保存；每次只滚动保留最近两份完整检查点
  └─ 单次作业临近时限，提前600秒保存并提交后续作业
          ↓
最终固定子集验证
          ↓
WidowX四任务依次评测（共96回合）
          ↓
summary.json
```

正常阶段之间通过afterok依赖串行提交。若OOM、程序错误或存储阻塞导致TIMEOUT，自动链会停止，检查点保留；检查日志后显式续训，避免无限失败重试。十分钟余量不能保证在长时间存储故障中保存成功。

## 5. 查看、暂停和续训

```bash
bash run.sh status --run-dir /path/to/run
bash run.sh pause --run-dir /path/to/run
bash run.sh resume --run-dir /path/to/run
```

`status`只读本地文件，不查询调度器。训练在当前更新后保存并暂停；验证或仿真在当前阶段完成后暂停。`resume`会检查是否仍有活动作业，防止重复提交。

迁移模型或Python环境路径后，可传入新的机器配置：

```bash
bash run.sh resume --run-dir /path/to/run --machine /path/to/new-machine.json
```

数据选择、归一化统计、基础模型、tokenizer、训练参数、软件版本和核心源码必须仍匹配。模型、统计、选择清单和Python路径可变化，内容SHA256不可变化；TF迭代器可能嵌入TFRecord路径，因此续训时data_root须保持可用且不自动迁移；不允许靠修改检查点指纹跳过检查。

## 输出

```text
run/
├── workflow.json       # 本次机器与实验配置
├── chain.json          # 当前阶段和Slurm任务号
├── logs/               # 作业日志
├── model/
│   ├── run.json
│   ├── metrics.jsonl   # 每步loss、实际学习率、样本摘要、耗时
│   ├── latest.json
│   └── checkpoints/    # 模型、AdamW、调度器、RNG、TF迭代器
├── validation.json
├── eval/               # 回合结果、动作记录和视频
└── summary.json
```

主机内存与GPU显存分开配置。当前参考流程使用PRO6000训练、CPU FP32推理+单V100渲染；没有声称已经支持任意GPU或PRO6000渲染。
