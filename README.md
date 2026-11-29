# MiniVLA：BridgeV2训练与WidowX评测

本项目提供MiniVLA在BridgeV2子集上的训练、完整状态续训、学习率实验和SimplerEnv WidowX仿真评测。动作tokenizer采用冻结的VQ-VAE，每次预测并执行完整8步动作块。

可以直接查看和分析已发布结果；也可以在准备好数据、模型和个人机器配置后，用统一入口提交完整Great Lakes实验。正式流程为训练15000步、最终离线验证、四任务96回合仿真和结果汇总。

## 快速开始

```bash
git clone --branch greatlakes-experiments --single-branch https://github.com/FenghaoL/salt.git
cd salt
python verify_bundle.py
python unpack_data.py
```

仓库为私有仓库，需要访问权限和GitHub认证。校验、解压及读取结果只需要Python3，不需要GPU。

- [实验结果汇总](results/SUMMARY_ZH.md)
- [SALT tokenizer、确定性配置与最新对照](tokenizer/README.md)
- [汇总CSV](results/summary.csv)和[逐回合结果](results/episodes.csv)
- [训练曲线](results/training/)与[验证结果](results/validation/)

重新绘图：

```bash
python -m pip install numpy matplotlib
python plot_bundle_results.py
```

![结果总览](results/figures/final-results.png)

## 运行27575余弦实验

完整步骤见[运行指南](runner/USAGE.md)。以下命令面向Great Lakes + Slurm，首次需准备环境和输入。

### 1. 安装环境并准备输入

```bash
export SALT_WORK=/your/project/work
SALT_SETUP_PYTHON=python3.10 bash setup.sh --work "$SALT_WORK" --profile training
cp runner/configs/machine.example.json runner/configs/machine.local.json
```

安装脚本获取固定版本的公开依赖并创建独立训练/仿真环境。编辑`machine.local.json`，填写自己的路径、Slurm账户和通知邮箱。

需要另行准备BridgeV2 TFDS、原27575子集选择清单、全训练集归一化统计、MiniVLA基础VLM、Bridge VQ-VAE和WidowX仿真资产。仓库不包含原始数据、子集清单或训练权重；安装环境不等于这些输入已齐全。清单要求见[子集说明](configs/subsets/README.md)，第三方代码版本见[依赖清单](dependencies/upstream-commits.json)。

### 2. 检查和短测试

```bash
bash run.sh check --machine runner/configs/machine.local.json
bash run.sh smoke --machine runner/configs/machine.local.json
```

`check`检查环境、文件和子集校验值；CPU smoke验证保存恢复后的样本顺序和训练loss。

首次在新机器上运行时，再做真实模型GPU短测试（会申请计费资源）：

```bash
bash run.sh smoke --gpu --machine runner/configs/machine.local.json
```

该测试只训练4步，在第2步保存并恢复，再运行1回合WidowX，不是正式成功率评测。

### 3. 一条命令提交完整流程

```bash
bash run.sh experiment \
  --machine runner/configs/machine.local.json \
  --config runner/configs/bridge27575_cosine.json
```

| 设置 | 默认值 |
|---|---|
| 训练数据 | BridgeV2的27575条轨迹子集 |
| 训练步数 | 15000次优化器更新 |
| batch | 128＝微批32×累积4 |
| 学习率 | 前10000步2e-5；后5000步余弦降至1e-5 |
| 保存 | 每500步；保留最近两份完整检查点 |
| 作业续训 | 4小时时限，提前10分钟保存并自动提交下一段 |
| 最终验证 | 固定的3072个验证动作块 |
| 仿真 | WidowX四任务各24回合，8步动作块，每回合最多150步 |

训练使用PRO6000 Blackwell，仿真使用CPU FP32推理和单V100渲染。账户、分区、CPU、内存、时限和邮箱均在机器配置中指定。先加`--dry-run`可检查计划，不申请GPU。

### 4. 查看、暂停和续训

```bash
bash run.sh status --run-dir /path/to/run
bash run.sh pause --run-dir /path/to/run
bash run.sh resume --run-dir /path/to/run
```

`status`只读取文件，不轮询Slurm。正常完成的阶段会自动串行接续；OOM、程序错误或TIMEOUT会停止自动链，诊断后再显式恢复。十分钟保存余量不能保证覆盖长时间存储故障。

## 目录

```text
run.sh / setup.sh           统一运行和安装入口
runner/
  cli.py                    配置、检查、调度与流程控制
  configs/                  机器模板和实验配置
  runtime/                  新流程使用的训练、验证和评测实现
  requirements/             训练/仿真安装依赖
  tests/                    配置、续训及调度测试
  USAGE.md                  详细运行指南
results/                    已完成实验的曲线、指标和768回合结果
scripts/                    历史实验脚本快照
configs/                    历史配置和说明
dependencies/              上游代码版本
```

新实验使用`run.sh`和`runner/`；根目录`scripts/`保留历史脚本，其中仍有原机器路径和历史初始化逻辑，不作为新的通用入口。

## 结果与复现边界

- 数据集选择、统计文件、模型、软件版本及训练参数会被记录和校验，不依赖作者的历史`run.json`。
- 同一运行的完整检查点包含模型、AdamW、调度器、随机数和TF数据迭代器。允许内容相同的模型/配置文件变更物理路径；TFRecord路径在续训时须保持可用。
- 6400的A/B/C/D使用同一10000步检查点。27575两次实验的微批、梯度检查点和CPU配置也不同，不能把差异全部归因于学习率。
- 训练loss、验证CE和仿真成功率是不同指标。每模型仅96回合，少量回合的差异不代表稳定优势。
- 本项目的结果属于MiniVLA + VQ-VAE baseline，不是SALT方法的官方实现或官方发布结果。
- 早期全Bridge记录使用不同环境时限，单独保存在`results/legacy_full_bridge.json`。

本入口首版针对已验证的Great Lakes硬件组合；环境安装脚本和GPU smoke的实际验证范围见[验证记录](runner/VALIDATION.md)。不宣称任意GPU、任意系统都已验证。
