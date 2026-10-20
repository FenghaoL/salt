# SALT：独立方法复现

这是 [Lost in Reconstruction: Aligning Action Representations with Language in Vision-Language-Action Models](https://arxiv.org/html/2608.10484v1) 的**独立重新实现**，不是作者发布的官方代码，也尚未复现论文的 71.9% 成功率。

工作日期：2026-10-19。所有文件位于 `/home/fenghao/workspace/salt-reproduction`，与 FastWAM 隔离。

## 先看这里

- [工作记录与验证结果](docs/WORKLOG_ZH.md)：已经做了什么，哪些结果只是 smoke test。
- [论文方法、资源和复现差异](docs/REPRODUCTION_SPEC_ZH.md)：论文明确给出的参数，以及本实现自行选择的部分。
- [使用、修改与队友交接](docs/USAGE_ZH.md)：从安装到训练、续训、诊断、仿真。
- [完整实验当前状态](artifacts/full/status.json)：后台进程阶段；`failed` 时查看对应日志。
- [来源与权重版本](sources/lock.json)：代码 commits、模型 revisions、仿真子模块版本。

## 当前可用流程

```text
BridgeV2 TFRecord
  → 校验 CRC / 取语言和动作 / reached-state 动作重标注
  → 按 episode 划分 / 仅训练集拟合归一化
  → 同结构 VQ 与 SALT tokenizer
  → 同一 miniVLA 基础 VLM 训练两套策略
  → 四个 SimplerEnv WidowX 任务，每次执行完整 8 步
```

SALT 的辅助目标是：把一次示范的所有量化动作块作为 soft prefix，让冻结的语言模型预测该示范的原始指令。不是给每个短动作块贴一个动词分类标签。

## 在当前机器上查看

```bash
cd /home/fenghao/workspace/salt-reproduction
.venv/bin/python scripts/status.py
tail -f artifacts/full/supervisor.log
```

完整流水线已启动，先等完整数据下载，随后运行两卡 VQ 与两卡 SALT；再分别训练两套 15,000-step miniVLA，最后各评估 96 次。所有训练均每 500 个 optimizer updates 保存完整状态。该流水线需要较长时间，当前阶段以 `status.py` 为准，不能把“已启动”当作“结果已复现”。

## 重跑最小实验

在新的机器上先执行 `bash scripts/bootstrap.sh`，再按使用文档准备 `data/bridge_smoke`。当前机器已经安装环境、下载模型和一份真实数据 smoke 集。

```bash
.venv/bin/python -m pytest -q
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_tokenizer.py \
  --config configs/vq_smoke.yaml --out artifacts/my_vq_smoke
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_tokenizer.py \
  --config configs/salt_smoke.yaml --out artifacts/my_salt_smoke
.venv/bin/python scripts/smoke_sim.py --out artifacts/my_sim_smoke
```

已有实验目录不会被训练命令静默覆盖。继续旧实验用 `--resume <run>/latest.pt`；修改实验条件请换输出目录。

## 结果应如何理解

现有 30-episode smoke 数据、100-step tokenizer、10-step miniVLA、每任务 8 步的 rollout 只验证工程链路。短 rollout 的 0/4 成功没有评估意义。正式报告请使用 `artifacts/full/*_rollouts/summary.json`，并同时报告本地数据数量、独立选择的配置和论文差异。

当前第一轮主线是 VQ vs SALT。FAST、视觉终态探针、策略输入 embedding 探针、真机实验不在这轮自动流水线内。
