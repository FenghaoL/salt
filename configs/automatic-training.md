# MiniVLA 自动续训（单张 A40）

入口：`scripts/train_chain.py`。正式运行目录：

```
/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge_vq_minivla
```

当前实现为独立的单 GPU 训练器，使用已准备好的 MiniVLA 基础 VLM、Stanford Bridge VQ tokenizer 和 Bridge 训练集。VQ tokenizer 冻结；它是论文讨论的 reconstruction-only 基线，不是 SALT language-aligned tokenizer。没有使用上游只保存模型权重的 FSDP 恢复逻辑。

## 启动及控制

下面的正式运行已初始化，尚未提交完整训练。启动一次即可，之后的作业由计算节点提交，关闭登录终端不影响续训。

```bash
cd /home/bcsu/cs595final/salt
source scripts/env.sh
RUN=/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge_vq_minivla
python scripts/train_chain.py start --run-dir "$RUN"
```

```bash
# 读取本地状态文件，不查询调度器
python scripts/train_chain.py status --run-dir "$RUN"

# 当前 optimizer update 完成后保存；不再自动提交下一份作业
python scripts/train_chain.py pause --run-dir "$RUN"

# 暂停作业退出后，清除暂停标记并提交续训
python scripts/train_chain.py resume --run-dir "$RUN"
```

如果当前作业还在排队，pause 会让它启动时直接退出。如果它正在保存，则保存完成后停止续提。resume 检测到仍在运行或排队的作业会拒绝重复提交；等它退出后再 resume。

## 正式运行设置

| 项目 | 默认值 |
| --- | --- |
| Account / partition | `cse595f26_class` / `spgpu` |
| GPU | `gpu:a40:1` |
| 每份作业时限 | 4 小时 |
| 提前停止并开始保存 | 剩余 600 秒 |
| Batch | microbatch 2 × gradient accumulation 64 = 128 |
| 目标 | 15,000 optimizer updates |
| 定期完整检查点 | 每 100 updates |
| 检查点保留 | 最近 2 份已提交的完整状态 |
| 自动续提上限 | 一条链最多 32 份作业 |

每份作业请求 `--signal=B:USR1@600`。监督进程另外读取一次 Slurm EndTime，以本地时钟监测保存时间；不循环查询调度器。收到提前通知后，完成当前完整 optimizer update、清空梯度，再保存。这样不用保存半个梯度累积周期，实际开始保存可能比通知晚一个 update。Slurm 提前通知本身也可能稍早到达。

保存成功且还未达到目标时，提交一份 `afterok:<当前jobid>` 的后继作业，然后当前作业正常退出、释放 GPU。后继需要重新排队，可能分配到另一台 A40 节点。提前两小时结束也会立即释放资源；如果是训练目标完成，不会再提交新作业。如果是时间分段且自动续提开启，则提交下一份；手动 pause 和异常退出都会停止续提。

## 保存内容及恢复保证

同一事务目录包含模型、AdamW 参数与动量、学习率调度器、global step、samples seen、Python/NumPy/PyTorch CPU/CUDA 随机状态、冻结 VQ 状态，以及 TensorFlow 输入迭代器（含 shuffle 缓冲和读取位置）及其 RNG。使用 BF16，不使用 GradScaler。模型在完整 update 后保存，没有未应用的梯度。

检查点目录写完并 fsync 后原子更新 `latest.json`，随后才删除更旧的检查点。写入失败不会覆盖上一份完整检查点。恢复时校验训练配置、关键源文件、框架版本、统计文件及 tokenizer 权重指纹，严格加载模型、优化器和输入迭代器。更改这些内容需要新运行目录，不要在旧检查点上直接改训练配置。

`metrics.jsonl` 是审计日志；异常退出后从上一份检查点恢复时，可能保留回滚区间内已记录的 step，分析时应按恢复边界处理，而不是把日志条数当作最终训练步数。`latest.json` 和检查点中的 global step 是已保存进度。

正常暂停/时间分段精确恢复已保存状态；断电、OOM 或硬时限强杀只能恢复最近一次成功检查点，不能保证保存尚未提交的进度。10 分钟为保存预留时间，不是存储故障下的无限保证。CPU 测试验证了逐位一致；不同 GPU 节点的浮点计算不能据此保证逐位一致。

所有运行状态和大型检查点放在 SI630 scratch，避免占用 home 或已满的 595 文件配额。实测单份完整检查点约 13.9 GiB；保留两份约 27.8 GiB，写新检查点时会暂时同时存在第三份。此路径在主机上也会显示为 `/gpfs/accounts/si630w26_class_root/...`，两者指向同一位置。

## 验证入口

```bash
python scripts/test_train_chain.py
sbatch --wait scripts/verify_resume.sbatch
```

`outputs/resume-equivalence-result.json` 记录连续训练与中断续训的模型、优化器、调度器、RNG、loss/LR 和未来输入顺序一致性结果，以及检查点写入失败和配置不兼容测试。

真实 Slurm 截止时间测试目录：`outputs/resume-tests/deadline-chain-v1`。真实 MiniVLA A40 状态恢复测试目录：`/scratch/si630w26_class_root/si630w26_class/bcsu/salt/resume-tests/minivla-state-v1`。汇总见 `outputs/automatic-resume-validation.json`。

Slurm 信号和作业依赖语义：[官方 sbatch 文档](https://slurm.schedmd.com/sbatch.html)。
