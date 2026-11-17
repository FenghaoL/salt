# LIBERO-90 MiniVLA VQ h8 training

目标：150000 次 optimizer update；单 A40，全参数 BF16；microbatch 2，累积 128，global batch 256；lr 2e-5 constant，weight decay 0，clip 1。

从基础 VLM 新建，不继承 Bridge 策略权重。Tokenizer 为 Stanford-ILIAD/pretrain_vq 的官方 LIBERO h8、7组128码版本，固定 revision 30ef2227f97dde1abb6d522ea80af85384235008。

数据为 Linslab/VLA-OS-Dataset 的 LIBERO-90 RLDS 镜像，revision 618501fe6344049d55e7be5ae6ec66a471abc0bf，3921 trajectories。官方模型统计为3924 trajectories；不宣称逐字节复现。训练使用 train[:95%]，保留 train[95%:]，沿用上游无独立 val 时的划分。归一化由实际训练部分重新计算。单张外部图像，不使用 wrist 或图像历史。Shuffle buffer 4096（官方配置256000，为单进程内存和完整迭代器 checkpoint 大小做出的调整）。

数据和 run 分别位于：

```
/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets/libero_90/1.0.0
/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/libero90_vq_minivla_150k
```

准备脚本 `scripts/prepare_libero_training.sbatch`：计算统计 -> 检查8x7动作/VQ范围/TF迭代器恢复 -> 初始化并提交训练。任一步失败则停止，不会继续提交。

每段4小时，提前10分钟保存完整模型、优化器、随机状态、数据迭代器；成功保存后自动 afterok 续训。每100步保存，只保留最新2个检查点。最多512段作为意外循环上限。

查看本地状态（不查询调度器）：

```bash
cd /home/bcsu/cs595final/salt
python scripts/train_libero_chain.py status --run-dir /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/libero90_vq_minivla_150k
python scripts/libero_step_timing.py --run-dir /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/libero90_vq_minivla_150k
```

训练运行目录的 `metrics.jsonl` 每步记录 loss、seconds、GPU、峰值显存。`step-timing.json` 在前10步及之后每10步汇总最近100步的耗时，排除最初3步（已有足够数据时）。其小时估计仅计算训练更新，不包括排队、启动和保存时间。

暂停（当前完整 update 后保存）：

```bash
python scripts/train_libero_chain.py pause --run-dir /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/libero90_vq_minivla_150k
```

失败修复后或手动暂停后恢复：

```bash
python scripts/train_libero_chain.py resume --run-dir /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/libero90_vq_minivla_150k
```

恢复前不要修改已在run.json中记录哈希的训练源码或冻结数据统计/VQ权重。旧 Bridge 训练入口保持不变。
