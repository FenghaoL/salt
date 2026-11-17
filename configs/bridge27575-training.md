# Bridge27575 训练

上传包 `27575.zip` 是筛选清单，不含实际图像/动作。清单有27575个不重复、来自原train的轨迹，标准化动作帧合计916084。已核验train.jsonl SHA256为25230874a53e37d086d813ad06d8a69f3c28bddd98bfa46a4eea87bc6e36f671，与subset.json一致。

通过原始shard编号和record编号映射到已有Bridge TFDS的全局轨迹位置；训练开始前，CPU核验任务须逐条比对metadata path、episode_id、标准化长度、指令文本，且核验TF迭代器保存恢复后的样本序列。不会访问清单中原作者的/nfs或/home路径；这些路径仅作为轨迹身份字符串使用。无需重新下载或复制约55GB数据。

训练：MiniVLA基础VLM初始化；冻结官方Bridge RVQ h8（7组、每组256码）；视觉、projector、Qwen全参数训练。RTX PRO6000 Blackwell，BF16，微批8/累积16，全局batch128，15000次optimizer update；lr2e-5 constant，clip1，weight decay0，seed7。

本次只替换训练轨迹集合，沿用旧Bridge运行的冻结full-train q01/q99归一化统计。上传subset.json另指向原作者的官方model statistics，本包不包含该文件；当前不声称与其数值逐项一致。

上传包记录val1024，但没有validation.jsonl。此实验仍使用原Bridge val6872作后续离线验证，训练不使用val。

原始Bridge、暂停的LIBERO和本次subset使用不同run目录。新目录：

```
/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge27575_vq_minivla_15k
```

CPU核验：

```bash
cd /home/bcsu/cs595final/salt
sbatch scripts/verify_bridge27575.sbatch
```

核验通过后提交正式训练：

```bash
bash scripts/start_bridge27575.sh
```

启动脚本会检查PASS报告与selection哈希，首次自动初始化；再次执行会拒绝重复提交活动作业。每段4小时、提前2分钟保存完整状态后自动续训；每100步保存，仅保留2份。开始、结束和失败发送邮件到bcsu@umich.edu。

状态与速度（只读文件，不查询Slurm）：

```bash
python scripts/train_bridge27575_chain.py status --run-dir /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge27575_vq_minivla_15k
python scripts/libero_step_timing.py --run-dir /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge27575_vq_minivla_15k
```

暂停：同一chain脚本的pause子命令；继续：resume子命令。两者均需--run-dir。记录源码/selection/statistics/VQ的哈希，修改它们后旧检查点拒绝恢复。

15000x128=1920000次样本使用，按916084帧粗算约2.10个等效epoch（实际须扣除空指令帧后再计算）。不能直接用LIBERO的测速作为Bridge训练实测速度。
