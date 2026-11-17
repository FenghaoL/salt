# Bridge6400 PRO6000训练

数据来自上传6400.zip。train.jsonl SHA256为b1c0236115f59815f085bd6bc5fd17a814e00fa4cee87336542c4b12f311541c。6400条轨迹、230305标准化动作帧；全部为先前27575清单的子集。仍从已有Bridge TFDS按原始shard/record编号筛选，无需复制图像数据。

训练配置与Bridge27575保持相同的模型、原始Bridge冻结归一化、官方冻结Bridge RVQ h8、全参数BF16、lr2e-5 constant、weight decay0、clip1、seed7、shuffle4096、15000次更新、全局batch128。改变：数据子集6400；微批32/梯度累积4；关闭LLM梯度检查点；CPU申请及程序线程数2。GPU为RTX PRO6000 Blackwell；主机内存64GiB；每段4小时、提前120秒保存、每100步检查点、只保留最新2份，自动续训，邮件BEGIN/END/FAIL到bcsu@umich.edu。

从基础VLM初始化独立run，不继承之前训练的策略权重。原Bridge27575和LIBERO的文件均不修改。验证仍为原Bridge val6872，上传包没有它声明的1024条validation.jsonl。

准备任务：`sbatch scripts/prepare_bridge6400_training.sbatch`，逐条核验成功后初始化并启动GPU训练。如已提交不要重复执行。

运行目录：

```
/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_vq_minivla_15k
```

查看状态：

```bash
cd /home/bcsu/cs595final/salt
python scripts/train_bridge6400_chain.py status --run-dir /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_vq_minivla_15k
tail -F /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_vq_minivla_15k/metrics.jsonl
```

第一步更新后才生成metrics.jsonl。每步记录seconds和显存峰值；每10步更新step-timing.json。使用libero_step_timing.py通用工具可读取秒/step统计。2CPU能否维持原测速需以新run实测为准。

暂停/继续：train_bridge6400_chain.py的pause/resume子命令，传入同一--run-dir。准备完但未提交时可运行bash scripts/start_bridge6400.sh；该脚本也可以恢复已暂停run，存在活动作业时拒绝重复提交。

15000x128=1920000次样本使用，按230305帧粗算约8.34个等效epoch（过滤空指令后可能略变）。


后续新实验的保存余量已调整为600秒（10分钟），替代此前120秒。新run初始化默认值和start_bridge6400.sh显式参数均已同步；已有run需单独修改slurm.stop_before，不能仅依赖脚本默认值。Slurm信号与本地截止时间均由此值生成。
