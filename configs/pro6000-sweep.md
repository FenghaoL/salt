# PRO6000 微批和梯度检查点测试

提交脚本：`scripts/benchmark_pro6000_sweep.sbatch`。使用已验证的Blackwell环境、单RTX PRO6000、4CPU、64GiB主机内存，时限4小时，开始/结束/失败邮件到bcsu@umich.edu。

使用Bridge27575数据、同一冻结Bridge RVQ、全参数VLM、BF16和原学习率，从基础VLM初始化每一组，保持全局batch128。不会修改正式run、加载正式训练检查点续训或保存测试权重。

10组：微批8/16/32/64/128，各自梯度累积16/8/4/2/1，LLM梯度检查点开启/关闭。不开启96微批。其他数据和模型设置来自正式run.json。

每组独立进程，默认预热3次完整参数更新、计时10次。计时包含读取/预处理/动作编码、前向、反向、梯度累积、裁剪与AdamW更新，并在开始/结束同步CUDA；不计模型加载。显存记录PyTorch peak allocated和peak reserved，包括预热时分配的优化器状态，不能视为nvidia-smi整卡总占用。

CUDA OOM记录为oom，子进程退出后自动测试下一组；超时/其他进程异常单独记录，不假称CUDA OOM。每组最长900秒，父进程连续写summary.json、summary.csv、summary.md。进程日志、逐步耗时和loss保存在各case子目录。

最快优先：summary分别列fastest、highest_memory_use，以及在peak reserved不超过GPU总显存90%的配置中选出的最快recommended_with_10pct_memory_headroom。如果没有满足余量的成功配置，推荐字段回退至最快成功配置，需要结合实际峰值审阅。显存占满不是本身的优化目标，其他输入长度仍可能改变峰值。

提交：

```bash
cd /home/bcsu/cs595final/salt
sbatch scripts/benchmark_pro6000_sweep.sbatch
```

输出：

```
logs/pro6000-sweep-JOB_ID.log
outputs/pro6000-sweep-JOB_ID/summary.md
outputs/pro6000-sweep-JOB_ID/summary.csv
outputs/pro6000-sweep-JOB_ID/summary.json
```

允许直接调整测量长度，例如通过sbatch脚本最后的命令追加 `--steps 20 --warmup 5`；已提交的Slurm脚本不会随本地文件改变。
