# 已训练 MiniVLA 的仿真评测

正式训练完成：15,000 optimizer updates，1,920,000 个样本，最终 checkpoint 为
`step-00015000-0f2899af`。训练目录：

```
/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge_vq_minivla
```

训练 loss 不是机器人任务成功率。主要指标采用 SimplerEnv 预打包 visual matching 环境的四个 WidowX 任务成功率：spoon on towel、carrot on plate、stack cube、eggplant in basket。

当前选定设置：BridgeV2 原始 `train` 训练、原始 `val`（6,872 条轨迹）离线验证；仿真使用四任务各24回合，执行完整8步动作块后重新规划。数据划分按用户指定使用数据集自带划分，不使用论文的筛选后划分。模型仍是 reconstruction-only VQ-VAE baseline。

## BridgeV2 离线验证

```bash
cd /home/bcsu/cs595final/salt
sbatch scripts/validate_bridge_val.sbatch
```

默认读取 `val` 全部6,872条轨迹，确定顺序、不shuffle、不repeat，使用已冻结的训练集归一化统计，绝不使用val重新拟合归一化。每条轨迹都计入扫描数；与训练监督条件一致，空指令帧不计入loss/准确率，另外报告跳过帧数和无监督帧的轨迹数。

指标为teacher-forced验证交叉熵（包括动作及停止tokens）、仅动作tokens的准确率、7个动作码全部匹配的比例，以及真实完整动作块的VQ重建L1。完整码组匹配依然是离线序列指标，不是机器人任务成功率。准确率使用正确对齐的视觉前缀和文本标签，不把teacher forcing结果称为自由生成动作成功率。离线验证与机器人仿真成功率分开报告。

当前全量验证作业65511437申请单张V100、4 CPU、48G主存，以FP32、batch2运行，最长4小时，提前10分钟通知。离线验证不创建仿真渲染器。模型只读，每完成一条轨迹保存累计指标和下一条轨迹位置；如未完成可重新提交同一命令继续，已完成轨迹不重复计分，不需要保存另一份大模型检查点。输出：

```
/scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge_vq_minivla-val6872-v100-fp32
```

其中 `progress.json` 是累计进度，`summary.json` 为指标汇总。只有 `scope=full_val`、`complete=true` 且 `completed_trajectories=6872` 才表示完整验证完成。`--max-episodes` 仅用于短测试，会标记为 `test_subset`，不能当成完整验证。

## 提交正式评测

```bash
cd /home/bcsu/cs595final/salt
sbatch scripts/eval_minivla_simpler.sbatch
```

旧版仿真作业65503005已完成96回合，成功0次，原始结果保留在 `eval/bridge_vq_minivla-24-openloop8-cpu-v100`。发现旧脚本未覆盖环境注册的60/120步TimeLimit，尽管protocol写max_steps=150，实际前三任务60步、茄子120步即截断。新版通过gym.make显式设置150步并断言环境生效，增加结束原因、TCP位姿记录，改用新目录和protocol_version=2，禁止混入旧记录。150是本项目声明的上限，论文未明确公布；尚不能认定提前截断是0成功率的唯一原因。

新增回归测试已验证注册为60步的环境实际在150步才截断。真实勺子回合65505307已运行150步、19次规划，仍失败，且19次规划输出同一组tokens。初始图像下自定义缓存生成、HF生成和无缓存生成的tokens完全一致；所以时限错误不是目前已证实的唯一原因。

CPU离线诊断65505524扫描8条val轨迹、220个带指令帧：动作token准确率8.506%、监督token交叉熵3.5196、真实完整8步chunk的VQ重建L1为0.08192。它是小样本诊断，不是全6,872轨迹验证或论文离线指标的严格复现。当前建议先检查策略训练和数据条件化，而不是直接重跑全部96回合或启动重训。诊断记录见 `outputs/eval-zero-success-diagnostic.json`。

当前默认是单张 V100 负责 SAPIEN 渲染、16 个 CPU 核负责 FP32 模型推理、48G 主存、最长 4 小时；计费账户为 `cse595f26_class`。四元素数组每份对应一个任务，`%1` 限制同时只运行一份。此备选方案在短测试作业 `65494346` 中通过，完整回合耗时仍待验证。

已确认单卡 GPU 推理方案的问题：同一张 V100 上 PyTorch 模型和 SAPIEN 分别可启动，但同时使用会报 `vk::PhysicalDevice::createDeviceUnique: ErrorInitializationFailed` 或 `CUDA-capable device(s) is/are busy or unavailable`。节点查询显示 GPU 为 `Exclusive_Process`，符合两套运行库的 CUDA context 冲突现象；不是模型大小要求双卡。训练模型 strict 加载已通过。

双卡分离方案（`cuda:0` 推理，`cuda:1` 渲染）尚未验证：595 账户 `GrpTRES=gres/gpu=1`，申请两张 GPU 被 `AssocGrpGRES` 拒绝。若有允许双卡的计费账户，可以另行验证：

```bash
sbatch --account=可用账户 --gres=gpu:v100:2 scripts/eval_minivla_simpler.sbatch \
  --policy-device cuda:0 --dtype fp16 \
  --output /scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge_vq_minivla-final-dual-v100
```

默认每任务 24 回合，四任务共 96 回合。每个任务使用相同的固定种子1000–1023，每回合最多150个控制步，并显式覆盖Gym环境时限。成功、terminated或truncated时记录具体结束原因。直接读取最终完整检查点，只加载模型和 VQ 状态，不加载 AdamW；不会修改训练检查点。

如需邮件提醒，在 sbatch 文件的 `#SBATCH` 区域添加 `--mail-user=你的邮箱` 和 `--mail-type=BEGIN,END,FAIL`；评测脚本的通知独立于训练脚本设置。

## 结果与视频

默认输出目录：

```
/scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge_vq_minivla-24-openloop8-h150-v2
```

每个任务目录保存：`protocol.json`、每回合 `episode-XXXX.json`、动作和 token 记录 `actions-XXXX.json`、前 5 个回合的视频，以及任务 `summary.json`。Slurm 日志位于 `logs/minivla-eval-<arrayjobid>_<taskindex>.log`。

在登录节点汇总，不需要 GPU：

```bash
source scripts/env.sh
python scripts/summarize_minivla_eval.py \
  --output /scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge_vq_minivla-24-openloop8-h150-v2
```

汇总包含每任务成功数/回合数、成功率、95% Wilson 区间、总体成功率和是否已全部完成。任务 `info['success']` 才算成功，不把一般终止或截断当作成功。固定 24 回合时每任务成功率的分辨率约为 4.17%；一次小样本测试不能代表正式成功率。

如果评测超时，已完成的回合会保留；用同一命令重新提交会跳过它们，从未完成的回合继续。不允许同一输出目录混用不同 checkpoint、精度、回合数或协议。若要先运行 5 回合预评测，用独立目录：

```bash
sbatch scripts/eval_minivla_simpler.sbatch \
  --episodes-per-task 5 \
  --output /scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge_vq_minivla-pilot5-openloop8-cpu-v100
```

## 动作接口及结果解释

模型使用训练时同样的 Qwen prompt 和图像 transform，无 center crop。每次规划贪心生成7个RVQ tokens，调用VQ decoder取出完整的8×7动作块，连续执行8个不同的预测动作，再重新观察和规划；不是把第一步重复8次。成功、终止、截断或达到回合步数上限时立即停止执行剩余动作。动作token计数按规划次数计算，而不是按控制步数计算。前 6 维使用本次训练集 q01/q99 反归一化，gripper 保留训练时尺度，再按上游 Simpler 转换将 Euler 角变为 axis-angle、gripper 映射到环境范围。非法动作 token 按上游逻辑裁剪，同时记录 invalid token rate，便于检查模型是否正常输出动作。

默认备选方案使用 CPU FP32 推理。双卡 GPU 推理可指定 FP16 autocast（V100 不支持原生 BF16）；若出现非有限 logits，应在新输出目录改用 FP32 排查。模型载入是 strict state_dict 加载；不会把基础 VLM 权重当成已训练策略。

当前策略是 Stanford Bridge reconstruction-only RVQ tokenizer 的 MiniVLA 基线，没有训练 SALT language-aligned tokenizer。此脚本评估当前模型，不应将其结果标成 SALT 结果或未经协议对齐直接与论文表格作严格复现比较。图像预处理保持这次自定义训练的一致性，与上游 Simpler helper 的两阶段 Lanczos resize 不完全相同。

参考：[MiniVLA 官方 Simpler 评测入口](https://github.com/Stanford-ILIAD/openvla-mini/blob/main/experiments/robot/simpler/run_simpler_eval.py)、[SimplerEnv 官方项目](https://github.com/simpler-env/SimplerEnv)。

完整离线验证已提交：作业65511437，目标6,872条val轨迹，未启动新的仿真评测。提交配置记录为 `outputs/full-val-submission.json`。若达到时限仍未完成，重新提交 `sbatch scripts/validate_bridge_val.sbatch`，会从已提交的累计进度继续。
