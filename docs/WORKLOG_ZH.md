# 工作记录与验收状态

日期：2026-10-19。这里记录已完成的检查和实际产物，不将后台计划标成已完成。

## 当前结论

核心端到端链路已经跑通：真实 BridgeV2 → VQ/SALT → 原生 miniVLA 训练 → 完整8步动作块 → 四个 SimplerEnv 任务。完整规模实验已启动后台 supervisor，**目前尚没有本地正式96-rollout结果，尚不能声称重现71.9%**。实时阶段以 `artifacts/full/status.json` / `scripts/status.py` 为准。

## 已完成工作

1. 阅读用户附件的 SALT 相关讨论，重新核对 arXiv 正文与附录、miniVLA、公开权重、Bridge TFDS、SimplerEnv 和相关研发仓库。将原文、模型 metadata、git/model版本留在 `sources/`。没有将相关仓库的分类/对比目标误认为生成式 SALT。
2. 在 workspace 下建立独立 repo，保留 FastWAM 已存在的修改。检查宿主机确认4张A100-SXM4-40GB可用。沙箱本身不暴露驱动，GPU实验在获准的宿主环境运行。
3. 建立本地隔离 `.venv`，下载 Qwen 0.5B、miniVLA base VLM、DINO/SigLIP、Stanford Bridge VQ参考。固定源 commits 与 model revisions。
4. 实现严格 CRC 的 TFRecord 读取、Bridge reached-state 重标注、spaCy动词处理、episode划分、训练集归一化、manifest/statistics/data哈希、JPEG归档与图像时间索引。
5. 实现同容量 residual VQ 和生成式 SALT；真实辅助LM被冻结，whole-episode soft prefix；明确保留给 encoder 与 codebooks 的语言梯度。
6. 实现单卡与torchrun DDP训练、梯度累积、optimizer-step预算、原子checkpoint、完整训练状态与每rank随机数恢复、数据/配置/实现版本校验。
7. 使用miniVLA原生Prismatic网络和基础视觉语言权重，训练独立动作策略；实现严格动作ID转换、完整块解码、8步队列、Euler→axis-angle与夹爪转换。
8. 安装SAPIEN/SimplerEnv，四任务reset/step/render输出PNG/MP4；训练策略驱动四任务的短rollout。
9. 编写可用的重建/码本/动词偏好诊断、nested-CV token/native probe、正式24×4 rollout脚本、后台完整流水线、单卡配置和Slurm模板。
10. 编写中文方法差异、使用与修改指南，保存所有实验日志、实际环境快照和上游lazy-RLDS patch。

## 实际验证结果

以下均为 smoke 或工程检查，不能与论文表格直接比较。

| 检查 | 实测 | 证据 |
|---|---|---|
| 首个真实Bridge shard | 108,381,239 bytes；过滤后30 episodes：train28/val2，8类 | `artifacts/prepare_smoke.log`、`data/bridge_smoke/dataset_report.json` |
| ZIP图像格式 | 单episode归档读取与动作索引一致，已用于两卡真实策略训练 | `artifacts/prepare_zip_smoke.log`、`artifacts/policy_zip_ddp_smoke.log` |
| VQ tokenizer | 100 updates；held-out L1≈0.24628 | `artifacts/vq_smoke/evaluation.json` |
| SALT tokenizer | 100 updates；held-out L1≈0.24741；Qwen冻结分支已使用 | `artifacts/salt_smoke/evaluation.json` |
| 真实LM语言损失单独反传 | encoder梯度范数≈4.47；codebooks≈19.27；LM trainable参数=0、LM有梯度参数=0 | `artifacts/alignment_gradient_check.json` |
| 单卡VQ连续 vs 中断恢复 | tokenizer、optimizer、scheduler和step逐项相同 | `artifacts/resume_verification/result.json`，最终版本另见 `resume_provenance_verification/result.json` |
| SALT恢复核验 | 含冻结LM的连续/恢复比较：tokenizer、optimizer、scheduler、step四项逐项相同 | `artifacts/salt_resume_verification/result.json` |
| 两卡VQ | 10 optimizer updates，完整状态保存 | `artifacts/vq_ddp_smoke.log` |
| 两卡SALT / global batch128 | 2 updates；第2步≈1.145s；rank0峰值≈1.44GiB | `artifacts/salt_ddp_batch128_smoke.log` |
| 原生miniVLA单卡 | 10 updates；action CE≈18.44→7.94；峰值≈7.92GiB | `artifacts/policy_vq_smoke/metrics.jsonl` |
| SALT配套miniVLA | 3 updates，action CE≈18.47→11.12；使用SALT checkpoint，未混用VQ策略 | `artifacts/policy_salt_smoke/metrics.jsonl` |
| 原生miniVLA两卡 | 2 updates正常，rank0峰值≈8.92GiB | `artifacts/policy_ddp_smoke/metrics.jsonl` |
| 正式策略batch128 / ZIP数据 | 2 updates；第2步≈3.04s；rank0峰值≈10.20GiB | `artifacts/policy_zip_ddp_smoke/metrics.jsonl` |
| 不冻结视觉的batch128 | 连续2 updates通过；第2步≈4.17s、峰值≈23.89GiB；正式采用上游默认全训练 | `artifacts/policy_unfrozen_ddp_verified/metrics.jsonl` |
| 策略恢复 | 真实miniVLA checkpoint恢复optimizer/scheduler/RNG后从step10继续到step11，loss≈7.76 | `artifacts/policy_resume_smoke/metrics.jsonl` |
| 四个仿真环境 | 各seed1000，reset+8step+render；480×640 RGB，视频/图像正常 | `artifacts/sim_smoke/results.json` 和同目录MP4/PNG |
| 策略→tokenizer→仿真 | 四任务各1次、各最多8控制步；完整预测/解码/执行通过，0/4成功 | `artifacts/policy_vq_smoke/rollout_smoke/summary.json`；这是链路检查，不是benchmark |
| 核心回归 | TFRecord CRC/截断、语言梯度、量化解码一致性、episode对齐、动作队列、归一化 | `artifacts/tests.log` |
| 可安装性 | requirements解析成功；上游optional wandb的protobuf冲突已修复 | `artifacts/environment/requirements-resolve.log` |

测得的step耗时来自极小数据，不能直接保证完整数据的吞吐；最后一个micro-batch的episode长度、CPU读取、checkpoint写盘会改变耗时。作为量级参考，20k tokenizer和15k策略更新分别可能需要数小时和十几小时；完整数据下载也仍在进行。

最早100-step VQ/SALT smoke在修正配对采样RNG前完成，所以只用于接口检查。最终代码在加载辅助LM后重置采样种子，正式两组使用相同episode流；不能用早期两个L1值推断方法优劣。

## 调试中解决的问题

- 沙箱内 `nvidia-smi` 不能访问宿主驱动：在获准的宿主执行环境确认4张GPU并完成实验；未误报机器没有GPU。
- 上游VQ默认只返回第一步：新增严格完整块解码与执行队列，并验证8步只触发一次预测、reset清空队列。
- 位置编码切片错误：首次SALT尝试在训练前报错，修复后新增episode级对齐回归检查；成功重跑100步，失败记录不作为实验结果。
- 两卡初次global batch配置不一致：trainer主动拒绝；新增正确2卡配置后通过。global batch必须显式等于world×micro×accumulation。
- miniVLA eager导入RLDS：保留原模型类，增加一个可审阅lazy-import patch，避免本项目manifest loader依赖TensorFlow。
- 系统已有包与安装器的自动解析：中止不必要的PyTorch升级，最终沿用原CUDA12.8 PyTorch；旧环境未修改。
- optional wandb与protobuf6不兼容：项目内固定protobuf5.29.4，确认导入正常；实际实验日志全部写本地JSONL，没有向外部wandb发送记录。
- 不冻结视觉的DDP：原生视觉前向只取倒数第二层特征，因此末层参数不参与梯度。全训练模式启用DDP unused-parameter检测，连续两次global-batch128更新通过，避免只测第一步遗漏后续reducer问题。

## 后台正式实验定义

`artifacts/full/supervisor.pid` 记录 supervisor；最初PID为766677。下载器PID为613442，另存 `artifacts/full/download.pid`。这些PID仅用于本次运行，重启后应重新检查，不能当永久标识。

流程：完整Bridge公开release → 独立过滤/seed42划分 → 两组tokenizer各20k updates → 诊断 → 两组miniVLA各15k updates → 每组四任务×24、seeds1000..1023正式评估。VQ GPU0/1、SALT GPU2/3，每组global batch128。tokenizer λ0/.1；策略初始模型相同，并按上游默认训练视觉/projector/LM。每500更新保存。

数据和作者确切过滤未匹配前，这组实验始终标注为 independent reimplementation。首次完整结果出来后应优先检查：有效episode数与类别分布、码本perplexity/坍缩、归一化范围、正式rollout失败类型，然后才决定是否增加λ搜索、训练seed、FAST或真机。

未完成：完整数据预处理、正式tokenizer/策略训练与96-rollout结果、完整5折probe实验、原文Figure1/3/5及视觉/embedding诊断、FAST基线、跨训练seed重复、学校部署与真机验证。后台进程只覆盖前四项主线，不会自动替用户解决这些未公开配置和扩展实验。


## 2026-10-20：下载中断排查与修复

**现象与证据：** 原下载器613442和supervisor766677已退出。`artifacts/download_full_bridge.log` 为0字节，无HTTP/Python异常记录；8个未完成分片在2026-10-19 23:34:45（America/Detroit）约56毫秒内停止写入，supervisor在23:34:46记录 `Existing data download failed`。排查时home仍有约864GB空间，排除当前磁盘写满。内核journal访问权限有限，未取得旧进程退出信号/退出码，不能把外部终止、OOM或具体会话清理机制说成已证实的根因。现象更符合进程被外部终止，而非单文件HTTP失败。

**工程缺口：** 旧下载器挂在工具exec会话的进程树下；虽然supervisor自身脱离终端，它只是等待旧下载PID，不能保证旧下载器的生命周期。旧下载器只在全部结束后输出日志，且没有超时重试、Range续传或活跃进度。因此中断后既不能自动恢复，也缺少退出原因证据。

**修复：**

- 改为systemd用户服务管理完整主线，下载器由supervisor直接启动，统一归属独立服务cgroup。
- 下载前核对远端长度，保留完整文件；HTTP Range恢复 `.partial`，避免重下已完成34GB级数据。
- 增加5次重试、60秒网络读取超时、指数退避、严格Content-Range检查和JSON完整性检查。
- 每10秒打印进度并原子写 `data/raw/download_progress.json`；只在全部文件成功后发布最终清单。
- 文件锁禁止同时向同一数据目录启动两个下载器；本次启动通过服务管理器，不再采用nohup+接管旧PID的方式。
- 更新进度查看脚本、服务启动脚本和使用文档。

**验证：** 新增5个本地HTTP测试，覆盖Range续传、中途断流重试、忽略Range时安全重写、核验后跳过完整文件，以及失败不发布完整文件。连同原6项核心检查，共11项通过。新下载器启动后实际核验并跳过350个已有完整文件，已有partials继续增长并陆续转为完整分片；服务为active。旧失败状态和日志保存在 `artifacts/full/failure_20261019/`。

目前仍没有正式训练/评估结果；完整流水线已恢复为 `download_bridge` 阶段。当前用户Linger=no，未改动账户设置，独立服务不等于重启后自动运行。


## 2026-10-20：修复服务环境并启动正式训练

截至 2026-10-20T01:12:20-04:00，完整BridgeV2的1,152个分片已经下载，预处理得到39,079条episode（train35,166 / val3,913，25类）。这是本实现的独立数据划分，仍不等同于论文的27,271条/17类。

上一轮于双卡训练初始化失败，NCCL日志明确记录 `nvmlInit_v2() failed: Driver/library version mismatch`。宿主内核模块为580.159.03，默认用户态NVML为580.178.04；终端中已有的匹配兼容库路径没有进入systemd用户服务。

修改 `scripts/run_full_service.sh`：仅在检测到匹配内核版本时加载用户已有的进程级兼容脚本，显式用 `--setenv` 将CUDA/EGL/GLX/Vulkan相关变量传给本服务。未更改系统驱动、未重载内核模块、未修改其它服务的环境。

已验证NVML初始化返回0，并重启 `salt-reproduction-full.service`。已观察到VQ与SALT两组正式optimizer steps持续增长；GPU0/1运行VQ，GPU2/3运行SALT。此次状态快照保存于 `artifacts/service_env_fix_verification.json`，实时状态仍以 `scripts/status.py` 为准。完整训练与模拟评估尚未结束。

本次同时做了只读存储审计，未删除数据或模型。报告位于 `/home/fenghao/workspace/storage-audit-20261020/`，不把其他用户的目录统计纳入本实验代码发布包。
