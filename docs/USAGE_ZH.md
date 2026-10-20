# 使用、改动与交接

所有命令从仓库根目录执行。当前环境用 `.venv/bin/python`；本地尚未安装名为 `python` 的全局命令，因此不要依赖裸 `python`。

## 安装与资源

```bash
bash scripts/bootstrap.sh
.venv/bin/python -m pytest -q
.venv/bin/python scripts/smoke_sim.py --out artifacts/sim_check
```

bootstrap 创建独立 Python3.10 环境、安装 PyTorch2.7.1/cu128 与 requirements、下载锁定模型/代码，并应用唯一 miniVLA lazy-import patch。初次需要下载数 GB 模型。完整 Bridge TFDS 约 124GB，还会额外保留 JPEG 与动作派生数据、策略/优化器 checkpoint，建议给本项目预留 300GB 以上。`artifacts/environment/pip-freeze.txt` 是这台机器的实际环境记录；由于最初复用了已有 Python，它也包含与本项目无关的包，不能机械地在新机器全量安装该快照。

Great Lakes 的数据应放学校允许的大容量 scratch/Turbo 路径。先在空仓库里将 `data` 链接到自己的 scratch 项目目录，再下载；不要将 124GB 数据直接塞入 80GB home。这里没有实测学校分区权限、V100/MIG 或 Slurm 调度。

## 数据准备

最小真实数据 smoke：

```bash
.venv/bin/python scripts/download_bridge.py --shards 4 --out data/raw_smoke
.venv/bin/python scripts/prepare_bridge.py --raw data/raw_smoke \
  --out data/bridge_smoke --min-verb-count 1
```

正式数据：

```bash
.venv/bin/python scripts/download_bridge.py --shards 0 --workers 8
.venv/bin/python scripts/prepare_bridge.py --out data/bridge_full
```

本机已有完整数据下载正在运行，不要再开一个向同一目录写 `.partial` 的下载器。

数据处理会：校验 TFRecord CRC；抽出指令与 spaCy 主要动词；删除首步并做 reached-state 差值重标注；按 episode 划分；根据训练样本数筛掉低频动词；仅训练集拟合前六维 q01/q99；夹爪不做分位归一化。输出：

| 文件 | 内容 |
|---|---|
| `manifest.jsonl` | 每条 episode 的稳定来源 ID、split、指令、verb、动作及图像相对路径 |
| `normalization.json` | 训练集动作分位数、mask、重标注方法 |
| `dataset_report.json` | 原始 shard SHA256、数量、类别、被过滤原因、manifest/statistics 哈希 |
| `episodes/*.npz` | 未归一化、已重标注的连续动作 |
| `images/*.zip` | 每 episode 一个未重复压缩的 JPEG 归档，减少上百万小文件；时间索引与动作严格对齐 |

老的 `data/bridge_smoke` 使用 `images/<episode>/*.jpg`，loader 同时支持两种格式。已有 manifest 不允许覆盖；修改处理方式必须用新的 `--out`。

## tokenizer 训练与续训

```bash
# 单卡短测试，另起输出目录
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_tokenizer.py \
  --config configs/salt_smoke.yaml --out artifacts/my_salt_smoke

# 正式两卡，global batch = 2×4×16 = 128
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 scripts/train_tokenizer.py \
  --config configs/salt_full_2gpu.yaml

# 延续同一个实验；max-seconds 到达后在 optimizer update 边界保存并退出
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 scripts/train_tokenizer.py \
  --config configs/salt_full_2gpu.yaml \
  --resume artifacts/full/salt_tokenizer/latest.pt --max-seconds 27000
```

`max_steps` 是 optimizer 更新次数，不是 micro-batch 次数。`latest.pt` 通过临时文件原子替换，含 tokenizer、optimizer、scheduler、每 rank 的 Python/NumPy/CPU/CUDA RNG、step、完整配置、归一化和数据指纹。新 checkpoint 同时记录实现文件哈希、软件版本、来源 lock 的哈希。辅助 LM 冻结且使用固定公开权重，因此不重复存入每个 tokenizer checkpoint。bf16 不使用 GradScaler。

续训检查会拒绝不同数据/归一化、实验参数、world size，以及新 checkpoint 的不同实现/运行版本。只允许修改输出路径、最终步数和日志/保存间隔。不能把两卡完整状态直接当单卡精确续训。需要换设备数量时，开启一个清楚标注的新实验；评估已有 checkpoint 则与训练 GPU 数无关。

队友单卡从头实验可用 `configs/salt_single_gpu.yaml` 或 `vq_single_gpu.yaml`（4×32=128）。Slurm 模板：

```bash
sbatch --account=YOUR_ACCOUNT --partition=YOUR_ALLOWED_PARTITION \
  scripts/slurm_tokenizer.sh configs/salt_single_gpu.yaml
```

模板本身不含账户，也不会自动提交后续作业；下一次手动提交同命令会检测已有 checkpoint 并继续。1小时测试可覆盖 `--time=00:55:00` 并缩短配置步数或脚本中的 `--max-seconds`。没有声称某一学校分区已经可用。

## miniVLA 策略训练

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_policy.py \
  --config configs/policy_vq_smoke.yaml --out artifacts/my_policy_smoke

CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 scripts/train_policy.py \
  --config configs/policy_salt_full_2gpu.yaml
```

新 smoke 策略默认加载仓库已有 `artifacts/vq_smoke/latest.pt`。如果要使用自己新训练的 tokenizer，复制 YAML 并修改 `tokenizer_checkpoint`。SALT 对照同理。新的 tokenizer 必须重新训练策略；不能只给旧策略换个码本。

加载原生 miniVLA base 时使用 DINOv2-L + SigLIP + Qwen2.5-0.5B，保留其 256 个 extra action symbols。代码验证每个动作 ID 在 text encode/decode 间可逆，语言目标中恰有 7 个动作码。正式配置按上游默认训练视觉、projector和LM；早期smoke配置冻结视觉。策略配置、数据和采样在两组中相同。策略 checkpoint 绑定 tokenizer 文件 SHA256 与训练 manifest/归一化哈希，混用会直接报错。策略同样支持 `--resume` 和 `--max-seconds`。

## 诊断、probe、模拟评估

```bash
.venv/bin/python scripts/diagnose_tokenizer.py \
  --checkpoint artifacts/full/salt_tokenizer/latest.pt --data data/bridge_full \
  --out artifacts/full/salt_diagnostics

CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/probe_verbs.py \
  --checkpoint artifacts/full/salt_tokenizer/latest.pt --data data/bridge_full \
  --out artifacts/full/salt_probe

CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval_policy.py \
  --checkpoint artifacts/full/salt_policy/latest.pt \
  --tokenizer-checkpoint artifacts/full/salt_tokenizer/latest.pt \
  --out artifacts/full/salt_rollouts
```

诊断输出 held-out L1、每组 active codes/perplexity、训练计数选择的第一残差组最多30个语义偏好 code。`--min-count 100` 是 Figure4 类选择阈值；小数据可能没有满足阈值的码，这不应被当成程序失败或随意调低后与原图比较。

probe 默认在 tokenizer 完全未见的 val episodes 上做5折，并在每个训练fold内部另留20%做早停。数据不足会报错，不会伪造17类或补假数据。`--scope all` 可做全语料描述性诊断，但结果明确标记 tokenizer 训练重叠；不能称为 tokenizer 未见数据的泛化。`--native` 用连续动作对照；`--epochs`/`--folds` 可缩短 smoke。当前没有实现 DINO endpoint 或策略输入 embedding 探针。

正式模拟评估默认四任务×24、seeds1000..1023、最多150控制步。每次预测7码、还原8×7动作，队列执行完8步后才再次看图；旋转由 Euler delta 转 axis-angle，gripper 0/1 转 -1/+1。每个episode都清空队列。输出视频、逐episode成功信息、每任务成功率、总体成功率及 Wilson 95% interval、模型/码本哈希。加载其它 tokenizer 或不完整/非法 code 序列会报错，不静默裁剪。

## 后台完整实验

```bash
.venv/bin/python scripts/status.py
tail -f artifacts/full/supervisor.log
tail -f artifacts/full/salt_tokenizer.log
```

后台主线现在由 `salt-reproduction-full.service` 用户服务管理，位于用户服务的独立 cgroup，不再依赖启动命令所在的工具会话。阶段依次为下载、数据准备、两种 tokenizer、诊断、两套策略、正式仿真。VQ 用 GPU0/1，SALT 用 GPU2/3；评估串行用 GPU0。失败写入 `status.json: failed`，停止后续阶段，不无限重试训练错误。

```bash
# 启动或恢复；已运行时直接返回，不会启动重复流水线
bash scripts/run_full_service.sh
systemctl --user status salt-reproduction-full.service

# 停止整个主线及其下载/训练子进程
systemctl --user stop salt-reproduction-full.service
```

下载器每10秒更新 `data/raw/download_progress.json` 和 `artifacts/full/download.log`；每文件最多5次重试，网络读取超时60秒。已完成文件通过远端Content-Length核对后跳过；`.partial` 使用HTTP Range续传；服务器忽略Range时从头覆盖该临时文件，避免拼接损坏。完成清单 `downloads.json` 只在全部成功后原子写入。完整TFRecord CRC验证仍在预处理阶段执行，文件长度检查不替代CRC。

`artifacts/full/supervisor.pid` 和 `download.pid` 记录本次PID；下载器自己也写 `data/raw/download.pid`。当前下载由supervisor启动，停止服务会一并终止它，完整分片和临时文件都会保留，重新启动会继续。2026-10-19的旧下载器曾独立挂在工具会话下，该方式已替换。

当前账户 `Linger=no`：服务已独立于本次工具会话，但注销所有登录会话、机器重启或停止用户服务管理器仍可能使它退出。这里没有修改账户的linger设置，也没有配置开机自启。再次运行上述启动命令即可恢复。

`status.py` 的进程检查应在宿主终端运行；受限沙箱中的 `/proc` 可能看不到宿主 PID。训练脚本捕获TERM在更新边界保存；服务停止提供180秒退出窗口，仍应保留周期checkpoint。

## 修改研究问题的入口

| 想改什么 | 文件 / 配置 | 注意 |
|---|---|---|
| λ、lr、训练预算、batch | `configs/*yaml` | 另起输出目录；global batch 必须一致 |
| 动词 vs 全指令监督 | `scripts/prepare_bridge.py` 的新 target 字段 + `data.py` batch texts | 保留原始 instruction，别同时改 VLA 的任务条件；不改变样本清单 |
| 对齐 LM / prompt / PE | `model.py: FrozenLMAlignment`、`sinusoidal`、配置 | latent 必须与 LM embedding 相等，两组结构一起变 |
| RVQ / decoder / 压缩率 | `model.py: RVQTokenizer` | H、groups、codes 改动要同步训练/策略接口；当前执行队列按论文 H=8 验证 |
| 动作归一化 / 数据筛选 | `prepare_bridge.py`、`data.py` | 生成新manifest/统计，不复用旧 token 或策略 |
| 视觉是否冻结 / 采样 | `train_policy.py` / `freeze_vision` | 两组同时改；更高显存需求需重新测速 |
| 语言纠错/码替换 | `minivla.py: predict_chunk`、`policy_interface.py` | 先离线检查动作变化，再做配对仿真；码的相关性不是可编辑因果语义 |

发布给队友时分享源码、configs、`sources/lock.json`、patches、manifest/statistics、实验日志和配套 tokenizer+policy checkpoint。`data/`、`models/`、`third_party/` 默认不进入 git；通过脚本重新取资源。不要用 `git add -f` 把124GB原始数据和多GB权重硬塞进代码仓库。


### 本机用户服务的NVIDIA环境

当前服务器内核与默认NVML库版本不同。`run_full_service.sh` 会在内核为580.159.03时加载现有 `$HOME/use-nvidia-580159.sh`，并把匹配的库及渲染环境显式传给SALT用户服务。仅在终端里source该脚本不足以改变systemd用户管理器的环境。使用 `bash scripts/run_full_service.sh` 启动；不要直接绕过包装器启动同名服务。此修复只影响SALT服务，不修改全机驱动。
