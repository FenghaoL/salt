# 方法、公开资源与复现边界

核对日期：2026-10-19；论文版本：arXiv 2608.10484v1。原文 PDF/HTML 保存在 `sources/`，固定的下载版本见 `sources/lock.json`。

## 论文实际做法

SALT 使用 RVQ-VAE 编码连续动作。每个 8×7 动作块经 MLP 得到一个 latent，依次用 7 组、每组 256 个 code 的残差码本量化。7 个索引共同表示同一个块，不对应七个关节或七个时刻。

每次示范包含 M 个块，其量化向量是各组码向量之和。把每个向量乘可学习标量 gain、加位置编码，组成 M 个 soft-prefix embeddings，连同描述提示输入冻结 LM。目标是自回归生成该示范的完整指令，语言交叉熵经输入和直通量化器回传。总损失为动作重建 + VQ 损失 + λ×语言损失。tokenizer 训练结束后丢弃辅助 LM，冻结 tokenizer，训练 miniVLA 预测离散动作码。

论文策略训练使用 miniVLA / Qwen2.5-0.5B，global batch 128、15,000 optimizer updates，从视觉语言基础模型开始，无机器人动作预训练。四项 visual-matching WidowX 任务各 24 个 rollout，共 96 个，每次开环执行 8 步再观察。

论文 Table 2 的均值：FAST 31.2%、VQ 42.7%、SALT 71.9%。Table 3 的重建 L1：0.113 / 0.080 / 0.088；token-ID probe macro-F1：30.3 / 37.3 / 39.1。上述均为**作者报告**，不是本仓库测得。

来源：[方法 §4、实验 §5、数据附录 A、probe 附录 F、预算附录 J](https://arxiv.org/html/2608.10484v1)。

## 权重、数据和环境

| 资源 | 入口 | 本地用途 |
|---|---|---|
| miniVLA 源码 | https://github.com/Stanford-ILIAD/openvla-mini | 原生 Prismatic 模型类；不重新搭一个替代视觉语言网络 |
| miniVLA base VLM | https://huggingface.co/Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b | 使用 `step-020792-epoch-01-loss=0.5268.pt` 初始化两套策略；该文件选择是本实现选择 |
| Qwen2.5-0.5B | https://huggingface.co/Qwen/Qwen2.5-0.5B | 本实现的冻结辅助 LM，embedding 维度 896；论文没有明确辅助 LM checkpoint |
| Stanford Bridge VQ | https://huggingface.co/Stanford-ILIAD/pretrain_vq | 已下载，仅参考。公开 latent 512，与当前 896 维 tokenizer 不兼容；不冒充 SALT 权重 |
| BridgeV2 TFDS | https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/ | 完整公开 RLDS/TFRecord，含图像、状态、动作、指令；数据集介绍：https://rail-berkeley.github.io/bridgedata/ |
| SimplerEnv | https://github.com/simpler-env/SimplerEnv | 已安装、四个 WidowX 环境已验证；子模块固定为 `ef7a4d4...` |
| VQ-BeT | https://github.com/jayLEE0301/vq_bet_official | MLP/RVQ 参考实现；当前量化器独立实现，不加载其状态字典 |
| 相关研发代码 | https://github.com/JTSIV1/VLA-in-reverse-VA-to-L-classifier | 供阅读；该版本主要辅助目标为分类/对比，不能认证为论文生成式 SALT 的正式发布版 |
| FAST | https://huggingface.co/physical-intelligence/fast | 可参考；论文 FAST 是同数据重新拟合的 vocab=1024，不能直接拿通用 FAST+ 替代 |

截至核对时，没有找到可由论文明确认证的完整 SALT 官方实现、正式 SALT tokenizer 或三套论文策略权重。论文附录 I 写的是将发布 checkpoint/probe code。此结论表示“未定位到”，不表示证明不存在。

## 明确沿用的条件

- H=8、action_dim=7、RVQ groups=7、codes=256，两组容量相同。
- 生成整次示范的原始自然语言指令；冻结辅助 LM，梯度进入 encoder/codebooks。
- 同源 Bridge 数据、相同 episode manifest、相同训练集归一化、相同采样随机种子流。
- 同一个 miniVLA 基础 VLM、global batch 128、15k 策略更新；两组只换 tokenizer。
- 四项 WidowX，正式评估每任务 seeds 1000..1023，完整 8 步动作队列。

## 未公开细节与本实现选择

这些选择必须在项目报告中披露，不能称为作者原始配置。

| 项目 | 本实现选择 | 影响 |
|---|---|---|
| 辅助模型 | 纯文本 Qwen2.5-0.5B，bf16，SDPA | 论文称 frozen VLM/LM 但未指定 checkpoint；没有视觉输入辅助分支 |
| latent / MLP | latent=896；两层 128 hidden ReLU 后线性输出 | 896 匹配 Qwen embeddings；公开 Stanford VQ latent 是 512 |
| 码本更新 | 可训练 embedding，残差最近邻；显式 codebook+commitment loss | 不是上游 VQ-BeT 的 EMA 实现；初始化 N(0,0.02) |
| 直通梯度 | forward 等于码向量之和，backward 同时给 encoder 和码本 | 通过真实 Qwen 语言损失单独检查了两条梯度路径 |
| loss / PE / gain | L1、commitment=.25、组间 VQ loss 均值；sin/cos PE；gain 初值 1 | 作者未完整给出细节 |
| λ 与 tokenizer 预算 | λ=.1 vs 0；AdamW lr=1e-4；20k updates；global batch 128；warmup 200 后恒定 | 自行固定的首轮配方，不是论文 probe 参数冒充 tokenizer 配方 |
| 动作块 | episode 内非重叠块，末块重复最后动作并屏蔽补齐 timestep 的重建损失 | 末块量化仍接收重复值；未公开原始块采样/补齐策略 |
| 策略更新 | AdamW 2e-5、weight_decay=0、固定 lr；正式配置训练视觉/projector/LM，沿用上游默认；LM activation checkpointing | 作者没有明确给出完整配置；冻结视觉仅用于早期 smoke；两组正式配置一致 |
| 策略采样 | 先均匀采样 episode，再均匀采样起始时刻；缺尾动作重复最后值 | 不等于上游按 frame 混合采样；公平用于两种 tokenizer |
| 数据 | spaCy ROOT VERB / fallback VERB；训练集最少 30 条/类；seed42 90/10；train-only q01/q99 | 作者 27,271 episodes /17类的具体过滤和 IDs 未公开，无法保证重建同一子集 |
| 动作重标注 | 去首步，用 reached state 差值替换前六维、去最后无动作步；gripper 按后继明确状态二值化 | 对齐 `bridge_orig_dataset_transform`，非未经处理的原始命令 |
| 评估图像 | PIL Lanczos，480×640 →128×128→224×224 | 与上游 TF JPEG/Lanczos3 存在实现差异，summary 显式记录 |
| 评估解码 | 每组 greedy 选择、限制在 256 个动作 ID 中、固定输出7码 | 避免文本 token 被静默裁剪成合法动作；与无约束解码可能不同 |
| probes | 默认只在 tokenizer 未见的 val episodes 做 nested CV，4层/128维/8头；内部 dev 选 epoch | 与论文全语料5折/直接按该fold验证CE选择有差异；避免将早停测试集泄漏当无偏泛化 |

普通 VQ 采用与 SALT 完全相同的 896 维结构。两组初始化 tokenizer 权重相同，加载辅助 LM 后重置采样 RNG，保证 minibatch episode 流配对。语言模型参数不进入 optimizer，不写入 tokenizer checkpoint。

## 环境约束与已验证范围

当前宿主机 4×A100-SXM4 40GB、驱动 580.159.03、PyTorch 2.7.1+cu128、Python3.10。A100 的四个任务已经实际 reset/step/render；不用因为它不是 RTX 就预先排除。MIG、V100、队友 Great Lakes 安装尚未实测。

首次创建 `.venv` 使用现有 fastwam Python 的 `--system-site-packages`，用于复用已安装的 CUDA PyTorch；依赖新增在本项目内，没有修改 FastWAM 代码或原 conda 环境。新机器的 `bootstrap.sh` 创建独立环境。完整实际依赖快照在 `artifacts/environment/pip-freeze.txt`。

唯一上游代码补丁：`patches/minivla-lazy-rlds.patch`，把 dataset materialize 的 eager import 改为 lazy import；native VLM 使用本仓库 manifest loader，避免仅导入模型就强制加载 TensorFlow/dlimp。原生模型权重和网络未因此改变。

BridgeV2、基础权重和各上游仓库分别遵守其原许可证。本文/仓库是学术复现；相关研发 repo 未被复制进本项目发布内容，第三方 clone 和大模型均默认 gitignore。不要将作者拟发布的 research-only artifacts 的条件当成自行实现代码的既定许可证。
