# MiniVLA LIBERO-90：原始发布与本地迁移核对

本文件记录调研结果。后续数据与官方 LIBERO VQ 已下载；已提交训练作业65713350并完成真实参数更新，启动信息见 `libero90-training.md` 和 `outputs/libero90-training-submission.json`。

## 来源与结果

MiniVLA 的原始技术发布是 Suneel Belkhale、Dorsa Sadigh 于 2024-12-12 发布的
[SAIL 技术博客](https://sail.stanford.edu/blog/minivla/)，配套
[官方代码](https://github.com/Stanford-ILIAD/openvla-mini)。不要把 README 中继承的
OpenVLA 论文四套 LIBERO-Spatial/Object/Goal/Long 结果当作 MiniVLA LIBERO-90 结果。

原始发布报告在 LIBERO-90 的 90 个任务上平均的仿真 rollout 成功率：

| 模型 | 仿真成功率 | 发布表格中的最终 action accuracy |
|---|---:|---:|
| OpenVLA | 62% | 95% |
| MiniVLA，普通逐维离散化 | 61.4% | 95% |
| MiniVLA + VQ h1 | 62.4% | 95% |
| MiniVLA + VQ h8，单图 | 77% | 85% |
| MiniVLA + VQ h8 + history=2 | 82% | 未在该表报告 |
| MiniVLA + VQ h8 + wrist image | 82.1% | 未在该表报告 |

action accuracy 与仿真成功率是不同指标。85% 是已报告的最终 accuracy，不能自动解释为
公开承诺的早停阈值，也不能据此推导固定训练步数。

## 官方仓库设置（不等同于已核实的实验运行清单）

依据 `external/openvla-mini/prismatic/conf/vla.py` 的 LIBERO-90 配置及其继承链：

- base VLM：`prism-qwen25-extra-dinosiglip-224px+0_5b`，Qwen2.5-0.5B + DINO/SigLIP。
- 默认单张图像；另有两帧历史和腕部图像配置。
- 全参数训练，视觉和语言 backbone 都不冻结；BF16，LLM gradient checkpointing。
- global batch 256；示例 8 GPU，每卡 batch 32，FSDP full shard。
- learning rate 2e-5，constant；weight decay 0；gradient clipping 1.0；warmup 0。
- shuffle buffer 256000。
- 配置 `max_steps=None`, `epochs=1000`；这不能证明作者报告结果实际训练了 1000 epoch。
- `vla-scripts/train.py` 默认 seed=7、image_aug=False；同样只是代码默认值。
- 博客未给出固定训练步数；官方发布权重提供了下节所列实际训练进度。完整数据版本和博客各分数对应的具体 checkpoint 仍需区分。

## 官方发布权重补充核对

后续检查 [官方单图 VQ 模型的 checkpoints](https://huggingface.co/Stanford-ILIAD/minivla-vq-libero90-prismatic/tree/main/checkpoints)
发现以下实际发布记录，修正此前只看博客和仓库配置时缺失的训练步数信息：

| 检查点 step | 文件名 epoch | 文件名 loss |
|---:|---:|---:|
| 25000 | 11 | 0.5844 |
| 150000 | 67 | 0.0934 |

因此对齐作者发布模型的训练规模，可以将新实验目标设为 **150000 次 optimizer update、global batch 256**。
这不是声称所有 LIBERO-90 实验都必须训练这么久，也未确认博客 77% 必然由此 checkpoint 测得。

[发布的 config.yaml](https://huggingface.co/Stanford-ILIAD/minivla-vq-libero90-prismatic/blob/main/config.yaml)
记录从 `step-065000-epoch-29-loss=0.4407.pt` 续训；65000 是该段起点，不是最终训练步数。
实际读取其公开 `run-metrics.jsonl`，仅一条 hparams 记录，没有逐步 loss 或 accuracy 曲线。

官方 `prismatic/training/strategies/base_strategy.py` 在 VLA 保存 checkpoint 时传入 `loss.item()`，
`fsdp.py` 用它生成文件名。因此 **0.0934 是保存时训练批次的 token 交叉熵 loss（保留四位小数）**，
不是完整验证集平均 loss，也不是 VQ-VAE 的重建 loss。
文件名 epoch 是按样本量计算的整数进度，不应据此声称已做独立的数据遍历核验。

官方 [LIBERO VQ checkpoint](https://huggingface.co/Stanford-ILIAD/pretrain_vq/tree/main/pretrain_vq%2Bmx-libero_90%2Bfach-7%2Bng-7%2Bnemb-128%2Bnlatent-512)：

- 8 步 × 7 维动作；7 个残差量化组；每组 128 个码；latent 512。
- MiniVLA 对应注册项为 `libero_vq_extra_action_tokenizer`，使用 Qwen 新增词表项。
- 先准备 VQ，再训练 VLA；不能直接复用目前 Bridge 的 256 码 VQ 权重。

官方评测代码默认 50 回合/任务，LIBERO-90 上限 400 控制步，初始化后等待 10 步，seed=7。
因此采用这些代码默认值将得到 4500 回合；原始博客没有明确确认 77% 是否就是这一完整协议。
还需核对 VQ h8 推理实际执行多少步，不能仅凭 h8 就认定作者采用当前脚本的连续执行 8 步。

## 本地检查与迁移要求

已存在 base VLM，能够从该预训练 VLM 创建全新的 LIBERO run。
检查的本项目 datasets 根目录当前只有 `bridge_orig` 和 Bridge statistics；
当时 `external/LIBERO` 与 `checkpoints/tokenizer/libero_vqvae` 均不存在。后续已新增 LIBERO VQ 与训练数据；仿真环境仍未安装。

现有 `bridge_stream.py` 写死 Bridge transform、image_0、dataset_name，
`train_chain.py` 写死 Bridge VQ，默认 global batch 128、15000 步。
不能只替换数据目录就开始 LIBERO 训练。

下一阶段需要：

1. 确定并固定 LIBERO-90 数据来源、revision、预处理及轨迹数量。原始 HDF5 与重渲染、去 no-op、
   过滤失败轨迹的 RLDS 版本不能混为同一数据集；未核实前不声称完全复现。
2. 下载并校验官方 LIBERO VQ；重新计算 LIBERO action statistics。
3. 新增 LIBERO 专用数据入口和独立训练 run，正确处理 image/wrist_image、夹爪符号和图像方向。
4. 保留原有 Bridge 源码、checkpoint 和结果；新训练从 base VLM 初始化。
5. 若使用单 A40，微批 2 + 累积 128 可达到 global batch 256；先测显存、速度和小规模 rollout。
6. 延用时限前十分钟保存完整状态、后续 Slurm job 自动续训机制。
7. 以官方发布的 150000 步模型作为训练规模参考；不能沿用旧 Bridge 实验 15000 步并称为原始设置。
