# UMich Great Lakes MiniVLA实验归档

本分支greatlakes-experiments专门保存UMich Great Lakes实验归档，按用户要求替换本分支文件树；main分支保留原仓库全部内容。

## 大文件清单与曲线数据

部分较大的结果JSON/CSV已无损gzip压缩，扩展名增加`.gz`。克隆后先运行`python verify_bundle.py`校验，再运行`python unpack_data.py`恢复普通文件，然后可执行绘图脚本。原始子集清单不在本分支中。压缩文件和解压前的SHA256记录于COMPRESSED_FILES.json。README中的CSV/子集目录链接解压后可用；在线查看请使用对应.gz下载或小型汇总Markdown。

## 先看结果

- [完整结果汇总](results/SUMMARY_ZH.md)：8个模型、768回合仿真。
- [汇总CSV](results/summary.csv)、[结构化JSON](results/summary.json)。
- [逐回合结果](results/episodes.csv)：实际成功标记、步数、种子、无效token等。
- [训练曲线数据](results/training/)：每步loss、学习率、耗时、样本摘要；A/B/C/D共用前缀单独保存。
- [图片和PDF](results/figures/)，含新增的final-results.png/pdf总览。
- [阶段验证原始JSON](results/validation/)；[PRO6000微批/显存测速](results/hardware/)。
- [原6400汇总TXT](results/bridge6400_historical_summary.txt)：保留此前对话导出的历史版本，不包含最新27575实验；新总表以SUMMARY_ZH.md为准。
- [早期全Bridge记录](results/legacy_full_bridge.json)：原评测时限不同，不能直接混入150步协议比较。

## 代码和运行边界

`scripts/`是Great Lakes使用的源码快照；`configs/`保留原实验说明；子集清单未发布，见configs/subsets/README.md；原始run配置、状态和检查点路径快照未发布。这个归档用于审阅和追踪实验，**尚未改造成在任意目录clone后即可运行的通用安装包**。

脚本中的`/home/bcsu/...`、scratch路径、conda路径、计费账户与邮件地址仍保留历史值。迁移时必须配置自己的路径、环境与资源；文件已按原样归档，训练源码hash检查也会检查这些内容。不要直接运行SBATCH启动脚本而未核对账户和数据路径。摘要和CSV/JSON本身不依赖GPU或这些HPC目录，可以独立阅读和分析。

最新27575流程文档包含按时间追加的历史调整，以最新用户更新及结果表及脚本中的实际参数为准。已完成模型统一15000步、batch128；前10000恒定2e-5，后5000余弦降至1e-5的结果为37/96。

## 依赖和大文件

`dependencies/upstream-commits.json`记录openvla-mini、vq_bet_official、SimplerEnv的精确commit。没有复制第三方仓库；它们的许可证归各上游所有。训练依赖参考configs/requirements.lock.txt和Blackwell说明；这里没有完整导出两个conda/venv环境。

模型权重、优化器状态、TFRecord、压缩包、缓存、完整日志和视频不包含在本目录。原始子集manifest及来源元数据未发布，需通过有权提供它们的来源另行取得清单，并获得BridgeV2；官方基础VLM和RVQ来源见configs文档。模型检查点约14GiB，当前仅记录路径/名称，尚未上传到模型托管服务。

## 文件校验

在本目录运行`python verify_bundle.py`核对SHA256清单。不要在原实验目录修改已被训练配置哈希固定的源文件。

## Git共享方式

本分支继承main的Git历史，但工作树只保留Great Lakes归档。未合并到main，不改变默认分支。若日后向main发起PR，该PR会包含删除原文件的变更，应先明确是否需要替换main。

LIBERO-90只完成过准备、测速和少量训练，未完成最终训练/仿真；不作为完成模型并入8组主表。

## 发布限制

自动审批拒绝包含第三方工作区路径及数据来源元数据的原始子集描述文件。因此本分支不包含两套原始子集train.jsonl、selection.json、subset.json；数据集规模、训练配置、文件校验值和聚合/逐回合实验结果仍保留。

为遵循发布审查，本分支同时省略results/source-metadata原始配置快照、来源路径、模型检查点位置及原始来源字段；指标数值和训练/评测结果保持不变。
