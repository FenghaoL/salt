# BridgeV2子集选择清单

训练使用BridgeV2原始train中的确定性轨迹选择。原始数据、6400/27575的选择清单和训练归一化统计不随本仓库分发，请从有权提供它们的来源单独获取。

27575实验的`selection`应为JSON，至少包含：

- `num_selected`：27575。
- `original_train_episodes`：原始train轨迹总数。
- `indices`：被选择轨迹的原始全局索引，必须唯一且在范围内。

参考清单的SHA256已写入`runner/configs/bridge27575_cosine.json`。运行`run.sh check`时会核对，避免把同样大小的随机子集当成参考实验。新数据选择应使用新的实验名称和配置，并明确记录其身份。
