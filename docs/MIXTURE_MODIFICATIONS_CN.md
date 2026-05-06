# Evo-RL 混合数据集修改文档 — 基于 Isaac-GR00T

## 概述

本文档描述了基于 **Isaac-GR00T** 混合归一化架构，对 Evo-RL 代码库中 `src/lerobot/datasets/mixture_v3.py` 和 `src/lerobot/datasets/factory.py` 所做的修改。

目标是让多个本地 V3 数据集能够通过**加权混合加载**，同时服务于 Evo-RL 管线中的 **Value Model 训练**和 **Policy 训练**。

---

## 修改的文件

| 文件 | 修改内容 |
|------|----------|
| `src/lerobot/datasets/mixture_v3.py` | 完整重写 `MixtureLeRobotDataset` |
| `src/lerobot/datasets/factory.py` | 更新权重计算，对齐 GR00T 风格的采样 |

---

## 修改 1：`MixtureLeRobotDataset` — 统一 `hf_dataset` 和 `meta`

### 修改前的问题

- `MixtureLeRobotDataset` 没有暴露 `hf_dataset` 属性，导致 `Pistar06Policy` value model 的 `build_training_raw_batch_hook` 因 `AttributeError` 而崩溃。
- `meta.episodes` 只包含**第一个**源数据集的 episode 信息——其他源数据集对 value model 不可见。
- `meta.tasks` 只有第一个源的 task 表。
- `__getitem__` 返回原始的（未重映射的）`episode_index` / `task_index` / `index`，不同源之间索引冲突。

### 解决方案

**索引重映射**：对每个源数据集的 `episode_index`、`task_index` 和绝对 `index` 添加偏移量，避免冲突：

```
源 0 (piper):  ep_offset=0,    task_offset=0,   idx_offset=0
源 1 (record): ep_offset=100,  task_offset=2,   idx_offset=56877
```

**新增属性**：

| 属性 | 类型 | 说明 |
|-----------|------|-------------|
| `hf_dataset` | `datasets.Dataset` | 惰性构建的拼接 HF Dataset，索引已重映射 |
| `meta.episodes` | `datasets.Dataset` | 拼接后所有源的 episode 元数据 |
| `meta.tasks` | `pd.DataFrame` | 合并后的 task 表，索引已重映射 |
| `meta.info` | `dict` | 聚合所有源的合成 `info.json` |
| `meta.stats` | `dict` | GR00T 风格的加权合并统计量（已有逻辑，未变） |
| `_episode_offsets` | `list[int]` | 每个源之前的累积 episode 数 |
| `_task_offsets` | `list[int]` | 每个源之前的累积 task 数 |
| `_index_offsets` | `list[int]` | 每个源之前的累积帧数 |

**新增辅助函数**：

- `merge_episodes_across_sources()` — 拼接 episode 数据集并重映射索引
- `merge_tasks_across_sources()` — 合并 task DataFrame 并重映射索引
- `_build_unified_info()` — 从所有源创建合成的 `info.json`

**`__getitem__` 更新**：返回的样本中 `episode_index`、`task_index` 和 `index` 已重映射，与统一 `hf_dataset` 保持一致。

**Feature 兼容性检查**：构造时验证所有源数据集具有相同的 feature schema。

---

## 修改 2：`factory.py` — GR00T 风格权重计算

### 修改前的问题

```python
weight = float(item.get("weight", 1.0))  # 原始 mix_ratio
```

MixtureLeRobotDataset 的采样公式为 `p_i ∝ weight_i / num_frames_i`，当两个数据集的 mix_ratio 均为 1.0 时：
- piper（56877 帧）：prob ≈ 0.07
- record（4232 帧）：prob ≈ 0.93

较小的数据集被采样频率高出 13 倍，这不是 GR00T 设计的意图。

### 解决方案（参照 Isaac-GR00T `DatasetFactory.build`）

在 Isaac-GR00T 中，同一 dataset group 内：
```
weight_i = (num_shards_i / total_shards) × mix_ratio_i
```

对于无 shard 概念的 map-style 数据集，等价形式为：
```
weight_i = mix_ratio_i × num_frames_i
```

这使得 `p_i ∝ mix_ratio_i`——**mix_ratio 相等时即为均衡采样**。

新的 factory 代码：
```python
weight = mix_ratio * float(ds.num_frames)
```

**结果**：两个数据集的 `mix_ratio=1.0` 相等时：
- piper：prob = 0.5
- record：prob = 0.5

采样现在**均衡分配**，不受数据集大小影响。

Stats 合并使用相同的权重，因此较大的数据集对合并后的归一化统计量贡献比例更大。

---

## 修改 3：Stats 合并 — 二阶矩公式

此前已存在，此处补充文档说明。

`_merge_stats_entries()` 使用**二阶矩公式**（与 Isaac-GR00T `merge_statistics` 相同）：

```
Var_combined = Σ(w_i × (σ_i² + μ_i²)) - (Σ(w_i × μ_i))²
```

每个 feature 的 min/max 取所有数据集中的最小值/最大值（保守边界）。
q01/q99 同理取最保守的百分位值。

---

## 验证

使用两个示例数据集运行：

```python
mixture = MixtureLeRobotDataset(sources=[
    MixtureSource(ds_piper, weight=56877.0),
    MixtureSource(ds_record, weight=4232.0),
])

# 采样概率: [0.5, 0.5]  ✓ 均衡
# hf_dataset: 61109 帧, 110 个唯一 episode  ✓
# meta.episodes: 110 episode, 索引一致  ✓
# meta.tasks: 3 个 task, 索引已重映射  ✓
# meta.stats: 9 个公共 key 已合并  ✓
# __getitem__: 解码视频 + 重映射索引  ✓
```

---

## 数据流 — 端到端

### Value Model 训练（`lerobot-value-train`）

```
MixtureLeRobotDataset
├── hf_dataset  ──→  build_training_raw_batch_hook  ✓  预计算 targets
├── meta.episodes  ──→  episode_success / length / tasks  ✓
├── meta.tasks  ──→  task_index → task_name 查找  ✓
└── meta.stats  ──→  processor 归一化  ✓
```

### Value 推理（`lerobot-value-infer`）

```
MixtureLeRobotDataset.__getitem__
├── observation.images.*  ✓  解码视频
├── observation.state  ✓
├── action  ✓
├── task  ✓
└── complementary_info.*  ✓  （回写 value/advantage/indicator）
```

### Policy 训练（`lerobot-train`）

```
MixtureLeRobotDataset.__getitem__
├── observation.images.*  ✓  解码视频
├── observation.state  ✓
├── action  ✓
├── task  ✓  → ACP hook 注入 indicator tag
├── complementary_info.acp_indicator_<TAG>  ✓
└── meta.stats  ✓  归一化
```

---

## 注意事项

1. 所有源数据集的 **features 必须完全相同**。构造函数会进行校验。
2. 混合数据集**不使用 delta timestamps**（`delta_timestamps=None`）。
3. **Episode-aware sampler 已禁用**（`disable_episode_sampler=True`），因为不同源的 episode 边界不连续。
4. **视频解码**由各自 `LeRobotDataset.__getitem__` 委托处理——混合数据集不重复实现视频加载逻辑。
5. GR00T 风格的 stats 合并即为"混合归一化"——同一 embodiment 的数据集共享合并后的 stats，架构上支持将来按 per-embodiment 分组（参照 Isaac-GR00T 的 `StateActionProcessor.set_statistics()`）。
