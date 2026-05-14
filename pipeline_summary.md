# 量化 ESG 数据清洗 Pipeline — 运行报告

## 运行结果（50,000 行脏数据）

| 指标 | 数值 |
|------|------|
| 原始内存 | 28.85 MB |
| 最终内存 | 21.07 MB (↓27%) |
| 分块数 | 5 chunks × 10,000 行 |
| HTML 标签清理 | 47,512 个单元格 |
| 异常值剔除 | ~4,800 条越界评分 + 1,000 条负市值 |
| 缺失值插补 | 26,782 个 |
| 断言 | 全部通过 |

## 代码架构

### 1. `generate_dirty_data()`
生成含 HTML 标签、乱码 `\x00`、极端值 `-9999/99999`、空值的模拟 ESG 数据集。

### 2. `qc_probe` 装饰器
为每道 `.pipe()` 工序注入质控探针：行数变化、内存变化、数据可用率（阈值 95%）。

### 3. 五道链式工序

| 工序 | 函数 | 说明 |
|------|------|------|
| 1 | `step_clean_text` | 正则剥离 HTML 标签 + 乱码字符清洗 |
| 2 | `step_normalize_dates` | 日期标准化，无效日期 → NaT |
| 3 | `step_handle_outliers` | 逻辑越界剔除 + IQR Winsorize（缩尾） |
| 4 | `step_impute_missing` | 数值中位数 / 分类众数 / 文本 UNKNOWN |
| 5 | `step_downcast` | float64→float32, object→category, int→最小 dtype |

### 4. `simulate_chunked_read()`
演示 GB 级数据的分块处理策略 — 逐块清洗后 concat，避免 OOM。

### 5. 最终质控报告
汇总每道工序的数据可用率和内存变化，一键运行即输出完整日志。
