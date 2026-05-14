# -*- coding: utf-8 -*-
"""
量化投研数据清洗 Pipeline — 面试展示代码
===========================================
模拟处理 GB 级非结构化 ESG 文本数据与评分的工程化流水线。

核心架构亮点：
  1. 分块读取 (Chunking) + 数据类型向下转型 (Downcasting) —— 应对 OOM
  2. 链式处理 (.pipe()) —— 清晰的数据流水线
  3. 企业级 logging 质控 —— 每道工序输出"处理行数 / 剔除脏数据 / 内存占用"
  4. 一键可运行的脏数据生成器 —— 测试闭环

直接运行: python pipeline.py
"""

import io
import logging
import re
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import wraps
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================================
# 0. 企业级日志系统
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)-8s | %(name)s | "
        "%(message)s"
    ),
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("QuantPipeline")


# ============================================================================
# 1. 数据质控装饰器 —— 每道 .pipe() 工序的"探针"
# ============================================================================

@dataclass
class QCReport:
    """单道工序的质量控制报告"""
    step_name: str
    rows_before: int
    rows_after: int
    rows_removed: int
    mem_mb_before: float
    mem_mb_after: float
    availability_pct: float


# 全局累积质控报告
_qc_reports: list[QCReport] = []


def qc_probe(step_name: str, log_memory: bool = True):
    """
    装饰器：包裹每个 pipe 工序，自动记录行数变化 + 内存占用。

    Args:
        step_name: 工序名称（用于日志输出）
        log_memory: 是否记录内存变化
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(df: pd.DataFrame, *args, **kwargs) -> pd.DataFrame:
            rows_before = len(df)
            mem_before = df.memory_usage(deep=True).sum() / (1024 ** 2)  # MB

            logger.info(
                "=" * 60 + f"\n{' ' * 20}[ 工序: {step_name} ]"
            )
            logger.info(f"  进入行数: {rows_before:,}  |  内存: {mem_before:.2f} MB")

            result = func(df, *args, **kwargs)

            rows_after = len(result)
            mem_after = result.memory_usage(deep=True).sum() / (1024 ** 2)
            rows_removed = rows_before - rows_after
            availability = (rows_after / rows_before * 100) if rows_before > 0 else 100.0

            logger.info(f"  完成行数: {rows_after:,}  |  内存: {mem_after:.2f} MB")
            logger.info(
                f"  剔除行数: {rows_removed:,}  |  "
                f"数据可用率: {availability:.2f}%  |  "
                f"内存变化: {mem_after - mem_before:+.2f} MB"
            )

            if availability < 95.0:
                logger.warning(
                    f"  [WARN] 数据可用率 {availability:.2f}% 低于 95% 阈值！请检查原始数据质量。"
                )
            else:
                logger.info(f"  [OK] 数据可用率达标 (>=95%)")

            report = QCReport(
                step_name=step_name,
                rows_before=rows_before,
                rows_after=rows_after,
                rows_removed=rows_removed,
                mem_mb_before=mem_before,
                mem_mb_after=mem_after,
                availability_pct=availability,
            )
            _qc_reports.append(report)
            return result

        return wrapper
    return decorator


# ============================================================================
# 2. 脏数据生成器 —— 测试闭环
# ============================================================================

def generate_dirty_data(
    n_rows: int = 50_000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    生成含有极端脏数据、HTML 标签、乱码、缺失值的模拟 ESG 数据集。

    字段说明：
      - report_id:     报告唯一 ID
      - company_name:  公司名称（含乱码）
      - report_date:   报告日期（含异常日期）
      - esg_text:      非结构化 ESG 文本（含 HTML 标签、乱码、空值）
      - esg_score:     ESG 综合评分 (0-100, 含极端异常值)
      - env_score:     环境评分
      - social_score:  社会评分
      - gov_score:     治理评分
      - analyst:       分析师姓名（含缺失）
      - sector:        行业分类
      - market_cap:    市值（含负值异常）

    Returns:
        pd.DataFrame: 充满脏数据的模拟数据集
    """
    rng = np.random.default_rng(seed)

    # --- 基础数据 ---
    n = n_rows
    report_ids = [f"RPT-{i:08d}" for i in range(1, n + 1)]

    # 公司名：大部分正常 + 少量乱码
    normal_names = [
        "GreenTech Holdings", "EcoPower Inc.", "SustainCorp", "CleanEnergy Ltd.",
        "BioFuture Group", "CarbonZero PLC", "AquaPure Corp", "SolarDynamics",
        "WindForce Energy", "EarthWise Capital", "RenewAll Industries", "BlueSky Mining",
        "Evergreen Agri", "Circular Economy Co.", "NetZero Partners", "OceanGuard Ltd.",
        "TimberSustain Group", "RecycleTech Inc.", "GreenBuild Corp", "SmartGrid Solutions",
    ]
    garbage_names = [
        "���GreenTech", "Eco\x00Power���", "\x00\x00\xff\xfe", "���", None,
        "�Sustain�Corp�", "Clean\x1fEnergy", "���",
    ]
    companies = rng.choice(normal_names, size=n)
    # 随机替换 2% 为公司名乱码
    garbage_idx = rng.choice(n, size=int(n * 0.02), replace=False)
    companies[garbage_idx] = rng.choice(garbage_names, size=len(garbage_idx))
    # 随机置空 1%
    na_name_idx = rng.choice(
        list(set(range(n)) - set(garbage_idx)),
        size=int(n * 0.01),
        replace=False,
    )
    companies[na_name_idx] = None

    # --- 日期 ---
    base_date = pd.Timestamp("2023-01-01")
    dates = pd.to_datetime(
        rng.integers(0, 365 * 3, size=n), unit="D", origin=base_date
    ).strftime("%Y-%m-%d").tolist()
    # 插入异常日期
    bad_date_idx = rng.choice(n, size=int(n * 0.01), replace=False)
    for idx in bad_date_idx:
        dates[idx] = rng.choice(["2099-13-45", "0000-00-00", "N/A", None])

    # --- ESG 文本（含 HTML 标签） ---
    _html_templates = [
        "<div class='esg-report'><p>{body}</p><br/><span style='color:red'>风险等级：{risk}</span></div>",
        "<html><body><h3>ESG摘要</h3><p>{body}</p><i>更新于{date}</i></body></html>",
        "<p>{body}</p><script>trackView()</script><noscript>请启用JavaScript</noscript>",
        "{body} <!-- 合规审查通过 --> <style>.hidden{{display:none}}</style>",
        "<section id='esg'>{body}<footer>©2024 ESG评级</footer></section>",
    ]
    _bodies = [
        "公司碳排放较去年下降12%，可再生能源使用比例提升至45%。",
        "董事会独立性达78%，女性董事占比33%，ESG治理框架完善。",
        "员工满意度调查得分89/100，工伤率同比下降0.3‰。",
        "供应链审计覆盖率达92%，发现3家供应商存在劳工合规风险。",
        "水资源循环利用率达67%，废弃物填埋量减少23%。",
        "社区投诉3起，已全部妥善解决，社区关系指数A级。",
        "数据隐私保护通过ISO 27701认证，信息安全投入增长40%。",
        "绿色专利数量增长18%，研发投入占比营收5.2%。",
    ]
    _risks = ["低", "中低", "中", "中高", "高"]

    def _gen_text() -> Optional[str]:
        if rng.random() < 0.05:
            return None
        body = rng.choice(_bodies)
        tmpl = rng.choice(_html_templates)
        text = tmpl.format(
            body=body,
            risk=rng.choice(_risks),
            date=datetime.now().strftime("%Y-%m-%d"),
        )
        # 15% 概率混入乱码字符
        if rng.random() < 0.15:
            garbage_chars = ["\x00", "\x1f", "�", "�", "\x0b", "\x0c"]
            insertion = "".join(rng.choice(garbage_chars, size=rng.integers(1, 6)))
            pos = rng.integers(0, len(text)) if text else 0
            text = text[:pos] + insertion + text[pos:]
        return text

    esg_texts = [_gen_text() for _ in range(n)]

    # --- 评分 ---
    # 正常评分分布在 0-100，掺杂极端值
    def _gen_score(na_pct: float = 0.08, outlier_pct: float = 0.03) -> np.ndarray:
        scores = np.round(rng.normal(65, 15, size=n), 1)
        scores = np.clip(scores, 0, 100)
        # 缺失
        na_idx = rng.choice(n, size=int(n * na_pct), replace=False)
        scores[na_idx] = np.nan
        # 极端异常值
        outlier_idx = rng.choice(
            list(set(range(n)) - set(na_idx)),
            size=int(n * outlier_pct),
            replace=False,
        )
        for oi in outlier_idx:
            scores[oi] = rng.choice([-9999.0, 99999.0, -100.0, 500.0, 3.14159])
        return scores

    esg_score = _gen_score()
    env_score = _gen_score()
    social_score = _gen_score()
    gov_score = _gen_score()

    # --- 分析师 ---
    analysts = rng.choice(
        ["张三", "李四", "王五", "赵六", "陈七", "周八", "吴九", "郑十"],
        size=n,
    )
    analysts[rng.choice(n, size=int(n * 0.06), replace=False)] = None

    # --- 行业 ---
    sectors = rng.choice(
        ["能源", "材料", "工业", "消费", "医疗", "金融", "科技", "公用事业"],
        size=n,
    )
    sectors[rng.choice(n, size=int(n * 0.02), replace=False)] = None

    # --- 市值（含负值异常） ---
    market_cap = np.round(rng.lognormal(mean=8, sigma=2, size=n), 2)
    # 2% 变为负值（模拟数据录入错误）
    neg_idx = rng.choice(n, size=int(n * 0.02), replace=False)
    market_cap[neg_idx] *= -1
    # 1% 缺失
    market_cap[rng.choice(
        list(set(range(n)) - set(neg_idx)),
        size=int(n * 0.01),
        replace=False,
    )] = np.nan

    df = pd.DataFrame({
        "report_id": report_ids,
        "company_name": companies,
        "report_date": dates,
        "esg_text": esg_texts,
        "esg_score": esg_score,
        "env_score": env_score,
        "social_score": social_score,
        "gov_score": gov_score,
        "analyst": analysts,
        "sector": sectors,
        "market_cap": market_cap,
    })

    logger.info(f"已生成脏数据: {n_rows:,} 行 x {len(df.columns)} 列")
    logger.info(f"初始内存占用: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
    return df


# ============================================================================
# 3. 内存优化工具
# ============================================================================

def _downcast_integer(col: pd.Series) -> pd.Series:
    """将整数列向下转型为最小够用的 numpy dtype。"""
    if col.dtype == "object":
        return col
    c_min, c_max = col.min(), col.max()
    if pd.isna(c_min) or pd.isna(c_max):
        return col
    for dtype in [np.int8, np.int16, np.int32, np.int64]:
        if (np.iinfo(dtype).min <= c_min) and (c_max <= np.iinfo(dtype).max):
            return col.astype(dtype)
    return col


def _downcast_float(col: pd.Series) -> pd.Series:
    """将浮点列向下转型为 float32（在精度允许范围内）。"""
    if col.dtype == "object":
        return col
    # 检查 float32 是否够用
    c_min, c_max = col.min(), col.max()
    if pd.isna(c_min) or pd.isna(c_max):
        return col
    # np.finfo(np.float32).max ≈ 3.4e38，对于金融数据 float32 通常足够
    if (abs(c_min) < np.finfo(np.float32).max) and (abs(c_max) < np.finfo(np.float32).max):
        return col.astype(np.float32)
    return col


def downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    对 DataFrame 执行全面的数据类型向下转型：
      - object → category (低基数重复字符串列)
      - int64 → int8/16/32 (拟合实际范围)
      - float64 → float32 (金融数据通常无需 double 精度)
    """
    df = df.copy()
    for col in df.columns:
        series = df[col]
        dtype = series.dtype
        col_name = str(dtype)

        # --- 字符串列 → category ---
        if pd.api.types.is_object_dtype(series):
            n_unique = series.nunique(dropna=True)
            n_total = len(series)
            # 去重率 > 5:1 时转为 category 可显著节省内存
            if n_unique > 0 and (n_total / n_unique) > 5:
                df[col] = series.astype("category")
                continue

        # --- 整数列 ---
        if pd.api.types.is_integer_dtype(series):
            df[col] = _downcast_integer(series)
            continue

        # --- 浮点列 ---
        if pd.api.types.is_float_dtype(series):
            df[col] = _downcast_float(series)
            continue

    return df


def simulate_chunked_read(
    df: pd.DataFrame,
    chunk_size: int = 10_000,
    processor: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
) -> pd.DataFrame:
    """
    模拟分块读取：将 DataFrame 按 chunk_size 切分，
    逐块应用处理函数（如清洗），最后 concat。

    这是应对"GB 级数据无法一次读入内存"的核心策略演示。
    """
    n = len(df)
    chunks = []
    logger.info(f"模拟分块读取: 共 {n:,} 行, 每块 {chunk_size:,} 行, 约 {n // chunk_size + 1} 块")

    for i, start in enumerate(range(0, n, chunk_size)):
        end = min(start + chunk_size, n)
        chunk = df.iloc[start:end].copy()
        if processor:
            chunk = processor(chunk)
        chunks.append(chunk)
        logger.info(f"  块 #{i+1}: 行 [{start:,} - {end:,}] 处理完成")

    result = pd.concat(chunks, ignore_index=True)
    logger.info(f"分块读取完成, 合并后: {len(result):,} 行")
    return result


# ============================================================================
# 4. 流水线工序 (Pipeline Steps)
# ============================================================================

@qc_probe("1.非结构化清洗 — HTML标签剥离 & 乱码清理")
def step_clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    清洗非结构化文本列：
      1. 剥离 HTML 标签
      2. 移除控制字符和乱码（保留中英文、数字、常用标点）
      3. 标准化空白符
    """
    df = df.copy()

    text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    logger.info(f"  待清洗文本列: {text_cols}")

    html_pattern = re.compile(r"<[^>]*>", re.DOTALL)
    # 匹配：中文字符、英文字母、数字、常用中英文标点、空格
    clean_pattern = re.compile(
        r"[^一-鿿㐀-䶿"  # 中文汉字
        r"a-zA-Z0-9"                     # 英文 + 数字
        r"\s"                             # 空白
        r"\.\,\;\:\!\?\-\+\=\@\#\$\%\^\&\*\(\)\[\]\{\}\'\"\/\\\|_"  # 标点
        r"　-〿＀-￯"    # 中文标点
        r"]+",
    )

    total_cleaned = 0
    for col in text_cols:
        series = df[col].astype(str)
        # 标记"空值/纯乱码"行
        mask_empty_before = series.isna() | (series.str.strip() == "") | (series == "None")

        # Step 1: 剥离 HTML 标签
        cleaned = series.str.replace(html_pattern, " ", regex=True)
        # Step 2: 移除乱码字符
        cleaned = cleaned.str.replace(clean_pattern, "", regex=True)
        # Step 3: 压缩连续空白
        cleaned = cleaned.str.replace(r"\s+", " ", regex=True).str.strip()
        # Step 4: 将空字符串设回 NaN
        cleaned = cleaned.replace({"": np.nan, "None": np.nan, "nan": np.nan})

        n_cleaned = (mask_empty_before & cleaned.notna()).sum()
        total_cleaned += n_cleaned
        df[col] = cleaned

    logger.info(f"  还原乱码行数: {total_cleaned} (乱码→正常可读)")
    return df


@qc_probe("2.日期标准化 — 统一转为 datetime")
def step_normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """将日期列统一转为 datetime64[ns]，无效日期置为 NaT。"""
    df = df.copy()
    # 日期列可能为 object 或已被上一道工序转为其他类型
    date_cols = [
        c for c in df.columns
        if "date" in c.lower() and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    logger.info(f"  检测到日期列: {date_cols}")

    for col in date_cols:
        before_na = df[col].isna().sum()
        df[col] = pd.to_datetime(df[col], errors="coerce")
        after_na = df[col].isna().sum()
        logger.info(f"  {col}: 无效日期转换 → NaT: {after_na - before_na} 条")

    return df


@qc_probe("3.异常值治理 — 3-sigma + IQR 双轨制")
def step_handle_outliers(
    df: pd.DataFrame,
    method: str = "iqr",
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """
    异常值治理，支持两种策略：
      - 'iqr': 箱线图法，超出 [Q1 - 1.5*IQR, Q3 + 1.5*IQR] 视为异常
      - 'sigma': 3-sigma 法，超出 [μ - 3σ, μ + 3σ] 视为异常

    处理方式：用边界值 Winsorize（缩尾）代替删除，保留样本量。
    对于市值负值等明显逻辑错误，直接剔除。
    """
    df = df.copy()
    score_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # 排除 ID 类列
    score_cols = [c for c in score_cols if "id" not in c.lower()]
    logger.info(f"  待检测数值列: {score_cols}  |  方法: {method}")

    total_clipped = 0

    for col in score_cols:
        series = df[col].dropna()
        if len(series) < 10:
            continue

        # --- 逻辑异常优先处理 ---
        # 负市值：财务数据不可能为负
        if "cap" in col.lower() or "market" in col.lower():
            neg_mask = df[col] < 0
            if neg_mask.sum() > 0:
                df.loc[neg_mask, col] = np.nan
                logger.info(f"  {col}: 剔除负值 → {neg_mask.sum()} 条")

        # ESG 评分应在 [0, 100] 区间，标记越界值为 NaN
        if "score" in col.lower():
            out_of_range = (df[col] < 0) | (df[col] > 100)
            if out_of_range.sum() > 0:
                df.loc[out_of_range, col] = np.nan
                logger.info(f"  {col}: 剔除越界值 [0,100] → {out_of_range.sum()} 条")

        # --- 统计学异常检测 ---
        if method == "iqr":
            Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - multiplier * IQR, Q3 + multiplier * IQR
        else:  # sigma
            mu, sigma = series.mean(), series.std()
            lower, upper = mu - multiplier * sigma, mu + multiplier * sigma

        clip_mask_low = df[col] < lower
        clip_mask_high = df[col] > upper
        n_clipped = clip_mask_low.sum() + clip_mask_high.sum()

        # Winsorize: 缩尾而非删除
        df[col] = df[col].clip(lower=lower, upper=upper)
        total_clipped += n_clipped

        if n_clipped > 0:
            logger.info(
                f"  {col}: Winsorize [{lower:.2f}, {upper:.2f}] → {n_clipped} 条"
            )

    logger.info(f"  总计缩尾处理: {total_clipped} 条")
    return df


@qc_probe("4.缺失值插补")
def step_impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    缺失值插补策略：
      - 数值列：中位数填充（对异常值更鲁棒）
      - 分类列：众数填充
      - 文本列：标记为 "UNKNOWN"
      - 日期列：不填充（保留 NaT）
    """
    df = df.copy()
    total_imputed = 0

    for col in df.columns:
        na_count = df[col].isna().sum()
        if na_count == 0:
            continue

        dtype = df[col].dtype

        if pd.api.types.is_numeric_dtype(dtype):
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"  {col}: 中位数填充 {na_count} 个缺失值 (中位数={median_val:.2f})")

        elif pd.api.types.is_categorical_dtype(dtype) or dtype == "category":
            mode_val = df[col].mode()
            fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "UNKNOWN"
            df[col] = df[col].fillna(fill_val)
            logger.info(f"  {col}: 众数填充 {na_count} 个缺失值 → '{fill_val}'")

        elif pd.api.types.is_object_dtype(dtype):
            df[col] = df[col].fillna("UNKNOWN")
            logger.info(f"  {col}: 'UNKNOWN' 填充 {na_count} 个缺失值")

        elif pd.api.types.is_datetime64_any_dtype(dtype):
            # 日期列保持 NaT，不做插补
            logger.info(f"  {col}: {na_count} 个日期缺失（保留 NaT，不插补）")
            continue

        total_imputed += na_count

    logger.info(f"  总计插补: {total_imputed} 个缺失值")
    return df


@qc_probe("5.数据类型向下转型 — 内存优化")
def step_downcast(df: pd.DataFrame) -> pd.DataFrame:
    """对所有列执行数据类型向下转型，减少内存占用。"""
    return downcast_dataframe(df)


# ============================================================================
# 5. Pipeline 编排
# ============================================================================

def build_pipeline(
    outlier_method: str = "iqr",
    chunk_size: Optional[int] = None,
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """
    构建完整的清洗流水线。

    返回一个 Callable，接受原始 DataFrame，按序执行所有 pipe 工序。
    """

    def pipeline(df: pd.DataFrame) -> pd.DataFrame:
        logger.info("\n" + "█" * 60)
        logger.info("█" + " " * 18 + "量化 ESG 数据清洗 Pipeline 启动")
        logger.info("█" * 60)

        # --- 可选：模拟分块处理 ---
        if chunk_size and len(df) > chunk_size:
            logger.info(f"\n[前置] 触发分块读取模式 (chunk_size={chunk_size:,})")
            # 分块 → 逐块做基础清洗 → 合并后再走精细工序
            df = simulate_chunked_read(
                df,
                chunk_size=chunk_size,
                processor=lambda c: (
                    c.pipe(step_clean_text)
                     .pipe(step_normalize_dates)
                ),
            )
            # 合并后继续剩余工序
            result = (
                df
                .pipe(step_handle_outliers, method=outlier_method)
                .pipe(step_impute_missing)
                .pipe(step_downcast)
            )
        else:
            # 标准链式 Pipe 流水线
            result = (
                df
                .pipe(step_clean_text)
                .pipe(step_normalize_dates)
                .pipe(step_handle_outliers, method=outlier_method)
                .pipe(step_impute_missing)
                .pipe(step_downcast)
            )

        # --- 最终质控报告 ---
        logger.info("\n" + "=" * 60)
        logger.info("  最终质控汇总报告")
        logger.info("=" * 60)

        mem_final = result.memory_usage(deep=True).sum() / (1024 ** 2)
        total_rows_original = _qc_reports[0].rows_before if _qc_reports else 0
        total_rows_final = len(result)

        for r in _qc_reports:
            marker = "[WARN]" if r.availability_pct < 95.0 else "[OK]"
            logger.info(
                f"  {marker} {r.step_name}: "
                f"{r.rows_before:,} → {r.rows_after:,} "
                f"({r.availability_pct:.2f}%) | "
                f"内存: {r.mem_mb_before:.1f} → {r.mem_mb_after:.1f} MB"
            )

        logger.info(
            f"\n  整体: {total_rows_original:,} → {total_rows_final:,} 行 | "
            f"最终内存: {mem_final:.2f} MB | "
            f"工序数: {len(_qc_reports)}"
        )
        logger.info("█" * 60 + "\n")

        return result

    return pipeline


# ============================================================================
# 6. 主入口 —— 一键运行演示
# ============================================================================

def main():
    logger.info("=" * 60)
    logger.info("  量化投研 ESG 数据清洗 Pipeline — 面试演示")
    logger.info(f"  运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)

    # ---- Step A: 生成脏数据 ----
    logger.info("\n[A] 生成模拟脏数据 (50,000 行)...")
    df_dirty = generate_dirty_data(n_rows=50_000, seed=42)

    # 展示数据脏度
    logger.info("\n[B] 数据脏度分析:")
    for col in df_dirty.columns:
        na_cnt = df_dirty[col].isna().sum()
        na_pct = na_cnt / len(df_dirty) * 100
        if na_pct > 0:
            logger.info(f"    {col}: 缺失 {na_cnt} ({na_pct:.1f}%)")

    # 检查 HTML 标签残留
    html_count = 0
    for col in df_dirty.select_dtypes(include=["object"]).columns:
        html_count += df_dirty[col].dropna().astype(str).str.contains(r"<[^>]*>", regex=True).sum()
    logger.info(f"    含 HTML 标签的单元格: {html_count}")

    # 检查极端值
    for col in ["esg_score", "env_score", "social_score", "gov_score"]:
        extreme = ((df_dirty[col] > 100) | (df_dirty[col] < 0)).sum()
        if extreme > 0:
            logger.info(f"    {col}: 极端异常值 {extreme} 条")

    # ---- Step C: 运行 Pipeline ----
    logger.info("\n[C] 启动清洗流水线...")
    pipeline = build_pipeline(outlier_method="iqr", chunk_size=10_000)
    df_clean = pipeline(df_dirty)

    # ---- Step D: 结果预览 ----
    logger.info("\n[D] 清洗结果预览:")
    logger.info(f"\n{df_clean.head(10).to_string()}")
    logger.info(f"\n数据类型分布:\n{df_clean.dtypes.value_counts().to_string()}")
    logger.info(f"\n最终缺失值统计:\n{df_clean.isna().sum().to_string()}")
    logger.info(f"\n最终内存: {df_clean.memory_usage(deep=True).sum() / (1024**2):.2f} MB")

    # ---- Step E: 断言验证 ----
    logger.info("\n[E] 断言验证:")
    assert df_clean["esg_score"].between(0, 100).all(), "ESG评分未收敛到[0,100]区间"
    assert df_clean["market_cap"].ge(0).all(), "存在负市值"
    for col in df_clean.select_dtypes(include=["object"]).columns:
        has_html = df_clean[col].dropna().astype(str).str.contains(r"<[^>]*>", regex=True).any()
        assert not has_html, f"列 {col} 仍有HTML标签残留"
    logger.info("  [OK] 所有断言通过 -- 清洗质量合格")

    logger.info("\n" + "=" * 60)
    logger.info("  Pipeline 演示完成。代码可一键运行。")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
