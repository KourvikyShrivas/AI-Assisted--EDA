"""
src/analysis.py

Pure data-analysis functions for the AI-Assisted EDA dashboard.

Design principles
------------------
- Functions here never call Streamlit and never call the AI model.
- Every function returns plain Python / pandas structures (dicts, lists,
  DataFrames, Series) so that:
    * charts.py can turn them into Plotly figures
    * ai_insights.py can turn them into small "findings" dicts to send to Groq
    * app.py can render them with st.metric / st.dataframe / etc.
- Functions are defensive: if an expected column is missing, they return
  a result dict with an "available": False flag instead of raising.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Known Superstore-style business columns we try to auto-detect.
# Matching is case-insensitive and tolerant of spacing/underscores.
# ---------------------------------------------------------------------------
BUSINESS_COLUMN_CANDIDATES = {
    "sales": ["sales", "revenue", "amount"],
    "profit": ["profit", "margin"],
    "quantity": ["quantity", "qty", "units"],
    "discount": ["discount", "disc"],
    "category": ["category"],
    "sub_category": ["sub-category", "sub_category", "subcategory"],
    "segment": ["segment"],
    "region": ["region"],
}


def _normalize(col: str) -> str:
    return str(col).strip().lower().replace(" ", "").replace("-", "").replace("_", "")


def map_business_columns(df: pd.DataFrame) -> dict:
    """
    Try to map known Superstore-style business fields to actual column
    names present in the dataframe. Returns a dict like:
        {"sales": "Sales", "profit": None, ...}
    """
    normalized_lookup = {_normalize(c): c for c in df.columns}
    mapping = {}
    for key, candidates in BUSINESS_COLUMN_CANDIDATES.items():
        found = None
        for cand in candidates:
            norm_cand = _normalize(cand)
            if norm_cand in normalized_lookup:
                found = normalized_lookup[norm_cand]
                break
        mapping[key] = found
    return mapping


def detect_column_types(df: pd.DataFrame) -> dict:
    """
    Classify columns into numeric / categorical / date buckets without
    hard-coding any column names.
    """
    numeric_cols = []
    date_cols = []
    categorical_cols = []

    for col in df.columns:
        series = df[col]

        if pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
            continue

        if pd.api.types.is_datetime64_any_dtype(series):
            date_cols.append(col)
            continue

        # Try to parse as a date if the column name hints at it or values look date-like
        if series.dtype == object:
            name_hint = any(k in col.lower() for k in ["date", "time", "order", "ship"])
            sample = series.dropna().astype(str).head(20)
            if len(sample) > 0:
                try:
                    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                    success_ratio = parsed.notna().mean()
                except (ValueError, TypeError):
                    success_ratio = 0.0
                if name_hint and success_ratio > 0.6:
                    date_cols.append(col)
                    continue

        categorical_cols.append(col)

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "date": date_cols,
    }


def load_and_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """
    Light, non-destructive normalization applied right after upload:
    - strip whitespace from column names
    - attempt to parse detected date columns into real datetime dtype
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    col_types = detect_column_types(df)
    for col in col_types["date"]:
        try:
            df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")
        except (ValueError, TypeError):
            pass

    return df


# ---------------------------------------------------------------------------
# 1. Dataset overview
# ---------------------------------------------------------------------------
def dataset_overview(df: pd.DataFrame) -> dict:
    col_types = detect_column_types(df)
    memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "numeric_cols": col_types["numeric"],
        "categorical_cols": col_types["categorical"],
        "date_cols": col_types["date"],
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(float(memory_mb), 2),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }


# ---------------------------------------------------------------------------
# 2. Missing value analysis
# ---------------------------------------------------------------------------
def missing_value_analysis(df: pd.DataFrame) -> dict:
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100) if len(df) else missing_count * 0.0

    table = pd.DataFrame({
        "column": missing_count.index,
        "missing_count": missing_count.values,
        "missing_pct": missing_pct.round(2).values,
    }).sort_values("missing_count", ascending=False)

    table = table[table["missing_count"] > 0].reset_index(drop=True)

    return {
        "table": table,
        "total_missing_cells": int(missing_count.sum()),
        "columns_with_missing": table["column"].tolist(),
        "worst_column": table.iloc[0]["column"] if len(table) else None,
        "worst_column_pct": float(table.iloc[0]["missing_pct"]) if len(table) else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Univariate analysis (generic numeric column)
# ---------------------------------------------------------------------------
def univariate_numeric_stats(df: pd.DataFrame, column: str) -> dict:
    if column is None or column not in df.columns:
        return {"available": False, "column": column}

    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        return {"available": False, "column": column}

    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower_bound, upper_bound = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = series[(series < lower_bound) | (series > upper_bound)]

    return {
        "available": True,
        "column": column,
        "count": int(series.count()),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std()) if series.count() > 1 else 0.0,
        "min": float(series.min()),
        "max": float(series.max()),
        "q1": float(q1),
        "q3": float(q3),
        "skew": float(series.skew()) if series.count() > 2 else 0.0,
        "outlier_count": int(outliers.shape[0]),
        "outlier_pct": round(float(outliers.shape[0] / series.count() * 100), 2),
        "series": series,
    }


# ---------------------------------------------------------------------------
# 4. Category & Segment analysis
# ---------------------------------------------------------------------------
def category_segment_analysis(df: pd.DataFrame, group_col: str, value_col: str, agg: str = "sum") -> dict:
    if group_col is None or value_col is None or group_col not in df.columns or value_col not in df.columns:
        return {"available": False, "group_col": group_col, "value_col": value_col}

    numeric_values = pd.to_numeric(df[value_col], errors="coerce")
    working = pd.DataFrame({group_col: df[group_col], value_col: numeric_values}).dropna()

    if working.empty:
        return {"available": False, "group_col": group_col, "value_col": value_col}

    grouped = working.groupby(group_col)[value_col].agg(agg).sort_values(ascending=False)
    table = grouped.reset_index()

    return {
        "available": True,
        "group_col": group_col,
        "value_col": value_col,
        "agg": agg,
        "table": table,
        "top": table.iloc[0].to_dict() if len(table) else None,
        "bottom": table.iloc[-1].to_dict() if len(table) else None,
        "n_groups": int(table.shape[0]),
    }


# ---------------------------------------------------------------------------
# 5. Regional analysis (reuses category_segment_analysis under the hood)
# ---------------------------------------------------------------------------
def regional_analysis(df: pd.DataFrame, region_col: str, sales_col: str, profit_col: str) -> dict:
    if region_col is None or region_col not in df.columns:
        return {"available": False}

    result = {"available": True, "region_col": region_col}

    if sales_col and sales_col in df.columns:
        result["sales_by_region"] = category_segment_analysis(df, region_col, sales_col, "sum")
    if profit_col and profit_col in df.columns:
        result["profit_by_region"] = category_segment_analysis(df, region_col, profit_col, "sum")

    return result


# ---------------------------------------------------------------------------
# 6. Bivariate analysis
# ---------------------------------------------------------------------------
def bivariate_numeric_analysis(df: pd.DataFrame, col_x: str, col_y: str) -> dict:
    if col_x is None or col_y is None or col_x not in df.columns or col_y not in df.columns:
        return {"available": False, "col_x": col_x, "col_y": col_y}

    x = pd.to_numeric(df[col_x], errors="coerce")
    y = pd.to_numeric(df[col_y], errors="coerce")
    paired = pd.DataFrame({col_x: x, col_y: y}).dropna()

    if len(paired) < 3:
        return {"available": False, "col_x": col_x, "col_y": col_y}

    corr = float(paired[col_x].corr(paired[col_y]))

    return {
        "available": True,
        "col_x": col_x,
        "col_y": col_y,
        "correlation": round(corr, 3),
        "n_points": int(len(paired)),
        "data": paired,
    }


def correlation_matrix(df: pd.DataFrame, numeric_cols: list) -> dict:
    cols = [c for c in numeric_cols if c in df.columns]
    if len(cols) < 2:
        return {"available": False}

    corr_df = df[cols].apply(pd.to_numeric, errors="coerce").corr()

    # Find strongest non-self correlation pair for narrative purposes
    strongest_pair, strongest_val = None, 0.0
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            val = corr_df.loc[c1, c2]
            if pd.notna(val) and abs(val) > abs(strongest_val):
                strongest_val = float(val)
                strongest_pair = (c1, c2)

    return {
        "available": True,
        "matrix": corr_df,
        "strongest_pair": strongest_pair,
        "strongest_value": round(strongest_val, 3) if strongest_pair else None,
    }


# ---------------------------------------------------------------------------
# 7. Final business insights (aggregated statistics only — no invented data)
# ---------------------------------------------------------------------------
def final_business_summary(df: pd.DataFrame, business_cols: dict) -> dict:
    summary = {"available": False}
    sales_col = business_cols.get("sales")
    profit_col = business_cols.get("profit")
    category_col = business_cols.get("category")
    region_col = business_cols.get("region")
    segment_col = business_cols.get("segment")

    findings = {}

    if sales_col and sales_col in df.columns:
        sales = pd.to_numeric(df[sales_col], errors="coerce").dropna()
        if not sales.empty:
            findings["total_sales"] = float(sales.sum())
            findings["avg_sales"] = float(sales.mean())

    if profit_col and profit_col in df.columns:
        profit = pd.to_numeric(df[profit_col], errors="coerce").dropna()
        if not profit.empty:
            findings["total_profit"] = float(profit.sum())
            findings["profit_margin_pct"] = (
                round(float(profit.sum() / findings["total_sales"] * 100), 2)
                if findings.get("total_sales") else None
            )
            loss_making = (profit < 0).sum()
            findings["loss_making_transactions_pct"] = round(float(loss_making / len(profit) * 100), 2)

    if category_col and sales_col and category_col in df.columns and sales_col in df.columns:
        cat_result = category_segment_analysis(df, category_col, sales_col, "sum")
        if cat_result["available"]:
            findings["top_category"] = cat_result["top"]

    if region_col and profit_col and region_col in df.columns and profit_col in df.columns:
        region_result = category_segment_analysis(df, region_col, profit_col, "sum")
        if region_result["available"]:
            findings["best_region_by_profit"] = region_result["top"]
            findings["worst_region_by_profit"] = region_result["bottom"]

    if segment_col and sales_col and segment_col in df.columns and sales_col in df.columns:
        seg_result = category_segment_analysis(df, segment_col, sales_col, "sum")
        if seg_result["available"]:
            findings["top_segment"] = seg_result["top"]

    summary["available"] = len(findings) > 0
    summary["findings"] = findings
    return summary