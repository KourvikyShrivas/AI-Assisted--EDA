"""
app.py

AI-Assisted EDA - a production-ready Streamlit dashboard for exploratory
data analysis with AI-generated business insights (Groq).

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from pathlib import Path

from src import analysis, charts
from src.ai_insights import generate_ai_insight, is_ai_available

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI-Assisted EDA",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_PATH = BASE_DIR / "data" / "sample_datastore.csv"


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_uploaded_csv(file) -> pd.DataFrame:
    encodings_to_try = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    last_error = None
    for enc in encodings_to_try:
        try:
            file.seek(0)
            df = pd.read_csv(file, encoding=enc)
            return analysis.load_and_prepare(df)
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_error = exc
            continue
    raise ValueError(f"Could not parse CSV with common encodings: {last_error}")


@st.cache_data(show_spinner=False)
def load_sample_dataset() -> pd.DataFrame:
    df = pd.read_csv(SAMPLE_DATA_PATH)
    return analysis.load_and_prepare(df)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar():
    st.sidebar.title("AI-Assisted EDA")
    st.sidebar.caption("Dataset & analysis controls")

    st.sidebar.subheader("1. Dataset")
    uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    use_sample = st.sidebar.checkbox("Use sample Superstore dataset", value=uploaded_file is None)

    df = None
    source_label = None

    if uploaded_file is not None:
        try:
            df = load_uploaded_csv(uploaded_file)
            source_label = f"Uploaded file: {uploaded_file.name}"
        except ValueError as exc:
            st.sidebar.error(f"Could not read file: {exc}")
    elif use_sample:
        df = load_sample_dataset()
        source_label = "Sample Superstore dataset"

    st.sidebar.divider()
    st.sidebar.subheader("2. Dataset Information")
    if df is not None:
        st.sidebar.write(source_label)
        st.sidebar.metric("Rows", f"{df.shape[0]:,}")
        st.sidebar.metric("Columns", f"{df.shape[1]:,}")
    else:
        st.sidebar.info("Upload a CSV or select the sample dataset to begin.")

    st.sidebar.divider()
    st.sidebar.subheader("3. Analysis Navigation")
    section = st.sidebar.radio(
        "Jump to section",
        [
            "Dataset Overview",
            "Missing Values",
            "Univariate Analysis",
            "Category & Segment",
            "Regional Analysis",
            "Bivariate Analysis",
            "Final Business Insights",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.subheader("4. AI Insight Controls")
    ai_enabled = st.sidebar.toggle("Enable AI insights", value=True)
    if not is_ai_available():
        st.sidebar.warning(
            "GROQ_API_KEY not found in secrets. AI insights will show a "
            "fallback message until it is configured."
        )

    return df, section, ai_enabled


# ---------------------------------------------------------------------------
# Reusable UI helpers
# ---------------------------------------------------------------------------
def ai_insight_block(step_name: str, findings: dict, ai_enabled: bool, key: str):
    with st.expander("AI Insight", expanded=False, icon=":material/auto_awesome:"):
        if not ai_enabled:
            st.caption("AI insights are turned off. Enable them from the sidebar.")
            return
        if not findings:
            st.caption("Not enough computed data available for an AI insight here.")
            return

        if st.button("Generate insight", key=f"btn_{key}"):
            with st.spinner("Analyzing computed findings..."):
                insight = generate_ai_insight(step_name, findings)
            st.session_state[f"insight_{key}"] = insight

        cached_insight = st.session_state.get(f"insight_{key}")
        if cached_insight:
            st.write(cached_insight)
        else:
            st.caption("Click 'Generate insight' to get an AI interpretation of this section.")


def kpi_row(df: pd.DataFrame, business_cols: dict):
    cols_to_show = []
    if business_cols.get("sales"):
        cols_to_show.append(("Total Sales", business_cols["sales"], "sum"))
    if business_cols.get("profit"):
        cols_to_show.append(("Total Profit", business_cols["profit"], "sum"))
    if business_cols.get("quantity"):
        cols_to_show.append(("Total Quantity", business_cols["quantity"], "sum"))
    if business_cols.get("discount"):
        cols_to_show.append(("Avg Discount", business_cols["discount"], "mean"))

    if not cols_to_show:
        st.info("No standard business columns (Sales, Profit, Quantity, Discount) detected for KPI cards.")
        return

    kpi_cols = st.columns(len(cols_to_show))
    for (label, col, agg), kpi_col in zip(cols_to_show, kpi_cols):
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            value_display = "N/A"
        elif agg == "sum":
            value_display = f"{series.sum():,.2f}"
        else:
            value_display = f"{series.mean():,.2f}"
        kpi_col.metric(label, value_display)


# ---------------------------------------------------------------------------
# Section renderers
# ---------------------------------------------------------------------------
def render_dataset_overview(df, ai_enabled):
    st.header("Dataset Overview")
    overview = analysis.dataset_overview(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{overview['n_rows']:,}")
    c2.metric("Columns", f"{overview['n_cols']:,}")
    c3.metric("Duplicate Rows", f"{overview['duplicate_rows']:,}")
    c4.metric("Memory Usage", f"{overview['memory_mb']} MB")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Column Types")
        st.write(f"Numeric ({len(overview['numeric_cols'])}): {', '.join(overview['numeric_cols']) or 'None'}")
        st.write(f"Categorical ({len(overview['categorical_cols'])}): {', '.join(overview['categorical_cols']) or 'None'}")
        st.write(f"Date ({len(overview['date_cols'])}): {', '.join(overview['date_cols']) or 'None'}")
    with col_b:
        st.subheader("Preview")
        st.dataframe(df.head(10), use_container_width=True, height=280)

    findings = {
        "rows": overview["n_rows"],
        "columns": overview["n_cols"],
        "duplicate_rows": overview["duplicate_rows"],
        "numeric_column_count": len(overview["numeric_cols"]),
        "categorical_column_count": len(overview["categorical_cols"]),
        "date_column_count": len(overview["date_cols"]),
    }
    ai_insight_block("Dataset Overview", findings, ai_enabled, key="overview")


def render_missing_values(df, ai_enabled):
    st.header("Missing Value Analysis")
    result = analysis.missing_value_analysis(df)

    if result["total_missing_cells"] == 0:
        st.success("No missing values detected in this dataset.")
    else:
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Total Missing Cells", f"{result['total_missing_cells']:,}")
            st.metric("Columns Affected", f"{len(result['columns_with_missing']):,}")
            st.dataframe(result["table"], use_container_width=True, height=280)
        with c2:
            fig = charts.missing_values_bar(result["table"])
            if fig:
                st.plotly_chart(fig, use_container_width=True)

    findings = {
        "total_missing_cells": result["total_missing_cells"],
        "columns_with_missing": result["columns_with_missing"],
        "worst_column": result["worst_column"],
        "worst_column_missing_pct": result["worst_column_pct"],
    }
    ai_insight_block("Missing Value Analysis", findings, ai_enabled, key="missing")


def render_univariate(df, business_cols, ai_enabled):
    st.header("Univariate Analysis")

    target_cols = [c for c in [business_cols.get("sales"), business_cols.get("profit"),
                                business_cols.get("quantity"), business_cols.get("discount")]
                   if c and c in df.columns]

    if not target_cols:
        numeric_cols = analysis.detect_column_types(df)["numeric"]
        if not numeric_cols:
            st.warning("No numeric columns available for univariate analysis.")
            return
        st.info("Standard Sales/Profit/Quantity/Discount columns not found. Choose numeric columns to analyze instead.")
        target_cols = st.multiselect("Numeric columns", numeric_cols, default=numeric_cols[:2])

    tabs = st.tabs(target_cols) if target_cols else []
    for tab, col in zip(tabs, target_cols):
        with tab:
            stats = analysis.univariate_numeric_stats(df, col)
            if not stats["available"]:
                st.warning(f"Column '{col}' could not be analyzed (no valid numeric values).")
                continue

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Mean", f"{stats['mean']:.2f}")
            m2.metric("Median", f"{stats['median']:.2f}")
            m3.metric("Std Dev", f"{stats['std']:.2f}")
            m4.metric("Skew", f"{stats['skew']:.2f}")
            m5.metric("Outliers", f"{stats['outlier_count']} ({stats['outlier_pct']}%)")

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.plotly_chart(charts.numeric_distribution(stats["series"], col), use_container_width=True)
            with chart_col2:
                st.plotly_chart(charts.numeric_boxplot(stats["series"], col), use_container_width=True)

            findings = {k: v for k, v in stats.items() if k not in ("series", "available")}
            ai_insight_block(f"Univariate Analysis - {col}", findings, ai_enabled, key=f"univariate_{col}")


def render_category_segment(df, business_cols, ai_enabled):
    st.header("Category & Segment Analysis")

    category_col = business_cols.get("category")
    sub_category_col = business_cols.get("sub_category")
    segment_col = business_cols.get("segment")
    sales_col = business_cols.get("sales")

    if not sales_col:
        numeric_cols = analysis.detect_column_types(df)["numeric"]
        sales_col = st.selectbox("Value column to aggregate", numeric_cols) if numeric_cols else None

    categorical_available = analysis.detect_column_types(df)["categorical"]
    if not category_col and categorical_available:
        category_col = st.selectbox("Category-like column", categorical_available)

    if not sales_col or not category_col:
        st.warning("Not enough categorical/numeric columns detected for this analysis.")
        return

    col1, col2 = st.columns(2)
    combined_findings = {}

    with col1:
        st.subheader(f"By {category_col}")
        result = analysis.category_segment_analysis(df, category_col, sales_col, "sum")
        if result["available"]:
            st.plotly_chart(
                charts.grouped_bar(result["table"], category_col, sales_col, f"{sales_col} by {category_col}"),
                use_container_width=True,
            )
            combined_findings["by_category"] = {"top": result["top"], "bottom": result["bottom"]}
        else:
            st.info("Not enough data to analyze this column.")

    with col2:
        if sub_category_col and sub_category_col in df.columns:
            st.subheader(f"By {sub_category_col}")
            result_sub = analysis.category_segment_analysis(df, sub_category_col, sales_col, "sum")
            if result_sub["available"]:
                st.plotly_chart(
                    charts.grouped_bar(result_sub["table"], sub_category_col, sales_col, f"{sales_col} by {sub_category_col}"),
                    use_container_width=True,
                )
                combined_findings["by_sub_category"] = {"top": result_sub["top"], "bottom": result_sub["bottom"]}
        elif segment_col and segment_col in df.columns:
            st.subheader(f"By {segment_col}")
            result_seg = analysis.category_segment_analysis(df, segment_col, sales_col, "sum")
            if result_seg["available"]:
                st.plotly_chart(
                    charts.grouped_bar(result_seg["table"], segment_col, sales_col, f"{sales_col} by {segment_col}"),
                    use_container_width=True,
                )
                combined_findings["by_segment"] = {"top": result_seg["top"], "bottom": result_seg["bottom"]}

    ai_insight_block("Category & Segment Analysis", combined_findings, ai_enabled, key="category_segment")


def render_regional(df, business_cols, ai_enabled):
    st.header("Regional Analysis")

    region_col = business_cols.get("region")
    sales_col = business_cols.get("sales")
    profit_col = business_cols.get("profit")

    if not region_col:
        st.warning("No 'Region' column detected in this dataset. Regional analysis is unavailable.")
        return

    result = analysis.regional_analysis(df, region_col, sales_col, profit_col)
    col1, col2 = st.columns(2)
    findings = {}

    with col1:
        sales_res = result.get("sales_by_region")
        if sales_res and sales_res["available"]:
            st.plotly_chart(
                charts.region_pie(sales_res["table"], region_col, sales_col, f"Sales Share by {region_col}"),
                use_container_width=True,
            )
            findings["sales_by_region_top"] = sales_res["top"]
        else:
            st.info("Sales column not available for regional breakdown.")

    with col2:
        profit_res = result.get("profit_by_region")
        if profit_res and profit_res["available"]:
            st.plotly_chart(
                charts.grouped_bar(profit_res["table"], region_col, profit_col, f"Profit by {region_col}"),
                use_container_width=True,
            )
            findings["profit_by_region_top"] = profit_res["top"]
            findings["profit_by_region_bottom"] = profit_res["bottom"]
        else:
            st.info("Profit column not available for regional breakdown.")

    ai_insight_block("Regional Analysis", findings, ai_enabled, key="regional")


def render_bivariate(df, business_cols, ai_enabled):
    st.header("Bivariate Analysis")

    numeric_cols = analysis.detect_column_types(df)["numeric"]
    if len(numeric_cols) < 2:
        st.warning("At least two numeric columns are required for bivariate analysis.")
        return

    default_x = business_cols.get("sales") if business_cols.get("sales") in numeric_cols else numeric_cols[0]
    default_y = business_cols.get("profit") if business_cols.get("profit") in numeric_cols else numeric_cols[1]

    col1, col2 = st.columns(2)
    col_x = col1.selectbox("X axis", numeric_cols, index=numeric_cols.index(default_x))
    col_y = col2.selectbox("Y axis", numeric_cols, index=numeric_cols.index(default_y))

    result = analysis.bivariate_numeric_analysis(df, col_x, col_y)
    findings = {}

    if result["available"]:
        st.plotly_chart(
            charts.scatter_plot(result["data"], col_x, col_y, result["correlation"]),
            use_container_width=True,
        )
        findings.update({
            "col_x": col_x, "col_y": col_y,
            "correlation": result["correlation"], "n_points": result["n_points"],
        })
    else:
        st.warning("Not enough overlapping numeric data between these two columns.")

    with st.expander("Correlation matrix (all numeric columns)"):
        corr_result = analysis.correlation_matrix(df, numeric_cols)
        if corr_result["available"]:
            st.plotly_chart(charts.correlation_heatmap(corr_result["matrix"]), use_container_width=True)
            if corr_result["strongest_pair"]:
                findings["strongest_correlation_pair"] = corr_result["strongest_pair"]
                findings["strongest_correlation_value"] = corr_result["strongest_value"]

    ai_insight_block("Bivariate Analysis", findings, ai_enabled, key="bivariate")


def render_final_insights(df, business_cols, ai_enabled):
    st.header("Final Business Insights")
    summary = analysis.final_business_summary(df, business_cols)

    if not summary["available"]:
        st.warning(
            "Not enough standard business columns (Sales, Profit, Category, "
            "Region, Segment) were detected to compute a final summary."
        )
        return

    findings = summary["findings"]

    metric_cols = st.columns(3)
    if "total_sales" in findings:
        metric_cols[0].metric("Total Sales", f"{findings['total_sales']:,.2f}")
    if "total_profit" in findings:
        metric_cols[1].metric("Total Profit", f"{findings['total_profit']:,.2f}")
    if "profit_margin_pct" in findings and findings["profit_margin_pct"] is not None:
        metric_cols[2].metric("Profit Margin", f"{findings['profit_margin_pct']}%")

    st.subheader("Computed Highlights")
    for key, value in findings.items():
        st.write(f"- **{key.replace('_', ' ').title()}**: {value}")

    ai_insight_block("Final Business Insights", findings, ai_enabled, key="final")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    st.title("AI-Assisted EDA")
    st.caption("Explore your data. Discover patterns. Get AI-powered business insights.")

    df, section, ai_enabled = render_sidebar()

    if df is None:
        st.info("Upload a CSV file or enable the sample dataset from the sidebar to get started.")
        return

    business_cols = analysis.map_business_columns(df)

    st.divider()
    kpi_row(df, business_cols)
    st.divider()

    section_renderers = {
        "Dataset Overview": lambda: render_dataset_overview(df, ai_enabled),
        "Missing Values": lambda: render_missing_values(df, ai_enabled),
        "Univariate Analysis": lambda: render_univariate(df, business_cols, ai_enabled),
        "Category & Segment": lambda: render_category_segment(df, business_cols, ai_enabled),
        "Regional Analysis": lambda: render_regional(df, business_cols, ai_enabled),
        "Bivariate Analysis": lambda: render_bivariate(df, business_cols, ai_enabled),
        "Final Business Insights": lambda: render_final_insights(df, business_cols, ai_enabled),
    }

    section_renderers[section]()


if __name__ == "__main__":
    main()