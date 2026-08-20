"""
src/charts.py

Turns the plain-data results from src/analysis.py into Plotly figures.
No statistics are computed here - this module only visualizes.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

TEMPLATE = "plotly_white"
COLOR_SEQUENCE = px.colors.qualitative.Safe


def missing_values_bar(missing_table: pd.DataFrame):
    if missing_table.empty:
        return None
    fig = px.bar(
        missing_table,
        x="column",
        y="missing_pct",
        title="Missing Values by Column (%)",
        labels={"column": "Column", "missing_pct": "Missing (%)"},
        color_discrete_sequence=COLOR_SEQUENCE,
        template=TEMPLATE,
    )
    fig.update_layout(xaxis_tickangle=-35, height=420)
    return fig


def numeric_distribution(series: pd.Series, column_name: str):
    fig = px.histogram(
        series,
        nbins=40,
        title=f"Distribution of {column_name}",
        labels={"value": column_name},
        color_discrete_sequence=COLOR_SEQUENCE,
        template=TEMPLATE,
    )
    fig.update_layout(showlegend=False, height=380, yaxis_title="Frequency")
    return fig


def numeric_boxplot(series: pd.Series, column_name: str):
    fig = px.box(
        series,
        title=f"{column_name} - Outlier View",
        labels={"value": column_name},
        color_discrete_sequence=COLOR_SEQUENCE,
        template=TEMPLATE,
    )
    fig.update_layout(showlegend=False, height=380)
    return fig


def grouped_bar(table: pd.DataFrame, group_col: str, value_col: str, title: str, top_n: int = 15):
    plot_df = table.head(top_n)
    fig = px.bar(
        plot_df,
        x=group_col,
        y=value_col,
        title=title,
        labels={group_col: group_col, value_col: value_col},
        color=group_col,
        color_discrete_sequence=COLOR_SEQUENCE,
        template=TEMPLATE,
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-35, height=420)
    return fig


def region_pie(table: pd.DataFrame, group_col: str, value_col: str, title: str):
    fig = px.pie(
        table,
        names=group_col,
        values=value_col,
        title=title,
        color_discrete_sequence=COLOR_SEQUENCE,
        template=TEMPLATE,
        hole=0.35,
    )
    fig.update_layout(height=420)
    return fig


def scatter_plot(data: pd.DataFrame, col_x: str, col_y: str, correlation: float):
    # Note: no trendline (avoids adding statsmodels as a dependency).
    fig = px.scatter(
        data,
        x=col_x,
        y=col_y,
        title=f"{col_x} vs {col_y} (correlation: {correlation})",
        opacity=0.6,
        color_discrete_sequence=COLOR_SEQUENCE,
        template=TEMPLATE,
    )
    fig.update_layout(height=420)
    return fig


def correlation_heatmap(corr_matrix: pd.DataFrame):
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale="RdBu",
            zmid=0,
            text=corr_matrix.round(2).values,
            texttemplate="%{text}",
        )
    )
    fig.update_layout(title="Correlation Matrix", template=TEMPLATE, height=450)
    return fig