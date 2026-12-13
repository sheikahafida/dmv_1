"""Grafik Plotly dengan palet StrokeLens."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

TEAL, AQUA, LEAF, MINT, YELLOW = "#57909A", "#A5DBD2", "#8DC26F", "#B7DF8F", "#F6D80A"
INK, GRID = "#263638", "#E6EFED"
SERIES = [TEAL, AQUA, LEAF, MINT, "#2F6670"]


def style(fig, height=330, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=30, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", color=INK, size=12),
        showlegend=legend, legend=dict(orientation="h", y=1.12, x=0),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color=INK),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def class_donut(negative, positive):
    total = negative + positive
    fig = go.Figure(go.Pie(
        labels=["Non-Stroke (0)", "Stroke (1)"], values=[negative, positive], hole=0.66, sort=False,
        marker=dict(colors=[TEAL, YELLOW], line=dict(color="#FFFFFF", width=3)),
        texttemplate="%{value:,}<br>%{percent:.1%}", textposition="outside",
        hovertemplate="%{label}<br>%{value:,} observasi (%{percent:.2%})<extra></extra>",
    ))
    fig.add_annotation(text=f"<b>{positive / total:.1%}</b><br>stroke", showarrow=False, font_size=18)
    fig = style(fig, 320)
    fig.update_layout(margin=dict(l=40, r=40, t=40, b=40), legend=dict(y=-0.12))
    return fig


def bars(categories, values, text, color, y_title, hover, height=340):
    fig = go.Figure(go.Bar(
        x=categories, y=values, text=text, textposition="outside", cliponaxis=False,
        marker=dict(color=color, cornerradius=9), hovertext=hover, hoverinfo="text",
    ))
    fig = style(fig, height, legend=False)
    fig.update_yaxes(title=y_title, range=[0, max(list(values) + [1e-9]) * 1.2])
    fig.update_xaxes(type="category")
    return fig


def horizontal_bars(labels, values, colors, x_title, errors=None, text=None, height=380):
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", text=text, textposition="auto",
        marker=dict(color=colors, cornerradius=7),
        error_x=dict(type="data", array=errors, color="#536769", thickness=1.2) if errors is not None else None,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig = style(fig, height, legend=False)
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(title=x_title, zeroline=True, zerolinecolor=INK)
    return fig


def heatmap(pivot, metric_label):
    z = pivot.to_numpy(dtype=float)
    low, high = np.nanmin(z), np.nanmax(z)
    span = (high - low) or 1.0
    fig = go.Figure(go.Heatmap(
        z=z, x=list(pivot.columns), y=list(pivot.index), xgap=4, ygap=4, showscale=False,
        colorscale=[[0, "#F1F9F7"], [0.5, AQUA], [1, TEAL]], zmin=low, zmax=low + span,
        hoverongaps=False,
        hovertemplate="%{y}<br>%{x}<br>" + metric_label + ": %{z:.3f}<extra></extra>",
    ))
    for i, row in enumerate(pivot.index):
        for j, col in enumerate(pivot.columns):
            value = z[i, j]
            missing = np.isnan(value)
            strong = not missing and (value - low) / span > 0.75
            fig.add_annotation(x=col, y=row, showarrow=False, text="N/A" if missing else f"{value:.3f}",
                               font=dict(color="#FFFFFF" if strong else INK, size=12))
    fig = style(fig, 340, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    return fig


def threshold_curves(thresholds, curves, current, validated):
    fig = go.Figure()
    for (name, values), color, dash in zip(curves.items(), [TEAL, LEAF, "#263638"], ["solid", "dash", "dot"]):
        fig.add_trace(go.Scatter(x=thresholds, y=values, name=name, mode="lines",
                                 line=dict(color=color, width=3, dash=dash)))
    fig.add_vline(x=current, line=dict(color=YELLOW, width=5))
    fig.add_vline(x=validated, line=dict(color=INK, width=1, dash="dash"),
                  annotation_text=f"acuan {validated:.3f}", annotation_position="bottom right")
    fig = style(fig, 300)
    fig.update_xaxes(title="Threshold", range=[0, 1])
    fig.update_yaxes(title="Nilai", range=[0, 1.02])
    return fig


def waterfall(base, labels, contributions, final):
    fig = go.Figure(go.Waterfall(
        orientation="h", base=0,
        measure=["absolute"] + ["relative"] * len(contributions) + ["total"],
        y=["Base value"] + labels + ["Skor model"], x=[base] + contributions + [final],
        text=[f"{base:.3f}"] + [f"{v:+.3f}" for v in contributions] + [f"{final:.3f}"],
        textposition="outside", cliponaxis=False,
        increasing=dict(marker=dict(color=YELLOW)), decreasing=dict(marker=dict(color=TEAL)),
        totals=dict(marker=dict(color="#263638")), connector=dict(line=dict(color=GRID)),
        hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    fig = style(fig, 440, legend=False)
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(title="Skor model (bukan persentase risiko)")
    return fig
