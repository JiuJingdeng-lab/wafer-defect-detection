"""Interactive Streamlit + Plotly dashboard for Wafer Map Defect Detection & Yield Analysis."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CLASS_NAMES,
    DATA_PROCESSED_DIR,
    DEFECT_CAUSES,
    DEFAULT_MAP_SIZE,
    PROJECT_ROOT,
    RANDOM_SEED,
)
from src.data_utils import generate_single_wafer, generate_synthetic_dataset
from src.features import extract_feature_matrix, extract_wafer_features

MODEL_PATH = DATA_PROCESSED_DIR / "lgbm_baseline.joblib"
BASELINE_METRICS_PATH = PROJECT_ROOT / "docs" / "baseline_metrics.json"
CNN_METRICS_PATH = PROJECT_ROOT / "docs" / "cnn_metrics.json"
BASELINE_CM_PATH = PROJECT_ROOT / "docs" / "confusion_matrix_baseline.png"
CNN_CM_PATH = PROJECT_ROOT / "docs" / "confusion_matrix_cnn.png"

# Dark industrial palette matching .streamlit/config.toml
BG_CARD = "#111827"
BG_PLOT = "#0F172A"
TEXT_MAIN = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
# 0=empty (deep navy), 1=pass (muted silicon teal), 2=fail (crisp amber-coral)
COLOR_EMPTY = "#141D2E"
COLOR_PASS = "#14B8A6"
COLOR_FAIL = "#FB7185"

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
}
.hero-header {
    padding: 1.05rem 1.35rem;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(15,23,42,0.96) 0%, rgba(17,24,39,0.96) 100%);
    border: 1px solid rgba(56,189,248,0.18);
    margin-bottom: 1rem;
}
.hero-eyebrow {
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #38BDF8;
    font-weight: 600;
    margin-bottom: 0.25rem;
}
.hero-title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.25;
}
.hero-sub {
    font-size: 0.84rem;
    color: #94A3B8;
    margin-top: 0.25rem;
    margin-bottom: 0;
}
div[data-testid="stMetric"] {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.72rem;
    color: #94A3B8;
}
div[data-testid="stMetricValue"] {
    font-size: 1.12rem;
    font-weight: 600;
    color: #F8FAFC;
}
h5 {
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    margin-bottom: 0.5rem !important;
}
.cause-box {
    background: #111827;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 0.65rem 0.8rem;
    font-size: 0.8rem;
    color: #CBD5E1;
    line-height: 1.45;
    margin-top: 0.2rem;
    margin-bottom: 1rem;
    min-height: 68px;
}
.legend-row {
    display: flex;
    gap: 1.1rem;
    font-size: 0.8rem;
    color: #94A3B8;
    margin-top: 0.3rem;
    justify-content: center;
}
.legend-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-right: 5px;
    vertical-align: middle;
}
</style>
"""


@st.cache_resource
def load_model():
    """Load the trained LightGBM baseline model, or auto-train on synthetic data."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    from lightgbm import LGBMClassifier

    X, y = generate_synthetic_dataset(
        samples_per_class=120,
        size=DEFAULT_MAP_SIZE,
        seed=RANDOM_SEED,
    )
    X_feat = extract_feature_matrix(X)
    model = LGBMClassifier(
        objective="multiclass",
        num_class=len(CLASS_NAMES),
        n_estimators=150,
        learning_rate=0.05,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    model.fit(X_feat, y)
    return model


def make_wafer_plotly(wafer: np.ndarray, title: str, height: int = 360) -> go.Figure:
    """Build an interactive, hoverable, zoomable Plotly heatmap for a wafer map."""
    status_map = {0: "空白区 (Empty)", 1: "合格 Die (Pass)", 2: "缺陷 Die (Fail)"}
    hover_text = [
        [status_map.get(int(v), str(v)) for v in row] for row in wafer
    ]

    # Discrete colorscale for {0, 1, 2}
    colorscale = [
        [0.0, COLOR_EMPTY],
        [0.33, COLOR_EMPTY],
        [0.34, COLOR_PASS],
        [0.66, COLOR_PASS],
        [0.67, COLOR_FAIL],
        [1.0, COLOR_FAIL],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=wafer,
            text=hover_text,
            zmin=0,
            zmax=2,
            colorscale=colorscale,
            showscale=False,
            hovertemplate="Row: %{y}<br>Col: %{x}<br>Status: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT_MAIN, size=13), x=0.5),
        paper_bgcolor=BG_PLOT,
        plot_bgcolor=BG_PLOT,
        height=height,
        margin=dict(l=16, r=16, t=42, b=16),
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, constrain="domain"),
        yaxis=dict(
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            autorange="reversed",
            scaleanchor="x",
            scaleratio=1,
        ),
    )
    return fig


def make_prob_plotly(labels: list[str], probs: np.ndarray) -> go.Figure:
    """Build an interactive horizontal probability bar chart."""
    order = np.argsort(probs)
    sorted_labels = [labels[i] for i in order]
    sorted_probs = probs[order] * 100.0
    colors = [
        ACCENT_CYAN if i == len(sorted_probs) - 1 else "#334155"
        for i in range(len(sorted_probs))
    ]

    fig = go.Figure(
        data=go.Bar(
            x=sorted_probs,
            y=sorted_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in sorted_probs],
            textposition="outside",
            textfont=dict(color=TEXT_MAIN, size=11),
            hovertemplate="%{y}: <b>%{x:.2f}%</b><extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        height=270,
        margin=dict(l=12, r=36, t=12, b=28),
        xaxis=dict(
            title=dict(text="Confidence (%)", font=dict(color=TEXT_MUTED, size=11)),
            range=[0, max(112, float(sorted_probs.max()) * 1.18)],
            gridcolor="#1E293B",
            tickfont=dict(color=TEXT_MUTED, size=10),
        ),
        yaxis=dict(tickfont=dict(color=TEXT_MAIN, size=11)),
    )
    return fig


def make_radial_profile_plotly(ring_densities: np.ndarray) -> go.Figure:
    """Build an interactive radial defect density curve from center (r=0) to edge (r=1)."""
    ring_labels = ["0.0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]
    y_pct = ring_densities * 100.0

    fig = go.Figure(
        data=go.Scatter(
            x=ring_labels,
            y=y_pct,
            mode="lines+markers",
            line=dict(color=ACCENT_CYAN, width=2.5, shape="spline"),
            marker=dict(size=7, color=COLOR_FAIL, line=dict(color=TEXT_MAIN, width=1)),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
            hovertemplate="Radius %{x}<br>Defect Rate: <b>%{y:.1f}%</b><extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        height=210,
        margin=dict(l=12, r=16, t=16, b=28),
        xaxis=dict(
            title=dict(text="Normalized Radius (Center → Edge)", font=dict(color=TEXT_MUTED, size=10)),
            tickfont=dict(color=TEXT_MUTED, size=10),
            gridcolor="#1E293B",
        ),
        yaxis=dict(
            title=dict(text="Fail Rate (%)", font=dict(color=TEXT_MUTED, size=10)),
            tickfont=dict(color=TEXT_MUTED, size=10),
            gridcolor="#1E293B",
            range=[0, max(105, float(y_pct.max()) * 1.2)],
        ),
    )
    return fig


def render_legend() -> None:
    st.markdown(
        f"""
        <div class="legend-row">
            <span><span class="legend-dot" style="background:{COLOR_EMPTY};border:1px solid #475569;"></span>空白区</span>
            <span><span class="legend-dot" style="background:{COLOR_PASS};"></span>合格 Die</span>
            <span><span class="legend-dot" style="background:{COLOR_FAIL};"></span>缺陷 Die</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_uploaded_wafer(uploaded_file) -> np.ndarray | None:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".npy":
        arr = np.load(uploaded_file)
    elif suffix == ".csv":
        arr = np.loadtxt(uploaded_file, delimiter=",")
    else:
        return None
    if arr.ndim != 2:
        return None
    return np.clip(arr.astype(np.uint8), 0, 2)


def tab_single_detection(model) -> None:
    with st.container(border=True):
        source_mode = st.radio(
            "输入来源",
            options=["模拟晶圆生成", "上传自定义文件 (.npy / .csv)"],
            horizontal=True,
        )

        wafer: np.ndarray | None = None
        true_label: str | None = None

        if source_mode == "模拟晶圆生成":
            c1, c2, c3 = st.columns([1.4, 1.2, 0.8])
            with c1:
                selected_class = st.selectbox("缺陷模式", options=CLASS_NAMES, index=3)
            with c2:
                map_size = st.slider("晶圆分辨率", 24, 48, DEFAULT_MAP_SIZE, step=4)
            with c3:
                st.write("")
                st.write("")
                if st.button("随机重绘", type="primary", use_container_width=True):
                    st.session_state["single_seed"] = int(np.random.randint(0, 100000))
            seed = st.session_state.get("single_seed", 42)
            wafer = generate_single_wafer(
                selected_class, size=map_size, rng=np.random.default_rng(seed)
            )
            true_label = selected_class
        else:
            uploaded = st.file_uploader(
                "上传 2D 晶圆矩阵文件（编码：0=空白, 1=合格, 2=缺陷）",
                type=["npy", "csv"],
            )
            if uploaded is not None:
                wafer = load_uploaded_wafer(uploaded)
                if wafer is None:
                    st.error("文件格式不符合要求，请确保是 2D 数值矩阵。")
                    return

    if wafer is None:
        st.info("请上传一个 `.npy` 或 `.csv` 晶圆图文件开始检测。")
        return

    feat = extract_wafer_features(wafer)
    probs = model.predict_proba(feat.reshape(1, -1))[0]
    pred_id = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_id]
    confidence = float(probs[pred_id])

    total_empty = int((wafer == 0).sum())
    total_pass = int((wafer == 1).sum())
    total_fail = int((wafer == 2).sum())

    # Top row: symmetric 2-column inspection view
    top_left, top_right = st.columns([1, 1.2], gap="large")

    with top_left:
        with st.container(border=True):
            plot_title = (
                f"Wafer Map  |  True: {true_label}"
                if true_label
                else "Interactive Wafer Map"
            )
            st.plotly_chart(
                make_wafer_plotly(wafer, plot_title, height=330),
                use_container_width=True,
                config={"displayModeBar": True, "scrollZoom": True},
            )
            render_legend()

    with top_right:
        m1, m2, m3 = st.columns(3)
        m1.metric("预测缺陷类型", pred_label)
        m2.metric("预测置信度", f"{confidence * 100:.2f}%")
        m3.metric("全局缺陷率", f"{feat[0] * 100:.2f}%")

        if true_label is not None:
            if pred_label == true_label:
                st.success(f"检测一致：模型预测与真实标签 `{true_label}` 完全匹配。")
            else:
                st.warning(f"检测偏差：真实标签为 `{true_label}`，模型预测为 `{pred_label}`。")

        st.info(f"**工艺根因诊断：** {DEFECT_CAUSES[pred_label]}")

        # Compact Top-3 candidate confidence bars (avoids wasted 9-bar chart)
        with st.container(border=True):
            st.markdown("##### Top-3 候选类别置信度")
            top3_idx = np.argsort(probs)[::-1][:3]
            for idx in top3_idx:
                pct = float(probs[idx]) * 100.0
                label_col, bar_col, val_col = st.columns([1.2, 3.0, 0.9])
                label_col.caption(f"**{CLASS_NAMES[idx]}**")
                bar_col.progress(min(max(float(probs[idx]), 0.0), 1.0))
                val_col.caption(f"{pct:.2f}%")

    # Bottom row: balanced analytics cards
    bot_left, bot_right = st.columns([1.2, 1], gap="large")
    with bot_left:
        with st.container(border=True):
            st.markdown("##### 径向缺陷密度曲线（Radial Profile）")
            st.plotly_chart(
                make_radial_profile_plotly(feat[1:6]),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with bot_right:
        with st.container(border=True):
            st.markdown("##### 晶圆统计与关键几何特征")
            d1, d2, d3 = st.columns(3)
            d1.metric("合格 Die", f"{total_pass}")
            d2.metric("缺陷 Die", f"{total_fail}")
            d3.metric("空白区", f"{total_empty}")

            f1, f2, f3 = st.columns(3)
            f1.metric("中心-边缘差", f"{feat[6]:+.3f}")
            f2.metric("扇区标准差", f"{feat[16]:.3f}")
            f3.metric("长短轴比", f"{feat[23]:.2f}")


def tab_batch_simulation(model) -> None:
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.3, 1.3, 0.8])
        with c1:
            batch_size = st.slider("批次晶圆数量", 12, 60, 24, step=6)
        with c2:
            normal_ratio = st.slider("正常晶圆比例 (none)", 0.2, 0.8, 0.5, step=0.05)
        with c3:
            st.write("")
            st.write("")
            if st.button("生成新批次", type="primary", use_container_width=True):
                st.session_state["batch_seed"] = int(np.random.randint(0, 100000))

    seed = st.session_state.get("batch_seed", 2026)
    rng = np.random.default_rng(seed)
    defect_only = [c for c in CLASS_NAMES if c != "none"]

    wafers: list[np.ndarray] = []
    true_labels: list[str] = []
    for _ in range(batch_size):
        label = "none" if rng.random() < normal_ratio else str(rng.choice(defect_only))
        wafers.append(generate_single_wafer(label, size=DEFAULT_MAP_SIZE, rng=rng))
        true_labels.append(label)

    X_batch = np.stack(wafers, axis=0)
    preds = [CLASS_NAMES[int(i)] for i in model.predict(extract_feature_matrix(X_batch))]
    correct = sum(p == t for p, t in zip(preds, true_labels))
    yield_rate = sum(p == "none" for p in preds) / batch_size

    k1, k2, k3 = st.columns(3)
    k1.metric("批次总数", f"{batch_size} 片")
    k2.metric("预测良率 (Yield)", f"{yield_rate * 100:.1f}%")
    k3.metric("批量识别准确率", f"{correct / batch_size * 100:.1f}%")

    counts = pd.Series(preds).value_counts().reindex(CLASS_NAMES, fill_value=0)
    with st.container(border=True):
        fig = go.Figure(
            data=go.Bar(
                x=CLASS_NAMES,
                y=counts.values,
                marker=dict(color=ACCENT_CYAN),
                hovertemplate="%{x}: <b>%{y}</b> 片<extra></extra>",
            )
        )
        fig.update_layout(
            title=dict(text="Batch Defect Distribution", font=dict(color=TEXT_MAIN, size=13), x=0.5),
            paper_bgcolor=BG_CARD,
            plot_bgcolor=BG_CARD,
            height=260,
            margin=dict(l=16, r=16, t=42, b=28),
            xaxis=dict(tickfont=dict(color=TEXT_MAIN, size=11)),
            yaxis=dict(title="Count", tickfont=dict(color=TEXT_MUTED, size=10), gridcolor="#1E293B"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("##### 批次晶圆抽样预览（前 8 片，可悬停查看）")
    cols = st.columns(4)
    for i in range(min(8, batch_size)):
        with cols[i % 4]:
            st.plotly_chart(
                make_wafer_plotly(wafers[i], f"#{i+1} · {preds[i]}", height=220),
                use_container_width=True,
                config={"displayModeBar": False},
                key=f"batch_wafer_{seed}_{i}",
            )


def tab_defect_gallery() -> None:
    st.markdown("##### 9 类标准晶圆缺陷图谱与半导体工艺根因速查（支持悬停查看）")
    rng = np.random.default_rng(7)
    cols = st.columns(3, gap="medium")
    for idx, name in enumerate(CLASS_NAMES):
        with cols[idx % 3]:
            wafer = generate_single_wafer(name, size=DEFAULT_MAP_SIZE, rng=rng)
            st.plotly_chart(
                make_wafer_plotly(wafer, f"[{idx}] {name}", height=260),
                use_container_width=True,
                config={"displayModeBar": False},
                key=f"gallery_{idx}",
            )
            st.markdown(
                f'<div class="cause-box"><strong style="color:#38BDF8;">{name}</strong> · {DEFECT_CAUSES[name]}</div>',
                unsafe_allow_html=True,
            )


def tab_model_comparison() -> None:
    rows = []
    for path in (BASELINE_METRICS_PATH, CNN_METRICS_PATH):
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("暂无评估指标文件，请先运行 `python -m src.train_baseline` 或 `python -m src.train_cnn`。")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        if BASELINE_CM_PATH.exists():
            with st.container(border=True):
                st.image(
                    str(BASELINE_CM_PATH),
                    caption="LightGBM Baseline 混淆矩阵",
                    use_container_width=True,
                )
    with c2:
        if CNN_CM_PATH.exists():
            with st.container(border=True):
                st.image(
                    str(CNN_CM_PATH),
                    caption="PyTorch WaferCNN 混淆矩阵",
                    use_container_width=True,
                )
        else:
            st.info("运行 `python -m src.train_cnn --epochs 15 --use-class-weights` 后，此处会自动展示 CNN 混淆矩阵。")


def main() -> None:
    st.set_page_config(
        page_title="WaferSense · 晶圆缺陷检测与良率分析平台",
        page_icon="🔬",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-eyebrow">SEMICONDUCTOR YIELD ANALYTICS · WM-811K</div>
            <h1 class="hero-title">WaferSense 晶圆图缺陷检测与良率分析平台</h1>
            <p class="hero-sub">交互式 Plotly 晶圆检测 · 径向缺陷密度曲线 · 批次良率模拟与模型对比</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("正在初始化检测模型..."):
        model = load_model()

    t1, t2, t3, t4 = st.tabs(
        ["🔬 单片检测与诊断", "🏭 产线批量模拟", "📚 缺陷图谱速查", "📈 模型评估与对比"]
    )
    with t1:
        tab_single_detection(model)
    with t2:
        tab_batch_simulation(model)
    with t3:
        tab_defect_gallery()
    with t4:
        tab_model_comparison()


if __name__ == "__main__":
    main()
