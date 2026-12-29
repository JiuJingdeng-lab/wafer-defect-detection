"""Interactive Streamlit dashboard for Wafer Map Defect Detection & Yield Analysis.

Styled with a dark industrial semiconductor inspection aesthetic.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap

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
# 0=empty (deep slate), 1=pass (emerald), 2=fail (coral red)
WAFER_CMAP = ListedColormap(["#1E293B", "#10B981", "#F43F5E"])

CUSTOM_CSS = """
<style>
/* Tighter, more balanced page container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

/* Header card */
.hero-header {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(15,23,42,0.95) 0%, rgba(17,24,39,0.95) 100%);
    border: 1px solid rgba(56,189,248,0.20);
    margin-bottom: 1.25rem;
}
.hero-eyebrow {
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #38BDF8;
    font-weight: 600;
    margin-bottom: 0.35rem;
}
.hero-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.25;
}
.hero-sub {
    font-size: 0.9rem;
    color: #94A3B8;
    margin-top: 0.35rem;
    margin-bottom: 0;
}

/* Polished KPI metric cards */
div[data-testid="stMetric"] {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
}
div[data-testid="stMetricLabel"] {
    font-size: 0.78rem;
    color: #94A3B8;
}
div[data-testid="stMetricValue"] {
    font-size: 1.35rem;
    font-weight: 700;
    color: #F8FAFC;
}

/* Refined tab bar */
button[data-baseweb="tab"] {
    font-size: 0.92rem;
    font-weight: 500;
    padding: 0.6rem 1rem;
}

/* Subtle info cards for gallery captions */
.cause-box {
    background: #111827;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 0.65rem 0.8rem;
    font-size: 0.8rem;
    color: #CBD5E1;
    line-height: 1.45;
    margin-top: 0.25rem;
    margin-bottom: 1rem;
    min-height: 68px;
}

/* Legend dots */
.legend-row {
    display: flex;
    gap: 1.1rem;
    font-size: 0.8rem;
    color: #94A3B8;
    margin-top: 0.4rem;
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


def render_wafer(wafer: np.ndarray, title: str, figsize: tuple[float, float] = (3.8, 3.8)):
    """Render a 2D wafer map seamlessly styled for the dark dashboard."""
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG_PLOT)
    ax.set_facecolor(BG_PLOT)
    ax.imshow(wafer, cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_title(title, fontsize=10, color=TEXT_MAIN, pad=8, fontweight="medium")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")
        spine.set_linewidth(1.0)
    plt.tight_layout(pad=0.6)
    return fig


def render_prob_chart(labels: list[str], probs: np.ndarray):
    """Render a sleek horizontal probability bar chart matching the dark palette."""
    order = np.argsort(probs)
    sorted_labels = [labels[i] for i in order]
    sorted_probs = probs[order] * 100.0
    colors = [ACCENT_CYAN if i == len(sorted_probs) - 1 else "#334155" for i in range(len(sorted_probs))]

    fig, ax = plt.subplots(figsize=(5.6, 2.9), facecolor=BG_CARD)
    ax.set_facecolor(BG_CARD)
    bars = ax.barh(sorted_labels, sorted_probs, color=colors, height=0.62, edgecolor="none")
    ax.set_xlim(0, max(108, float(sorted_probs.max()) * 1.15))
    ax.tick_params(axis="y", colors=TEXT_MAIN, labelsize=8.5)
    ax.tick_params(axis="x", colors=TEXT_MUTED, labelsize=8)
    ax.set_xlabel("Confidence (%)", color=TEXT_MUTED, fontsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#1E293B")
    ax.grid(axis="x", color="#1E293B", linestyle="--", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, sorted_probs):
        if val >= 0.5:
            ax.text(
                val + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%",
                va="center",
                color=TEXT_MAIN,
                fontsize=7.8,
            )
    plt.tight_layout(pad=0.6)
    return fig


def render_legend() -> None:
    st.markdown(
        """
        <div class="legend-row">
            <span><span class="legend-dot" style="background:#1E293B;border:1px solid #475569;"></span>空白区</span>
            <span><span class="legend-dot" style="background:#10B981;"></span>合格 Die</span>
            <span><span class="legend-dot" style="background:#F43F5E;"></span>缺陷 Die</span>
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

    st.write("")
    col_img, col_res = st.columns([1, 1.3], gap="large")

    # Compute die counts for left-column summary card
    total_empty = int((wafer == 0).sum())
    total_pass = int((wafer == 1).sum())
    total_fail = int((wafer == 2).sum())

    with col_img:
        with st.container(border=True):
            plot_title = f"Wafer Map  |  True: {true_label}" if true_label else "Uploaded Wafer Map"
            fig = render_wafer(wafer, plot_title, figsize=(3.9, 3.9))
            st.pyplot(fig)
            plt.close(fig)
            render_legend()

        # Die count & geometric feature card to balance the right column
        with st.container(border=True):
            st.markdown("##### 晶圆统计与几何特征")
            d1, d2, d3 = st.columns(3)
            d1.metric("合格 Die", f"{total_pass}")
            d2.metric("缺陷 Die", f"{total_fail}")
            d3.metric("空白区", f"{total_empty}")

            f1, f2, f3 = st.columns(3)
            f1.metric("中心-边缘差", f"{feat[6]:+.3f}")
            f2.metric("扇区标准差", f"{feat[16]:.3f}")
            f3.metric("长短轴比", f"{feat[23]:.2f}")

    with col_res:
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

        with st.container(border=True):
            st.markdown("##### 9 类缺陷预测置信度分布")
            fig_prob = render_prob_chart(CLASS_NAMES, probs)
            st.pyplot(fig_prob)
            plt.close(fig_prob)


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
        fig, ax = plt.subplots(figsize=(8.8, 2.8), facecolor=BG_CARD)
        ax.set_facecolor(BG_CARD)
        ax.bar(CLASS_NAMES, counts.values, color=ACCENT_CYAN, width=0.58)
        ax.set_ylabel("Count", color=TEXT_MUTED, fontsize=8.5)
        ax.set_title("Batch Defect Distribution", color=TEXT_MAIN, fontsize=10, pad=8)
        ax.tick_params(axis="x", colors=TEXT_MAIN, labelsize=8.5, rotation=18)
        ax.tick_params(axis="y", colors=TEXT_MUTED, labelsize=8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#1E293B")
        ax.grid(axis="y", color="#1E293B", linestyle="--", linewidth=0.6)
        ax.set_axisbelow(True)
        plt.tight_layout(pad=0.6)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("##### 批次晶圆抽样预览（前 12 片）")
    cols = st.columns(4)
    for i in range(min(12, batch_size)):
        with cols[i % 4]:
            fig = render_wafer(wafers[i], f"#{i+1}  {preds[i]}", figsize=(2.4, 2.4))
            st.pyplot(fig)
            plt.close(fig)


def tab_defect_gallery() -> None:
    st.markdown("##### 9 类标准晶圆缺陷图谱与半导体工艺根因速查")
    rng = np.random.default_rng(7)
    cols = st.columns(3, gap="medium")
    for idx, name in enumerate(CLASS_NAMES):
        with cols[idx % 3]:
            wafer = generate_single_wafer(name, size=DEFAULT_MAP_SIZE, rng=rng)
            fig = render_wafer(wafer, f"[{idx}] {name}", figsize=(2.9, 2.9))
            st.pyplot(fig)
            plt.close(fig)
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
            <p class="hero-sub">面向芯片制造良率管理的自动化缺陷分类、可解释几何特征诊断与批次统计演示</p>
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
