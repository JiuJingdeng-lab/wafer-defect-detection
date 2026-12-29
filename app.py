"""Interactive Streamlit demo for Wafer Map Defect Detection."""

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
)
from src.data_utils import generate_single_wafer
from src.features import extract_wafer_features

MODEL_PATH = DATA_PROCESSED_DIR / "lgbm_baseline.joblib"
METRICS_PATH = PROJECT_ROOT / "docs" / "baseline_metrics.json"
CM_PATH = PROJECT_ROOT / "docs" / "confusion_matrix_baseline.png"

# Color scheme: 0=empty (dark gray), 1=pass (teal), 2=fail (coral red)
WAFER_CMAP = ListedColormap(["#e5e7eb", "#10b981", "#ef4444"])


@st.cache_resource
def load_model():
    """Load the trained LightGBM baseline model, or train one if absent."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    from lightgbm import LGBMClassifier
    from src.config import RANDOM_SEED
    from src.data_utils import generate_synthetic_dataset
    from src.features import extract_feature_matrix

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


def render_wafer(wafer: np.ndarray, title: str):
    """Render a 2D wafer map using matplotlib."""
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.imshow(wafer, cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="晶圆图缺陷检测系统", page_icon="🔬", layout="wide")
    st.title("🔬 晶圆图缺陷检测与分析系统")
    st.caption("基于 WM-811K 缺陷编码规范 | 特征工程 + LightGBM 基线演示")

    with st.spinner("正在加载模型..."):
        model = load_model()

    st.sidebar.header("参数设置")
    selected_class = st.sidebar.selectbox(
        "选择要生成的模拟晶圆缺陷类型",
        options=CLASS_NAMES,
        index=3,  # Edge-Ring
    )
    map_size = st.sidebar.slider("晶圆图分辨率", min_value=24, max_value=48, value=DEFAULT_MAP_SIZE, step=4)
    if st.sidebar.button("重新生成晶圆图", type="primary"):
        st.session_state["seed"] = int(np.random.randint(0, 100000))

    seed = st.session_state.get("seed", 42)
    rng = np.random.default_rng(seed)
    wafer = generate_single_wafer(selected_class, size=map_size, rng=rng)

    # Run prediction
    feat = extract_wafer_features(wafer).reshape(1, -1)
    probs = model.predict_proba(feat)[0]
    pred_id = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_id]
    confidence = float(probs[pred_id])

    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("晶圆图（Wafer Map）")
        fig = render_wafer(wafer, f"真实标签: {selected_class}")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("颜色说明：灰色 = 空白区域，绿色 = 合格 Die，红色 = 缺陷 Die")

    with col2:
        st.subheader("AI 识别结果与工艺诊断")
        m1, m2 = st.columns(2)
        m1.metric("预测缺陷类型", pred_label)
        m2.metric("预测置信度", f"{confidence * 100:.2f}%")

        if pred_label == selected_class:
            st.success("识别正确！预测结果与真实标签一致。")
        else:
            st.warning(f"识别有偏差：真实标签为 `{selected_class}`，模型预测为 `{pred_label}`。")

        st.info(f"**常见半导体工艺原因提示：**\n\n{DEFECT_CAUSES[pred_label]}")

        prob_df = pd.DataFrame(
            {"缺陷类型": CLASS_NAMES, "预测概率": probs}
        ).sort_values("预测概率", ascending=False)
        st.bar_chart(prob_df.set_index("缺陷类型"))

    st.divider()
    st.subheader("模型评估概览")
    ev1, ev2 = st.columns([1, 1.2])
    with ev1:
        if METRICS_PATH.exists():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            st.json(metrics)
    with ev2:
        if CM_PATH.exists():
            st.image(str(CM_PATH), caption="LightGBM Baseline 混淆矩阵", use_container_width=True)


if __name__ == "__main__":
    main()
