"""Interactive Streamlit dashboard for Wafer Map Defect Detection & Yield Analysis."""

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

# Color scheme: 0=empty (light gray), 1=pass (green), 2=fail (red)
WAFER_CMAP = ListedColormap(["#e5e7eb", "#10b981", "#ef4444"])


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
    """Render a 2D wafer map using ASCII titles to avoid matplotlib CJK glyph warnings."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(wafer, cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_title(title, fontsize=10.5, pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    return fig


def load_uploaded_wafer(uploaded_file) -> np.ndarray | None:
    """Parse an uploaded .npy or .csv wafer map into a 2D uint8 array."""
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
    st.subheader("单片晶圆缺陷检测与可解释分析")
    left_ctrl, right_ctrl = st.columns([1.2, 1])

    with left_ctrl:
        source_mode = st.radio(
            "输入来源",
            options=["模拟生成", "上传自定义文件 (.npy / .csv)"],
            horizontal=True,
        )

    wafer: np.ndarray | None = None
    true_label: str | None = None

    if source_mode == "模拟生成":
        c1, c2, c3 = st.columns([1.2, 1, 0.8])
        with c1:
            selected_class = st.selectbox(
                "选择缺陷类型", options=CLASS_NAMES, index=3  # Edge-Ring
            )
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
            "上传 2D 晶圆矩阵文件（数值编码：0=空白, 1=合格, 2=缺陷）",
            type=["npy", "csv"],
        )
        if uploaded is not None:
            wafer = load_uploaded_wafer(uploaded)
            if wafer is None:
                st.error("文件格式不符合要求，请确保是 2D 数值矩阵。")
                return

    if wafer is None:
        st.info("请先上传一个 `.npy` 或 `.csv` 晶圆图文件。")
        return

    feat = extract_wafer_features(wafer)
    probs = model.predict_proba(feat.reshape(1, -1))[0]
    pred_id = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_id]
    confidence = float(probs[pred_id])

    col_img, col_res = st.columns([1, 1.35])
    with col_img:
        plot_title = f"True: {true_label}" if true_label else "Uploaded Wafer Map"
        fig = render_wafer(wafer, plot_title, figsize=(4.2, 4.2))
        st.pyplot(fig)
        plt.close(fig)
        st.caption("图例：灰色 = 空白区域，绿色 = 合格 Die，红色 = 缺陷 Die")

    with col_res:
        m1, m2, m3 = st.columns(3)
        m1.metric("预测缺陷类型", pred_label)
        m2.metric("预测置信度", f"{confidence * 100:.2f}%")
        m3.metric("全局缺陷率", f"{feat[0] * 100:.2f}%")

        if true_label is not None:
            if pred_label == true_label:
                st.success(f"识别正确：预测结果与真实标签 `{true_label}` 一致。")
            else:
                st.warning(f"识别偏差：真实标签 `{true_label}`，模型预测 `{pred_label}`。")

        st.info(f"**半导体工艺原因提示：**\n\n{DEFECT_CAUSES[pred_label]}")

        # Explainable feature cards
        st.markdown("##### 关键几何特征（模型判别依据）")
        f1, f2, f3 = st.columns(3)
        f1.metric("中心 - 边缘密度差", f"{feat[6]:+.3f}")
        f2.metric("扇区密度标准差", f"{feat[16]:.3f}")
        f3.metric("长短轴伸长比", f"{feat[23]:.2f}")

        prob_df = pd.DataFrame(
            {"Defect Type": CLASS_NAMES, "Probability": probs}
        ).sort_values("Probability", ascending=False)
        st.bar_chart(prob_df.set_index("Defect Type"))


def tab_batch_simulation(model) -> None:
    st.subheader("产线批量晶圆检测模拟")
    st.caption("模拟芯片产线一批晶圆（含正常与异常片），自动统计整体良率与缺陷分布。")

    c1, c2, c3 = st.columns([1.2, 1.2, 0.8])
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
    X_feat = extract_feature_matrix(X_batch)
    preds = [CLASS_NAMES[int(i)] for i in model.predict(X_feat)]
    correct = sum(p == t for p, t in zip(preds, true_labels))
    yield_rate = sum(p == "none" for p in preds) / batch_size

    k1, k2, k3 = st.columns(3)
    k1.metric("批次晶圆总数", f"{batch_size} 片")
    k2.metric("预测良率 (Yield)", f"{yield_rate * 100:.1f}%")
    k3.metric("批量识别准确率", f"{correct / batch_size * 100:.1f}%")

    dist_df = (
        pd.Series(preds, name="Count")
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
        .rename_axis("Defect Type")
        .to_frame()
    )
    st.bar_chart(dist_df)

    st.markdown("##### 前 12 片晶圆缩略图预览")
    cols = st.columns(4)
    for i in range(min(12, batch_size)):
        with cols[i % 4]:
            fig = render_wafer(
                wafers[i],
                f"#{i+1} P:{preds[i]}",
                figsize=(2.4, 2.4),
            )
            st.pyplot(fig)
            plt.close(fig)


def tab_defect_gallery() -> None:
    st.subheader("9 类标准晶圆缺陷图谱与工艺速查")
    rng = np.random.default_rng(7)
    cols = st.columns(3)
    for idx, name in enumerate(CLASS_NAMES):
        with cols[idx % 3]:
            wafer = generate_single_wafer(name, size=DEFAULT_MAP_SIZE, rng=rng)
            fig = render_wafer(wafer, f"[{idx}] {name}", figsize=(2.8, 2.8))
            st.pyplot(fig)
            plt.close(fig)
            st.caption(DEFECT_CAUSES[name])


def tab_model_comparison() -> None:
    st.subheader("模型评估指标与混淆矩阵对比")
    rows = []
    for path in (BASELINE_METRICS_PATH, CNN_METRICS_PATH):
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("暂无指标文件，请先运行 `python -m src.train_baseline` 或 `python -m src.train_cnn`。")

    c1, c2 = st.columns(2)
    with c1:
        if BASELINE_CM_PATH.exists():
            st.image(
                str(BASELINE_CM_PATH),
                caption="LightGBM Baseline 混淆矩阵",
                use_container_width=True,
            )
    with c2:
        if CNN_CM_PATH.exists():
            st.image(
                str(CNN_CM_PATH),
                caption="PyTorch WaferCNN 混淆矩阵",
                use_container_width=True,
            )
        else:
            st.info("运行 `python -m src.train_cnn --epochs 15 --use-class-weights` 后，这里会自动显示 CNN 混淆矩阵。")


def main() -> None:
    st.set_page_config(
        page_title="晶圆图缺陷检测与良率分析平台",
        page_icon="🔬",
        layout="wide",
    )
    st.title("🔬 晶圆图缺陷检测与良率分析平台")
    st.caption("WM-811K 缺陷编码规范 | LightGBM + PyTorch WaferCNN | 半导体良率分析演示")

    with st.spinner("正在加载模型..."):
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
