# 晶圆图缺陷检测与分析系统 (Wafer Map Defect Detection)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://wafer-defect-detection-6zcgcucrim8ek5tuosfweb.streamlit.app/)
**在线演示地址**：https://wafer-defect-detection-6zcgcucrim8ek5tuosfweb.streamlit.app/

面向半导体制造良率分析（Yield Management）的晶圆图（Wafer Map）缺陷自动分类与工艺诊断工具。

## 项目背景

在芯片制造中，每片晶圆（Wafer）经过封装前测试后会生成一张 2D **晶圆图**（`0`=空白区域，`1`=合格 Die，`2`=缺陷 Die）。不同的缺陷分布形状往往对应特定的工艺异常（如刻蚀不均、光刻偏移、机械划伤等）。

本项目基于开源 **WM-811K** 数据集（9 类标签，类别极度不平衡），完成从数据探索、基线模型与深度学习对比、到交互式 Web 演示的完整工程流程。

## 类别说明

| 标签 | 名称 | 常见工艺原因 |
| :--- | :--- | :--- |
| 0 | `Center` | 中心区域旋涂/温度/曝光不均匀 |
| 1 | `Donut` | 等离子体刻蚀或 CMP 抛光径向不均 |
| 2 | `Edge-Loc` | 晶圆边缘局部污染或夹持应力 |
| 3 | `Edge-Ring` | 边缘刻蚀速率偏差或边缘去除工艺异常 |
| 4 | `Loc` | 局部颗粒污染或掩膜缺陷 |
| 5 | `Random` | 随机颗粒污染或环境洁净度波动 |
| 6 | `Scratch` | 机械手搬运/CMP 划伤 |
| 7 | `Near-full` | 整片严重工艺失控或测试探针异常 |
| 8 | `none` | 正常晶圆（无明显聚集性缺陷） |

## 目录结构

```text
wafer-defect-detection/
├── data/
│   ├── raw/          # 原始数据（如 WM-811K LSWMD.pkl，已被 .gitignore 忽略）
│   └── processed/    # 预处理后的数据
├── src/
│   ├── __init__.py
│   ├── config.py         # 全局配置：标签映射、工艺原因、路径、随机种子
│   ├── data_utils.py     # 模拟晶圆图生成 & 统一数据加载接口
│   ├── features.py       # 晶圆图几何与径向/扇区密度特征提取
│   ├── train_baseline.py # LightGBM 基线训练、评估与混淆矩阵可视化
│   └── train_cnn.py      # PyTorch WaferCNN 训练与评估（支持加权损失处理不平衡）
├── docs/
│   ├── baseline_metrics.json
│   └── confusion_matrix_baseline.png
├── app.py                # Streamlit 交互式演示网页
├── requirements.txt
└── README.md
```

## 快速开始

```bash
pip install -r requirements.txt

# Phase 1 自检：生成模拟晶圆图数据并统计各类别分布
python -m src.data_utils

# Phase 2a 基线训练与评估：LightGBM + 混淆矩阵
python -m src.train_baseline

# Phase 2b 深度学习训练与评估：PyTorch WaferCNN（可选 --use-class-weights 处理不平衡）
python -m src.train_cnn --epochs 15 --use-class-weights

# Phase 3 启动交互式演示网页
streamlit run app.py
```

## 实验结果（模拟数据 32×32）

| 模型 | 特征数 | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: |
| LightGBM Baseline | 27 | **0.9901** | **0.9901** |

![LightGBM Baseline Confusion Matrix](docs/confusion_matrix_baseline.png)

## 开发路线

- [x] **Phase 1**：项目骨架、配置模块、9 类模拟晶圆图生成器与数据加载接口
- [x] **Phase 2a**：几何/密度特征工程 + LightGBM 基线 + 混淆矩阵与 Macro-F1 评估
- [x] **Phase 2b**：PyTorch `WaferCNN` 训练脚本（支持类别加权损失与混淆矩阵输出）
- [x] **Phase 3**：Streamlit 交互式演示网页（晶圆图抽样、置信度展示、工艺原因提示、云端自动训练兜底）
- [ ] **Phase 4**：接入真实 WM-811K 数据集，补充实验图表与结果总结
