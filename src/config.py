"""Global configuration for wafer map defect detection."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RANDOM_SEED = 42
DEFAULT_MAP_SIZE = 32

# Pixel encoding consistent with WM-811K
PIXEL_EMPTY = 0
PIXEL_PASS = 1
PIXEL_FAIL = 2

CLASS_NAMES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Random",
    "Scratch",
    "Near-full",
    "none",
]

LABEL_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_LABEL = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Semiconductor process root-cause hints for UI display & reporting
DEFECT_CAUSES = {
    "Center": "中心区域缺陷聚集，常见原因：光刻胶旋涂不均、热板中心温度偏差或曝光焦距异常。",
    "Donut": "环状（甜甜圈）缺陷，常见原因：等离子体刻蚀径向不均或 CMP 抛光压力分布异常。",
    "Edge-Loc": "边缘局部缺陷，常见原因：晶圆边缘夹持应力、局部污染或边缘曝光遮挡。",
    "Edge-Ring": "边缘整圈缺陷，常见原因：边缘刻蚀速率偏差、EBR（去边胶）工艺异常或边缘气体流量不均。",
    "Loc": "局部块状缺陷，常见原因：光罩/掩膜局部缺陷、局部颗粒污染或微影失焦。",
    "Random": "随机散点缺陷，常见原因：洁净室颗粒污染、化学试剂杂质或材料本身微缺陷。",
    "Scratch": "线状划痕缺陷，常见原因：机械手搬运磕碰、CMP 磨料划伤或晶圆对准机构异常。",
    "Near-full": "整片大面积缺陷，常见原因：整批工艺失控（如薄膜沉积/刻蚀失败）或测试探针台接触异常。",
    "none": "正常晶圆，仅存在极少量随机坏点，无明显系统性工艺缺陷。",
}
