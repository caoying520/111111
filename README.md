
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ==================================================
# 1. 参数配置
# ==================================================

EXCEL_PATH = r"D:\Users\62951\Desktop\ATA KRD 溶解度模型评估汇总_6个模型综合打分.xlsx"
SHEET_NAME = "1200条序列预测"

PROT_COL = "ProtSATT溶解度值"

# 优先使用这个列名，如果不存在则尝试备用列名
SCORE_COL_CANDIDATES = ["5ml Score2", "5ml Score"]

# 是否将 Score 中的 10 合并到 9
MERGE_10_TO_9 = True

# ProtSATT 分成10档
BINS = [0, 0.1, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.9, 1.0]

# 图像设置
FIGSIZE = (11, 7)
ANNOT_SIZE = 12
X_LABEL_SIZE = 13
Y_LABEL_SIZE = 12


# ==================================================
# 2. 中文显示
# ==================================================

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ==================================================
# 3. 读取 Excel
# ==================================================

df = pd.read_excel(
    EXCEL_PATH,
    sheet_name=SHEET_NAME
)

# 清理列名中的前后空格
df.columns = df.columns.astype(str).str.strip()

print("Excel 实际列名：")
for col in df.columns:
    print(repr(col))

# 自动确定 Score 列
SCORE_COL = None

for col in SCORE_COL_CANDIDATES:
    if col in df.columns:
        SCORE_COL = col
        break

if SCORE_COL is None:
    raise KeyError(
        f"没有找到 Score 列！\n"
        f"尝试过的列名：{SCORE_COL_CANDIDATES}\n"
        f"Excel 实际列名：{df.columns.tolist()}"
    )

if PROT_COL not in df.columns:
    raise KeyError(
        f"没有找到 {PROT_COL}，"
        f"当前列名：{df.columns.tolist()}"
    )

print(f"\n使用的纵坐标数据列：{PROT_COL}")
print(f"使用的横坐标数据列：{SCORE_COL}")


# ==================================================
# 4. 数据清洗
# ==================================================

df[PROT_COL] = pd.to_numeric(
    df[PROT_COL], errors="coerce"
)

df[SCORE_COL] = pd.to_numeric(
    df[SCORE_COL], errors="coerce"
)

# 删除两列中存在缺失值的行
df = df.dropna(
    subset=[PROT_COL, SCORE_COL]
).copy()

# 如果需要，将 Score 的 10 合并到 9
if MERGE_10_TO_9:
    df.loc[df[SCORE_COL] == 10, SCORE_COL] = 9

print("\n数据统计：")
print(f"有效样本数量：{len(df)}")
print(f"ProtSATT 最小值：{df[PROT_COL].min()}")
print(f"ProtSATT 最大值：{df[PROT_COL].max()}")
print(f"Score 类别：{sorted(df[SCORE_COL].unique())}")


# ==================================================
# 5. ProtSATT 划分为10个区间
# ==================================================

df["ProtSATT区间"] = pd.cut(
    df[PROT_COL],
    bins=BINS,
    include_lowest=True,
    right=True,
    precision=1
)

# 检查是否存在超出区间的数据
outside_count = df["ProtSATT区间"].isna().sum()

if outside_count > 0:
    print(
        f"\n注意：有 {outside_count} 条数据不在 "
        f"0~1 范围内，未参与热图统计。"
    )

df_plot = df.dropna(
    subset=["ProtSATT区间"]
).copy()

# ==================================================
# 6. 统计联合分布
# ==================================================

heatmap_data = pd.crosstab(
    df_plot["ProtSATT区间"],
    df_plot[SCORE_COL],
    dropna=False
)

# 按 ProtSATT 区间从低到高排列
interval_order = pd.cut(
    [0.05, 0.15, 0.25, 0.35, 0.45,
     0.55, 0.65, 0.75, 0.85, 0.95],
    bins=BINS,
    include_lowest=True,
    right=True,
    precision=1
)

heatmap_data = heatmap_data.reindex(
    index=interval_order,
    fill_value=0
)

# 横坐标按数值从小到大排列
heatmap_data = heatmap_data.reindex(
    columns=sorted(heatmap_data.columns),
    fill_value=0
)

print("\n联合分布统计表：")
print(heatmap_data)

# 保存统计表
heatmap_data.to_excel(
    "ProtSATT与5ml_Score联合分布统计.xlsx"
)


# ==================================================
# 7. 绘制热图
# ==================================================

plt.figure(figsize=FIGSIZE)

ax = sns.heatmap(
    heatmap_data,
    annot=True,
    fmt="d",
    cmap="YlOrRd",
    linewidths=0.6,
    linecolor="white",
    annot_kws={
        "size": ANNOT_SIZE
    },
    cbar_kws={
        "label": "样本数量"
    }
)

ax.tick_params(
    axis="x",
    labelsize=X_LABEL_SIZE,
    rotation=0
)

ax.tick_params(
    axis="y",
    labelsize=Y_LABEL_SIZE,
    rotation=0
)

plt.xlabel(
    "5ml Score",
    fontsize=15,
    fontweight="bold"
)

plt.ylabel(
    "ProtSATT 溶解度值区间",
    fontsize=15,
    fontweight="bold"
)

plt.title(
    "5ml Score 与 ProtSATT 溶解度值联合分布",
    fontsize=17,
    fontweight="bold",
    pad=15
)

plt.tight_layout()

# 保存图片
plt.savefig(
    "ProtSATT_5ml_Score_联合分布热图.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()
