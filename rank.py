
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ==================================================
# 1. 参数配置
# ==================================================

EXCEL_PATH = r"D:\溶解度测试\ATA KRD 溶解度模型评估汇总_6个模型综合打分(1).xlsx"
SHEET_NAME = "1200条序列预测"

PROT_COL = "FGNNSol可溶性打分"
SCORE_COL_CANDIDATES = ["5ml Score2", "5ml Score"]

MERGE_10_TO_9 = True

# 10个区间
BINS = [
    0, 0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9, 1.0
]

FIGSIZE = (12, 8)
ANNOT_SIZE = 11
X_LABEL_SIZE = 13
Y_LABEL_SIZE = 12

# 准确率判断标准：Score > 3
ACCURACY_THRESHOLD = 3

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
        f"实际列名：{df.columns.tolist()}"
    )

if PROT_COL not in df.columns:
    raise KeyError(f"没有找到 {PROT_COL}")

print(f"\n纵坐标数据列：{PROT_COL}")
print(f"横坐标数据列：{SCORE_COL}")

# ==================================================
# 4. 数据清洗
# ==================================================

df[PROT_COL] = pd.to_numeric(
    df[PROT_COL], errors="coerce"
)

df[SCORE_COL] = pd.to_numeric(
    df[SCORE_COL], errors="coerce"
)

df = df.dropna(
    subset=[PROT_COL, SCORE_COL]
).copy()

if MERGE_10_TO_9:
    df.loc[df[SCORE_COL] == 10, SCORE_COL] = 9

print("\n数据统计：")
print("有效样本数量：", len(df))
print("FGNNSol最小值：", df[PROT_COL].min())
print("FGNNSol最大值：", df[PROT_COL].max())
print("Score类别：", sorted(df[SCORE_COL].unique()))

# ==================================================
# 5. ProtSATT 划分为10个区间
# ==================================================

df["FGNNSol可溶性打分区间"] = pd.cut(
    df[PROT_COL],
    bins=BINS,
    include_lowest=True,
    right=True,
    precision=1
)

outside_count = df["FGNNSol可溶性打分区间"].isna().sum()

if outside_count > 0:
    print(f"\n注意：有 {outside_count} 条数据不在0~1范围内")

df_plot = df.dropna(
    subset=["FGNNSol可溶性打分区间"]
).copy()

# ==================================================
# 6. 联合分布统计
# ==================================================

heatmap_data = pd.crosstab(
    df_plot["FGNNSol可溶性打分区间"],
    df_plot[SCORE_COL]
)

# 按照Score数值排列
score_order = sorted(df_plot[SCORE_COL].unique())

heatmap_data = heatmap_data.reindex(
    columns=score_order,
    fill_value=0
)

# 构建完整的10个区间
interval_order = pd.cut(
    [
        0.05, 0.15, 0.25, 0.35, 0.45,
        0.55, 0.65, 0.75, 0.85, 0.95
    ],
    bins=BINS,
    include_lowest=True,
    right=True,
    precision=1
)

# 纵坐标从低到高排列
# 热图默认第一行在最上方，因此后续绘图时使用 invert_yaxis
heatmap_data = heatmap_data.reindex(
    index=interval_order,
    fill_value=0
)

# ==================================================
# 7. 每行总数量和准确率
# ==================================================

# 每个区间的样本总数量
heatmap_data["总数量"] = heatmap_data.sum(axis=1)

# Score > 3 的样本数量
correct_count = df_plot[
    df_plot[SCORE_COL] > ACCURACY_THRESHOLD
].groupby(
    "FGNNSol可溶性打分区间",
    observed=False
).size()

correct_count = correct_count.reindex(
    heatmap_data.index,
    fill_value=0
)

# 每个区间的准确率
accuracy = (
    correct_count /
    heatmap_data["总数量"].replace(0, np.nan)
) * 100

heatmap_data["准确率(%)"] = accuracy.round(2)

# ==================================================
# 8. 输出统计表
# ==================================================

print("\n联合分布统计表：")
print(heatmap_data.to_string())

output_excel = "FGNNSol可溶性打分与5ml_Score联合分布统计.xlsx"

heatmap_data.to_excel(output_excel)

print(f"\n统计表已保存：{output_excel}")

# ==================================================
# 9. 绘制热图
# ==================================================

# 热图只显示Score分布，不把总数量和准确率作为热图颜色
plot_data = heatmap_data[score_order].copy()

plt.figure(figsize=FIGSIZE)

ax = sns.heatmap(
    plot_data,
    annot=True,
    fmt="d",
    cmap="YlOrRd",
    linewidths=0.6,
    linecolor="white",
    annot_kws={"size": ANNOT_SIZE},
    cbar_kws={"label": "样本数量"}
)

# 纵坐标倒序：
# (-0.1, 0.1] 放在最下面
ax.invert_yaxis()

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
    "FGNNSol可溶性打分区间",
    fontsize=15,
    fontweight="bold"
)

plt.title(
    "5ml Score 与 FGNNSol可溶性打分联合分布",
    fontsize=17,
    fontweight="bold",
    pad=15
)

plt.tight_layout()

output_png = "FGNNSol可溶性打分_5ml_Score_联合分布热图.png"

plt.savefig(
    output_png,
    dpi=600,
    bbox_inches="tight"
)

plt.show()

print(f"\n热图已保存：{output_png}")
