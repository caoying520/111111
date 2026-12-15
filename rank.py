
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.patches import Rectangle

# ==================================================
# 1. 参数配置
# ==================================================

EXCEL_PATH = r"D:\溶解度测试\ATA KRD 溶解度模型评估汇总_6个模型综合打分(1).xlsx"
SHEET_NAME = "1200条序列预测"

PROT_COL = "FGNNSol可溶性打分"
SCORE_COL_CANDIDATES = ["5ml Score2", "5ml Score"]

MERGE_10_TO_9 = True

# FGNNSol分数区间
BINS = np.arange(0, 1.01, 0.1)

BIN_LABELS = [
    "0–0.1",
    "0.1–0.2",
    "0.2–0.3",
    "0.3–0.4",
    "0.4–0.5",
    "0.5–0.6",
    "0.6–0.7",
    "0.7–0.8",
    "0.8–0.9",
    "0.9–1.0"
]

# 实验Score可溶分界
SCORE_THRESHOLD = 3

# FGNNSol预测分数分界
PROT_THRESHOLD = 0.5

FIGSIZE = (17, 9)

# ==================================================
# 2. 中文显示
# ==================================================

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ==================================================
# 3. 读取数据
# ==================================================

df = pd.read_excel(
    EXCEL_PATH,
    sheet_name=SHEET_NAME
)

df.columns = df.columns.astype(str).str.strip()

SCORE_COL = next(
    (c for c in SCORE_COL_CANDIDATES if c in df.columns),
    None
)

if SCORE_COL is None:
    raise KeyError(
        f"没有找到5ml Score列，当前列名：{df.columns.tolist()}"
    )

if PROT_COL not in df.columns:
    raise KeyError(f"没有找到{PROT_COL}")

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

# ==================================================
# 4. 划分10个区间
# ==================================================

df["区间"] = pd.cut(
    df[PROT_COL],
    bins=BINS,
    labels=BIN_LABELS,
    include_lowest=True,
    right=True
)

df_plot = df.dropna(
    subset=["区间"]
).copy()

# ==================================================
# 5. 统计原始Score联合分布
# ==================================================

score_order = sorted(
    df_plot[SCORE_COL].unique()
)

heatmap_data = pd.crosstab(
    df_plot["区间"],
    df_plot[SCORE_COL]
)

heatmap_data = heatmap_data.reindex(
    index=BIN_LABELS,
    columns=score_order,
    fill_value=0
)

# ==================================================
# 6. 统计新增三列
# ==================================================

# 每个区间总数量
row_total = heatmap_data.sum(axis=1)

# 实验可溶：Score >= 3
high_count = (
    df_plot[df_plot[SCORE_COL] >= SCORE_THRESHOLD]
    .groupby("区间", observed=False)
    .size()
    .reindex(BIN_LABELS, fill_value=0)
)

# 实验不可溶：Score < 3
low_count = (
    df_plot[df_plot[SCORE_COL] < SCORE_THRESHOLD]
    .groupby("区间", observed=False)
    .size()
    .reindex(BIN_LABELS, fill_value=0)
)

# 计算百分比
high_percent = (
    high_count / row_total.replace(0, np.nan) * 100
)

low_percent = (
    low_count / row_total.replace(0, np.nan) * 100
)

# ==================================================
# 7. 数据倒序：高分在上，低分在下
# ==================================================

heatmap_data = heatmap_data.iloc[::-1]

row_total = row_total.iloc[::-1]
high_percent = high_percent.iloc[::-1]
low_percent = low_percent.iloc[::-1]

score_array = heatmap_data.values.astype(float)

total_array = row_total.values.astype(float)
high_array = high_percent.values.astype(float)
low_array = low_percent.values.astype(float)

# 合并为完整矩阵
all_data = np.column_stack([
    score_array,
    total_array,
    high_array,
    low_array
])

x_labels = (
    [str(x) for x in score_order]
    + ["总数量", "可溶占比", "不可溶占比"]
)

n_rows, n_cols = all_data.shape
n_score = len(score_order)

# ==================================================
# 8. 创建统一热图
# ==================================================

fig, ax = plt.subplots(figsize=FIGSIZE)

# 四种独立颜色
score_cmap = plt.get_cmap("YlOrRd")
total_cmap = plt.get_cmap("Blues")
high_cmap = plt.get_cmap("Greens")
low_cmap = plt.get_cmap("Purples")

# 原始Score样本数量归一化
score_norm = mcolors.Normalize(
    vmin=0,
    vmax=max(1, score_array.max())
)

total_norm = mcolors.Normalize(
    vmin=0,
    vmax=max(1, total_array.max())
)

percent_norm = mcolors.Normalize(
    vmin=0,
    vmax=100
)

# ==================================================
# 9. 逐个方格绘制
# ==================================================

for i in range(n_rows):

    for j in range(n_cols):

        value = all_data[i, j]

        # 原始Score分布
        if j < n_score:

            color = score_cmap(
                score_norm(value)
            )

            text_value = f"{int(value)}"

        # 总数量
        elif j == n_score:

            color = total_cmap(
                total_norm(value)
            )

            text_value = f"{int(value)}"

        # 可溶占比
        elif j == n_score + 1:

            color = (
                high_cmap(percent_norm(value))
                if np.isfinite(value) else "white"
            )

            text_value = (
                f"{value:.1f}%"
                if np.isfinite(value) else "—"
            )

        # 不可溶占比
        else:

            color = (
                low_cmap(percent_norm(value))
                if np.isfinite(value) else "white"
            )

            text_value = (
                f"{value:.1f}%"
                if np.isfinite(value) else "—"
            )

        # 绘制方格
        rect = Rectangle(
            (j, i),
            1,
            1,
            facecolor=color,
            edgecolor="white",
            linewidth=0.8
        )

        ax.add_patch(rect)

        # 自动判断字体颜色
        rgba = mcolors.to_rgba(color)

        brightness = (
            0.299 * rgba[0]
            + 0.587 * rgba[1]
            + 0.114 * rgba[2]
        )

        text_color = (
            "black" if brightness > 0.6 else "white"
        )

        # 每个方格只绘制一次数字
        ax.text(
            j + 0.5,
            i + 0.5,
            text_value,
            ha="center",
            va="center",
            fontsize=10,
            color=text_color
        )

# ==================================================
# 10. 四象限参考线
# ==================================================

# 纵向分界：
# Score < 3 在左侧
# Score >= 3 在右侧

x_boundary = sum(
    score < SCORE_THRESHOLD
    for score in score_order
)

# 横向分界：
# FGNNSol >= 0.5 在上方
# FGNNSol < 0.5 在下方

y_boundary = len(BIN_LABELS) - int(
    PROT_THRESHOLD * 10
)

# 竖直虚线
ax.axvline(
    x=x_boundary,
    color="black",
    linestyle="--",
    linewidth=2,
    alpha=0.9,
    zorder=10
)

# 水平虚线
ax.axhline(
    y=y_boundary,
    color="black",
    linestyle="--",
    linewidth=2,
    alpha=0.9,
    zorder=10
)

# ==================================================
# 11. 坐标轴设置
# ==================================================

ax.set_xlim(0, n_cols)
ax.set_ylim(n_rows, 0)

ax.set_xticks(
    np.arange(n_cols) + 0.5
)

ax.set_xticklabels(
    x_labels,
    fontsize=10,
    rotation=0
)

ax.set_yticks(
    np.arange(n_rows) + 0.5
)

ax.set_yticklabels(
    BIN_LABELS[::-1],
    fontsize=11,
    rotation=0
)

ax.set_xlabel(
    "5ml Score 及统计指标",
    fontsize=14,
    fontweight="bold"
)

ax.set_ylabel(
    "FGNNSol可溶性打分区间",
    fontsize=13,
    fontweight="bold"
)

ax.tick_params(
    axis="both",
    length=0,
    pad=7
)

# 分隔原始Score和新增统计列
ax.axvline(
    n_score,
    color="black",
    linewidth=2
)

# ==================================================
# 12. 标题
# ==================================================

ax.set_title(
    "5ml Score 与 FGNNSol可溶性打分联合分布",
    fontsize=17,
    fontweight="bold",
    pad=20
)

# ==================================================
# 13. 调整布局
# ==================================================

fig.subplots_adjust(
    left=0.15,
    right=0.98,
    bottom=0.12,
    top=0.90
)

# ==================================================
# 14. 左侧添加原始Score小型色阶条
# ==================================================

sm = cm.ScalarMappable(
    norm=score_norm,
    cmap=score_cmap
)

sm.set_array([])

# 左侧独立色阶条
cax = fig.add_axes([
    0.035,
    0.32,
    0.012,
    0.36
])

cbar = fig.colorbar(
    sm,
    cax=cax,
    orientation="vertical"
)

cbar.set_label(
    "样本数量",
    fontsize=9,
    labelpad=5
)

cbar.ax.tick_params(
    labelsize=8,
    length=2
)

# ==================================================
# 15. 保存图片
# ==================================================

plt.savefig(
    "FGNNSol_5ml_Score_四象限综合热图.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

# ==================================================
# 16. 输出统计信息
# ==================================================

print("\n========== 热图统计信息 ==========")

print("原始有效数据量：", len(df_plot))

print("Score类别：", score_order)

print("\n各区间总数量：")
print(row_total.iloc[::-1])

print("\n各区间实验可溶占比（Score >= 3）：")
print(high_percent.iloc[::-1].round(2))

print("\n各区间实验不可溶占比（Score < 3）：")
print(low_percent.iloc[::-1].round(2))

print("\n热图绘制完成！")
