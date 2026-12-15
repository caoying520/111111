
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.patches import Rectangle
from matplotlib.colorbar import ColorbarBase

# ==================================================
# 1. 参数配置
# ==================================================

EXCEL_PATH = r"D:\溶解度测试\ATA KRD 溶解度模型评估汇总_6个模型综合打分(1).xlsx"
SHEET_NAME = "1200条序列预测"

PROT_COL = "FGNNSol可溶性打分"
SCORE_COL_CANDIDATES = ["5ml Score2", "5ml Score"]

MERGE_10_TO_9 = True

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
    raise KeyError("没有找到5ml Score列")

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

df_plot = df.dropna(subset=["区间"]).copy()

# ==================================================
# 5. 统计原始Score联合分布
# ==================================================

score_order = sorted(df_plot[SCORE_COL].unique())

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

# Score > 3 的数量
high_count = (
    df_plot[df_plot[SCORE_COL] > 3]
    .groupby("区间", observed=False)
    .size()
    .reindex(BIN_LABELS, fill_value=0)
)

# Score < 3 的数量
low_count = (
    df_plot[df_plot[SCORE_COL] < 3]
    .groupby("区间", observed=False)
    .size()
    .reindex(BIN_LABELS, fill_value=0)
)

# 计算占比
high_percent = (
    high_count / row_total.replace(0, np.nan) * 100
)

low_percent = (
    low_count / row_total.replace(0, np.nan) * 100
)

# ==================================================
# 7. 所有数据倒序：高分在上，低分在下
# ==================================================

heatmap_data = heatmap_data.iloc[::-1]

row_total = row_total.iloc[::-1]
high_percent = high_percent.iloc[::-1]
low_percent = low_percent.iloc[::-1]

# 转为数组
score_array = heatmap_data.values.astype(float)

total_array = row_total.values.astype(float)
high_array = high_percent.values.astype(float)
low_array = low_percent.values.astype(float)

# 合并成一个完整矩阵
all_data = np.column_stack([
    score_array,
    total_array,
    high_array,
    low_array
])

# 横坐标名称
x_labels = (
    [str(x) for x in score_order]
    + ["总数量", "Score > 3", "Score < 3"]
)

n_rows, n_cols = all_data.shape
n_score = len(score_order)

# ==================================================
# 8. 创建统一热图
# ==================================================

fig, ax = plt.subplots(figsize=FIGSIZE)

# 不同区域使用不同颜色映射
score_cmap = plt.get_cmap("YlOrRd")
total_cmap = plt.get_cmap("Blues")
high_cmap = plt.get_cmap("Greens")
low_cmap = plt.get_cmap("Purples")

# 各区域独立归一化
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

        # 原始Score区域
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

        # Score > 3
        elif j == n_score + 1:

            color = high_cmap(
                percent_norm(value)
            ) if np.isfinite(value) else "white"

            text_value = (
                f"{value:.1f}%"
                if np.isfinite(value) else "—"
            )

        # Score < 3
        else:

            color = low_cmap(
                percent_norm(value)
            ) if np.isfinite(value) else "white"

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

       # 添加数字：统一转换为RGBA，避免字符串颜色报错
        rgba = mcolors.to_rgba(color)

        brightness = (
            0.299 * rgba[0]
            + 0.587 * rgba[1]
            + 0.114 * rgba[2]
        )

        text_color = "black" if brightness > 0.6 else "white"

        ax.text(
            j + 0.5,
            i + 0.5,
            text_value,
            ha="center",
            va="center",
            fontsize=10,
            color=text_color
        )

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
# 10. 添加原始热图对角虚线
# ==================================================

ax.plot(
    [0, n_score],
    [n_rows, 0],
    color="black",
    linestyle="--",
    linewidth=2,
    alpha=0.85,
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
    fontsize=14,
    fontweight="bold"
)

ax.tick_params(
    axis="both",
    length=0,
    pad=7
)

# ==================================================
# 12. 分隔原始Score和新增三列
# ==================================================

ax.axvline(
    n_score,
    color="black",
    linewidth=2
)

# ==================================================
# 13. 标题
# ==================================================

ax.set_title(
    "5ml Score 与 FGNNSol可溶性打分联合分布",
    fontsize=17,
    fontweight="bold",
    pad=20
)

# ==================================================
# 14. 保存
# ==================================================
# ==================================================
# 添加原始Score热图的小型色阶条
# ==================================================
# ==================================================
# 左侧添加小型样本数量色阶条
# ==================================================

sm = cm.ScalarMappable(
    norm=score_norm,
    cmap=score_cmap
)
sm.set_array([])

# 手动设置色阶条位置：[左, 下, 宽, 高]
cax = fig.add_axes([
    0.035,  # 左侧位置
    0.30,   # 垂直位置
    0.012,  # 宽度
    0.40    # 高度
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

cbar.set_label(
    "原始Score格子样本数",
    fontsize=9
)

cbar.ax.tick_params(
    labelsize=8,
    length=2
)
plt.tight_layout(rect=[0.07, 0, 1, 1])

plt.savefig(
    "FGNNSol_5ml_Score_综合热图.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

print("热图绘制完成！")
print("原始有效数据量：", len(df_plot))
print("参与热图的Score类别：", score_order)
