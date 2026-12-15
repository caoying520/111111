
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

PROT_COL = "RP3Net可溶得分"
SCORE_COL_CANDIDATES = ["5ml Score2", "5ml Score"]

MERGE_10_TO_9 = True

BINS = np.arange(0, 1.01, 0.1)

BIN_LABELS = [
    "0–0.1", "0.1–0.2", "0.2–0.3",
    "0.3–0.4", "0.4–0.5", "0.5–0.6",
    "0.6–0.7", "0.7–0.8", "0.8–0.9",
    "0.9–1.0"
]

# 实验可溶分界：X > 2
SCORE_THRESHOLD = 2

# FGNNSol预测分界
PROT_THRESHOLD = 0.5

FIGSIZE = (18, 9)

# ==================================================
# 2. 中文显示
# ==================================================

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
# 全局字体
plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 17,
    "axes.labelsize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})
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
        f"没有找到5ml Score列：{df.columns.tolist()}"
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
# 4. FGNNSol分箱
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
# 5. 原始联合分布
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
# 6. 新增两列统计
# ==================================================

# 每个Y区间的总数量
row_total = heatmap_data.sum(axis=1)

# X > 2：实验可溶
soluble_count = (
    df_plot[df_plot[SCORE_COL] > SCORE_THRESHOLD]
    .groupby("区间", observed=False)
    .size()
    .reindex(BIN_LABELS, fill_value=0)
)

# 可溶占比
soluble_percent = (
    soluble_count /
    row_total.replace(0, np.nan) * 100
)

# ==================================================
# 7. 数据倒序：高Y分数在上，低Y分数在下
# ==================================================

heatmap_data = heatmap_data.iloc[::-1]
row_total = row_total.iloc[::-1]
soluble_percent = soluble_percent.iloc[::-1]

score_array = heatmap_data.values.astype(float)

total_array = row_total.values.astype(float)
soluble_array = soluble_percent.values.astype(float)

n_rows = len(BIN_LABELS)
n_score = len(score_order)
n_cols = n_score + 2

# ==================================================
# 8. 创建热图
# ==================================================

fig, ax = plt.subplots(figsize=FIGSIZE)

score_cmap = plt.get_cmap("YlOrRd")

score_norm = mcolors.Normalize(
    vmin=0,
    vmax=max(1, score_array.max())
)

# ==================================================
# 9. 绘制所有方格
# ==================================================

for i in range(n_rows):

    for j in range(n_cols):

        # 原始Score热图
        if j < n_score:

            value = score_array[i, j]

            color = score_cmap(
                score_norm(value)
            )

            text_value = str(int(value))

            rgba = mcolors.to_rgba(color)

            brightness = (
                0.299 * rgba[0]
                + 0.587 * rgba[1]
                + 0.114 * rgba[2]
            )

            text_color = (
                "black" if brightness > 0.6 else "white"
            )

            edge_color = "white"

            fontsize = 10

        # Y区间总数
        elif j == n_score:

            color = "white"

            text_value = str(int(total_array[i]))

            text_color = "black"

            edge_color = "#BDBDBD"

            fontsize = 10

        # X > 2可溶占比
        else:

            color = "white"

            text_value = (
                f"{soluble_array[i]:.1f}%"
                if np.isfinite(soluble_array[i])
                else "—"
            )

            text_color = "black"

            edge_color = "#BDBDBD"

            fontsize = 10

        rect = Rectangle(
            (j, i),
            1,
            1,
            facecolor=color,
            edgecolor=edge_color,
            linewidth=0.8
        )

        ax.add_patch(rect)

        ax.text(
            j + 0.5,
            i + 0.5,
            text_value,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=text_color
        )

# ==================================================
# 10. 参考虚线
# ==================================================

# X轴：X > 2为实验可溶
x_boundary = sum(
    score <= SCORE_THRESHOLD
    for score in score_order
)

# Y轴：FGNNSol = 0.5
# right=True时，0.5归入0.4–0.5区间
y_boundary = 5

# 竖直浅灰虚线
ax.axvline(
    x=x_boundary,
    color="#888888",
    linestyle="--",
    linewidth=1.0,
    alpha=0.65,
    zorder=8
)

# 水平浅灰虚线
ax.axhline(
    y=y_boundary,
    xmin=0,
    xmax=n_score / n_cols,
    color="#888888",
    linestyle="--",
    linewidth=1.0,
    alpha=0.65,
    zorder=8
)

# ==================================================
# 11. 左下到右上的斜虚线
# ==================================================

# 仅作为视觉趋势参考，不代表统计拟合线
ax.plot(
    [0, n_score],
    [n_rows, 0],
    color="#333333",
    linestyle="--",
    linewidth=1.8,
    alpha=0.85,
    zorder=9
)

# ==================================================
# 12. 分界线文字标注
# ==================================================

# X分界线标注
# ax.text(
#     x_boundary + 0.15,
#     -0.35,
#     "X = 2\n实验可溶分界",
#     ha="left",
#     va="bottom",
#     fontsize=11,
#     color="#666666",
#     bbox=dict(
#         facecolor="white",
#         edgecolor="none",
#         alpha=0.85,
#         pad=2
#     ),
#     clip_on=False
# )
ax.text(
    x_boundary + 0.12,
    0.25,
    "X = 2\n实验可溶分界",
    fontsize=9,
    color="#666666",
    ha="left",
    va="top",
    bbox=dict(
        facecolor="white",
        edgecolor="none",
        alpha=0.8
    )
)

# Y分界线标注
ax.text(
    0.15,
    y_boundary - 0.12,
    "Y = 0.5\n预测可溶分界",
    fontsize=9,
    color="#666666",
    ha="left",
    va="bottom",
    bbox=dict(
        facecolor="white",
        edgecolor="none",
        alpha=0.8
    )
)

# ==================================================
# 13. 坐标轴
# ==================================================

ax.set_xlim(0, n_cols)
ax.set_ylim(n_rows, 0)

ax.set_xticks(
    np.arange(n_cols) + 0.5
)

ax.set_xticklabels(
    [str(x) for x in score_order]
    + ["Y区间总数", "可溶占比\n(X>2)"],
    fontsize=15
)

ax.set_yticks(
    np.arange(n_rows) + 0.5
)

ax.set_yticklabels(
    BIN_LABELS[::-1],
    fontsize=11
)

# X轴标题
ax.set_xlabel(
    "X：5ml Score（实验溶解度评分）",
    fontsize=14,
    fontweight="bold",
    labelpad=15
)

# Y轴标题
ax.set_ylabel(
    "Y：RP3Net可溶性预测分数",
    fontsize=14,
    fontweight="bold",
    labelpad=12
)

ax.tick_params(
    axis="both",
    length=0,
    pad=7
)

# 原始热图与新增统计列分隔
ax.axvline(
    n_score,
    color="black",
    linewidth=1.5
)

# ==================================================
# 14. 标题
# ==================================================

ax.set_title(
    "RP3Net预测分数与5ml实验Score联合分布",
    fontsize=17,
    fontweight="bold",
    pad=20
)

# ==================================================
# 15. 布局
# ==================================================

fig.subplots_adjust(
    left=0.12,
    right=0.91,
    bottom=0.12,
    top=0.90
)

# ==================================================
# 16. 最右侧小型色阶条
# ==================================================

sm = cm.ScalarMappable(
    norm=score_norm,
    cmap=score_cmap
)

sm.set_array([])

cax = fig.add_axes([
    0.935,
    0.32,
    0.012,
    0.36
])

cbar = fig.colorbar(
    sm,
    cax=cax
)

cbar.set_label(
    "样本数量",
    fontsize=12
)

cbar.ax.tick_params(
    labelsize=8,
    length=2
)

# ==================================================
# 17. 保存
# ==================================================

plt.savefig(
    "RP3Net_5ml_Score_联合分布热图.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

# ==================================================
# 18. 输出统计信息
# ==================================================

print("\n========== 统计结果 ==========")

print("有效样本数：", len(df_plot))

print("\n各Y区间总数：")
print(row_total)

print("\n各Y区间可溶数量（X>2）：")
print(soluble_count.iloc[::-1])

print("\n各Y区间可溶占比（X>2）：")
print(soluble_percent.round(2))

print("\n热图绘制完成！")
