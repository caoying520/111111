
# ==================================================
# 9. 绘制综合热图：原始分布 + 3个统计矩阵
# ==================================================

# 原始Score分布
plot_data = heatmap_data[score_order].copy()

# 每行总数量
row_total = plot_data.sum(axis=1)

# Score > 3 的数量
count_high = df_plot[
    df_plot[SCORE_COL] > 3
].groupby(
    "FGNNSol可溶性打分区间",
    observed=False
).size().reindex(
    plot_data.index,
    fill_value=0
)

# Score < 3 的数量
count_low = df_plot[
    df_plot[SCORE_COL] < 3
].groupby(
    "FGNNSol可溶性打分区间",
    observed=False
).size().reindex(
    plot_data.index,
    fill_value=0
)

# 计算两类占比
accuracy_high = (
    count_high / row_total.replace(0, np.nan) * 100
)

accuracy_low = (
    count_low / row_total.replace(0, np.nan) * 100
)

# ==================================================
# 纵坐标倒序：高分在上，低分在下
# ==================================================

plot_data = plot_data.iloc[::-1]
row_total = row_total.iloc[::-1]
accuracy_high = accuracy_high.iloc[::-1]
accuracy_low = accuracy_low.iloc[::-1]

# 构建右侧三个统计矩阵
total_data = row_total.to_frame("N")

high_data = accuracy_high.to_frame("Score > 3")

low_data = accuracy_low.to_frame("Score < 3")

# 百分比标注
high_annot = high_data.applymap(
    lambda x: f"{x:.1f}%" if pd.notna(x) else "—"
)

low_annot = low_data.applymap(
    lambda x: f"{x:.1f}%" if pd.notna(x) else "—"
)

# ==================================================
# 创建四个并排区域
# ==================================================

fig, axes = plt.subplots(
    1, 4,
    figsize=(18, 8),
    gridspec_kw={
        "width_ratios": [10, 1.8, 2.5, 2.5],
        "wspace": 0.08
    }
)

ax1, ax2, ax3, ax4 = axes

# ==================================================
# 第一列：原始Score联合分布热图
# ==================================================

sns.heatmap(
    plot_data,
    ax=ax1,
    annot=True,
    fmt="d",
    cmap="YlOrRd",
    linewidths=0.6,
    linecolor="white",
    annot_kws={"size": 11},
    cbar_kws={"label": "样本数量"}
)

ax1.set_xlabel(
    "5ml Score",
    fontsize=13,
    fontweight="bold"
)

ax1.set_ylabel(
    "FGNNSol可溶性打分区间",
    fontsize=13,
    fontweight="bold"
)

ax1.tick_params(
    axis="x",
    labelsize=11,
    rotation=0
)

ax1.tick_params(
    axis="y",
    labelsize=11,
    rotation=0
)

# ==================================================
# 在原始热图上添加左下到右上的对角虚线
# ==================================================

n_rows, n_cols = plot_data.shape

ax1.plot(
    [0, n_cols],
    [n_rows, 0],
    color="black",
    linestyle="--",
    linewidth=2,
    alpha=0.85,
    zorder=10
)

# ==================================================
# 第二列：总数量
# ==================================================

sns.heatmap(
    total_data,
    ax=ax2,
    annot=True,
    fmt=".0f",
    cmap="Blues",
    cbar=False,
    linewidths=0.6,
    linecolor="white",
    annot_kws={"size": 11},
    vmin=0
)

ax2.set_title(
    "总数量",
    fontsize=13,
    fontweight="bold",
    pad=12
)

ax2.set_xlabel("")
ax2.set_ylabel("")
ax2.set_xticklabels(["N"], rotation=0, fontsize=11)
ax2.set_yticklabels([])

# ==================================================
# 第三列：Score > 3 占比
# ==================================================

sns.heatmap(
    high_data,
    ax=ax3,
    annot=high_annot,
    fmt="",
    cmap="Greens",
    vmin=0,
    vmax=100,
    cbar=False,
    linewidths=0.6,
    linecolor="white",
    annot_kws={"size": 11}
)

ax3.set_title(
    "Score > 3",
    fontsize=13,
    fontweight="bold",
    pad=12
)

ax3.set_xlabel("")
ax3.set_ylabel("")
ax3.set_xticklabels([">3 (%)"], rotation=0, fontsize=10)
ax3.set_yticklabels([])

# ==================================================
# 第四列：Score < 3 占比
# ==================================================

sns.heatmap(
    low_data,
    ax=ax4,
    annot=low_annot,
    fmt="",
    cmap="Purples",
    vmin=0,
    vmax=100,
    cbar=False,
    linewidths=0.6,
    linecolor="white",
    annot_kws={"size": 11}
)

ax4.set_title(
    "Score < 3",
    fontsize=13,
    fontweight="bold",
    pad=12
)

ax4.set_xlabel("")
ax4.set_ylabel("")
ax4.set_xticklabels(["<3 (%)"], rotation=0, fontsize=10)
ax4.set_yticklabels([])

# ==================================================
# 统一纵坐标范围
# ==================================================

for ax in axes:
    ax.set_ylim(n_rows, 0)

# ==================================================
# 总标题
# ==================================================

fig.suptitle(
    "5ml Score 与 FGNNSol可溶性打分联合分布",
    fontsize=17,
    fontweight="bold",
    y=0.98
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

# ==================================================
# 保存图片
# ==================================================

plt.savefig(
    "FGNNSol_5ml_Score_四列综合热图.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()
