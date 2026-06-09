import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FormatStrFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# ==========================================
# 1. 加载实验数据并拟合 RSM 模型
# ==========================================
df = pd.read_csv('ccf.csv')
X = df[['x1_乳糖', 'x2_马铃薯浸粉', 'x3_磷酸二氢钾', 'x4_半胱氨酸']].values
y_od600 = df['OD600'].values
y_mumax = df['μmax'].values

poly = PolynomialFeatures(degree=2, include_bias=True)
X_poly = poly.fit_transform(X)

model_od600 = LinearRegression().fit(X_poly, y_od600)
model_mumax = LinearRegression().fit(X_poly, y_mumax)

pred_od600 = model_od600.predict(X_poly)
pred_mumax = model_mumax.predict(X_poly)

# ==========================================
# 2. 绘图函数
# ==========================================
def add_avp_subplot(ax, fig, y_true, y_pred, title):
    """在指定 ax 上绘制 Actual vs Predicted 散点图。"""
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    margin = (max_val - min_val) * 0.1
    lo, hi = min_val - margin, max_val + margin

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)

    # 对角基准线
    ax.plot([lo, hi], [lo, hi], color='gray', linestyle='-', linewidth=0.8, zorder=1)

    # 散点（方形，jet 色映射）
    sc = ax.scatter(y_true, y_pred, c=y_pred, cmap='jet',
                    marker='s', s=30, alpha=0.9, zorder=2)

    ax.set_title(title, fontweight='bold', pad=12, fontsize=11)
    ax.set_xlabel('Actual', fontweight='bold', fontsize=10)
    ax.set_ylabel('Predicted', fontweight='bold', fontsize=10)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    # 右下角水平 Colorbar
    cbaxes = inset_axes(ax, width="30%", height="5%",
                        loc='lower right', borderpad=2)
    cbar = fig.colorbar(sc, cax=cbaxes, orientation='horizontal')
    cbar.set_ticks([y_pred.min(), y_pred.max()])
    cbar.ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    tick_labels = cbar.ax.get_xticklabels()
    if len(tick_labels) >= 2:
        tick_labels[0].set_color('blue')
        tick_labels[-1].set_color('red')
    cbar.outline.set_visible(False)

# ==========================================
# 3. 生成图形
# ==========================================
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10})

fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

add_avp_subplot(axes[0], fig, y_od600, pred_od600,
                title=r'$\mathrm{OD_{600}}$ value of RSM')
add_avp_subplot(axes[1], fig, y_mumax, pred_mumax,
                title=r'Growth rate ($\mu_{max}$) of RSM')

plt.tight_layout()
plt.savefig('Figure3_ActualVsPredicted.png', dpi=300, bbox_inches='tight')
print('Saved: Figure3_ActualVsPredicted.png')
