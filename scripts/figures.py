import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import FormatStrFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import statsmodels.formula.api as smf

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10})

# ==========================================
# 1. 数据加载与模型拟合（共享，只做一次）
# ==========================================
df = pd.read_csv('data/data.csv')
X = df[['x1_乳糖', 'x2_马铃薯浸粉', 'x3_磷酸二氢钾', 'x4_半胱氨酸']].values
y_od600 = df['OD600'].values
y_mumax = df['μmax'].values

_x1, _x2, _x3, _x4 = 'Q("x1_乳糖")', 'Q("x2_马铃薯浸粉")', 'Q("x3_磷酸二氢钾")', 'Q("x4_半胱氨酸")'

_formula_od = (
    f'OD600 ~ {_x1} + {_x2} + {_x3} + {_x4}'
    f' + {_x1}:{_x2} + {_x1}:{_x3} + {_x1}:{_x4} + {_x2}:{_x3} + {_x2}:{_x4} + {_x3}:{_x4}'
    f' + I({_x1}**2) + I({_x2}**2) + I({_x3}**2) + I({_x4}**2)'
)
_formula_mu = (
    f'Q("μmax") ~ {_x1} + {_x2} + {_x3} + {_x4}'
    f' + {_x1}:{_x2} + {_x1}:{_x3} + {_x1}:{_x4} + {_x2}:{_x3} + {_x2}:{_x4} + {_x3}:{_x4}'
    f' + I({_x1}**2) + I({_x2}**2) + I({_x3}**2) + I({_x4}**2)'
)

model_od600 = smf.ols(formula=_formula_od, data=df).fit()
model_mumax = smf.ols(formula=_formula_mu, data=df).fit()

pred_od600 = model_od600.fittedvalues.values
pred_mumax = model_mumax.fittedvalues.values

# 拟合效果好的点的阈值（|残差| ≤ 1×RMSE）
rmse_od600 = np.sqrt(np.mean((y_od600 - pred_od600) ** 2))
rmse_mumax = np.sqrt(np.mean((y_mumax - pred_mumax) ** 2))
good_od600 = np.abs(y_od600 - pred_od600) <= rmse_od600
good_mumax = np.abs(y_mumax - pred_mumax) <= rmse_mumax

# ==========================================
# 2. 工具函数
# ==========================================
VAR_NAMES  = ['X1', 'X2', 'X3', 'X4']
PAIRS      = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
PANEL_LABELS = ['(a)','(b)','(c)','(d)','(e)','(f)']
COL_NAMES  = ['x1_乳糖', 'x2_马铃薯浸粉', 'x3_磷酸二氢钾', 'x4_半胱氨酸']
grid = np.linspace(-1, 1, 80)
GA, GB = np.meshgrid(grid, grid)

def predict_surface(model, xa, xb, idx_a, idx_b):
    """在 idx_a/idx_b 平面上预测，其余变量固定为 0。"""
    pts = pd.DataFrame(np.zeros((xa.size, 4)), columns=COL_NAMES)
    pts[COL_NAMES[idx_a]] = xa.ravel()
    pts[COL_NAMES[idx_b]] = xb.ravel()
    return model.predict(pts).values.reshape(xa.shape)

# ==========================================
# 3. Figure 2：响应面 + 等高线（3 行 × 2 列）
# ==========================================
def plot_figure2(model, y_data, good_mask, response_label, filename, z_label, azim=135, elev=30):
    fig = plt.figure(figsize=(14, 18))
    fig.suptitle(
        f'Surface and contour plots for {response_label}\n'
        f'(Full RSM model, CCF+BBD combined, n=54)',
        fontsize=13, fontweight='bold', y=1.01
    )

    for row, (ia, ib) in enumerate(PAIRS):
        Z = predict_surface(model, GA, GB, ia, ib)
        x_label = VAR_NAMES[ia]
        y_label = VAR_NAMES[ib]

        # 筛选散点：非绘图轴编码值 ≤ 0.5，且拟合效果好（|残差| ≤ RMSE）
        mask = good_mask.copy()
        for k in range(4):
            if k != ia and k != ib:
                mask &= (np.abs(X[:, k]) <= 0.5)
        sx = X[mask, ia]
        sy = X[mask, ib]
        sz = y_data[mask]

        # ---- 3D 响应面（左列）----
        ax3 = fig.add_subplot(6, 2, row * 2 + 1, projection='3d')
        surf = ax3.plot_surface(GA, GB, Z, cmap='jet', alpha=0.85,
                                edgecolor='k', linewidth=0.15)
        if len(sx):
            ax3.scatter(sx, sy, sz, color='red', s=25,
                        edgecolors='black', linewidths=0.4, zorder=5)
        ax3.set_xlabel(x_label, fontsize=8, labelpad=5)
        ax3.set_ylabel(y_label, fontsize=8, labelpad=5)
        ax3.set_zlabel(z_label, fontsize=8, labelpad=5)
        ax3.view_init(elev=elev, azim=azim)
        ax3.tick_params(labelsize=7)
        ax3.text2D(0.05, 0.95, PANEL_LABELS[row],
                   transform=ax3.transAxes, fontsize=10, fontweight='bold')
        fig.colorbar(surf, ax=ax3, shrink=0.45, aspect=10, pad=0.08)

        # ---- 2D 等高线（右列）----
        ax2 = fig.add_subplot(6, 2, row * 2 + 2)
        cf = ax2.contourf(GA, GB, Z, levels=20, cmap='jet', alpha=0.85)
        cl = ax2.contour(GA, GB, Z, levels=20, colors='black', linewidths=0.35)
        ax2.clabel(cl, inline=True, fontsize=6, colors='black')
        if len(sx):
            ax2.scatter(sx, sy, color='red', s=20,
                        edgecolors='black', linewidths=0.4, zorder=5)
        ax2.set_xlabel(x_label, fontsize=8)
        ax2.set_ylabel(y_label, fontsize=8)
        ax2.tick_params(labelsize=7)
        ax2.text(0.05, 0.95, PANEL_LABELS[row],
                 transform=ax2.transAxes, fontsize=10,
                 fontweight='bold', va='top')
        fig.colorbar(cf, ax=ax2, shrink=0.8, aspect=14)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f'Saved: {filename}')
    plt.close(fig)

# ==========================================
# 4. Figure 3：预测值 vs 实际值
# ==========================================
def plot_figure3():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    datasets = [
        (y_od600, pred_od600, r'$\mathrm{OD_{600}}$ value of RSM'),
        (y_mumax, pred_mumax, r'Growth rate ($\mu_{max}$) of RSM'),
    ]

    sc_list = []
    for ax, (y_true, y_pred, title) in zip(axes, datasets):
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        margin = (hi - lo) * 0.1
        lo, hi = lo - margin, hi + margin

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.plot([lo, hi], [lo, hi], color='gray', linewidth=0.8, zorder=1)
        sc = ax.scatter(y_true, y_pred, c=y_pred, cmap='jet',
                        marker='s', s=35, alpha=0.9, zorder=2)
        sc_list.append(sc)
        ax.set_title(title, fontweight='bold', pad=12, fontsize=11)
        ax.set_xlabel('Actual', fontweight='bold', fontsize=10)
        ax.set_ylabel('Predicted', fontweight='bold', fontsize=10)
        ax.tick_params(labelsize=9)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)

        cbaxes = inset_axes(ax, width='30%', height='5%',
                            loc='lower right', borderpad=2)
        cbar = fig.colorbar(sc, cax=cbaxes, orientation='horizontal')
        cbar.set_ticks([y_pred.min(), y_pred.max()])
        cbar.ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
        cbar.outline.set_visible(False)

        # 强制渲染后再设置刻度颜色
        fig.canvas.draw()
        tick_labels = cbar.ax.get_xticklabels()
        if len(tick_labels) >= 2:
            tick_labels[0].set_color('blue')
            tick_labels[-1].set_color('red')

    plt.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.12, wspace=0.3)
    plt.savefig('figures/Figure3_ActualVsPredicted.png', dpi=300, bbox_inches='tight')
    print('Saved: Figure3_ActualVsPredicted.png')
    plt.close(fig)

# ==========================================
# 5. 生成所有图
# ==========================================
plot_figure2(model_od600, y_od600, good_od600, 'OD\u2086\u2080\u2080',
             'Figure2A_OD600.png', 'OD\u2086\u2080\u2080')

plot_figure2(model_mumax, y_mumax, good_mumax, '\u03bcmax',
             'Figure2B_mumax.png', '\u03bcmax (h\u207b\u00b9)', azim=135, elev=-30)

plot_figure3()

print('All figures generated.')
