import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import FormatStrFormatter
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10})

# ==========================================
# 1. 数据加载与子集划分
# ==========================================
df = pd.read_csv('data/data.csv')
X_all = df[['x1_乳糖', 'x2_马铃薯浸粉', 'x3_磷酸二氢钾', 'x4_半胱氨酸']].values
y_od600_all = df['OD600'].values
y_mumax_all = df['μmax'].values

# 按非零变量个数识别设计类型
nonzero = (X_all != 0).sum(axis=1)
# CCF：全因子点(4个非零) + 轴点(1个非零) + 中心点(0个非零)
ccf_idx = np.where((nonzero == 4) | (nonzero == 1) | (nonzero == 0))[0]
# BBD：BBD点(2个非零) + 中心点(0个非零)
bbd_idx = np.where((nonzero == 2) | (nonzero == 0))[0]

print(f'CCF 子集：{len(ccf_idx)} 行，实验号 {df["实验号"].values[ccf_idx][[0,-1]]}')
print(f'BBD 子集：{len(bbd_idx)} 行，实验号 {df["实验号"].values[bbd_idx][[0,-1]]}')

# ==========================================
# 2. 工具常量
# ==========================================
VAR_NAMES    = ['X1', 'X2', 'X3', 'X4']
PAIRS        = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
PANEL_LABELS = ['(a)','(b)','(c)','(d)','(e)','(f)']
grid = np.linspace(-1, 1, 80)
GA, GB = np.meshgrid(grid, grid)

# ==========================================
# 3. 子集绘图函数
# ==========================================
def plot_figure2_sub(model, poly, X_sub, y_data, good_mask,
                     response_label, filename, z_label, azim=135):
    """
    与 figures.py 的 plot_figure2 逻辑完全一致，
    但 poly 和 X_sub 来自对应子集的拟合结果。
    """
    def predict_surface(xa, xb, idx_a, idx_b):
        pts = np.zeros((xa.size, 4))
        pts[:, idx_a] = xa.ravel()
        pts[:, idx_b] = xb.ravel()
        return model.predict(poly.transform(pts)).reshape(xa.shape)

    fig = plt.figure(figsize=(14, 18))
    fig.suptitle(
        f'Surface and contour plots for {response_label}',
        fontsize=13, fontweight='bold', y=1.01
    )

    for row, (ia, ib) in enumerate(PAIRS):
        Z = predict_surface(GA, GB, ia, ib)
        x_label = VAR_NAMES[ia]
        y_label = VAR_NAMES[ib]

        # 散点筛选：good_mask AND 非绘图轴 |x| ≤ 0.5
        mask = good_mask.copy()
        for k in range(4):
            if k != ia and k != ib:
                mask &= (np.abs(X_sub[:, k]) <= 0.5)
        sx = X_sub[mask, ia]
        sy = X_sub[mask, ib]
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
        ax3.view_init(elev=30, azim=azim)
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
# 4. 对每个子集拟合并绘图
# ==========================================
SUBSETS = [
    ('CCF', ccf_idx, 135, 315),
    ('BBD', bbd_idx, 135, 315),
]

for name, idx, azim_od, azim_mu in SUBSETS:
    X_sub      = X_all[idx]
    y_od_sub   = y_od600_all[idx]
    y_mu_sub   = y_mumax_all[idx]

    poly_sub   = PolynomialFeatures(degree=2, include_bias=True)
    X_poly_sub = poly_sub.fit_transform(X_sub)

    model_od_sub = LinearRegression().fit(X_poly_sub, y_od_sub)
    model_mu_sub = LinearRegression().fit(X_poly_sub, y_mu_sub)

    pred_od = model_od_sub.predict(X_poly_sub)
    pred_mu = model_mu_sub.predict(X_poly_sub)

    rmse_od = np.sqrt(np.mean((y_od_sub - pred_od) ** 2))
    rmse_mu = np.sqrt(np.mean((y_mu_sub - pred_mu) ** 2))

    good_od = np.abs(y_od_sub - pred_od) <= rmse_od
    good_mu = np.abs(y_mu_sub - pred_mu) <= rmse_mu

    print(f'\n--- {name} ---')
    print(f'OD600  RMSE={rmse_od:.4f}, 拟合好的点={good_od.sum()}/{len(good_od)}')
    print(f'μmax   RMSE={rmse_mu:.4f}, 拟合好的点={good_mu.sum()}/{len(good_mu)}')

    plot_figure2_sub(
        model_od_sub, poly_sub, X_sub, y_od_sub, good_od,
        f'OD\u2086\u2080\u2080 ({name})',
        f'figures/Figure2A_OD600_{name}.png',
        'OD\u2086\u2080\u2080',
        azim=azim_od
    )
    plot_figure2_sub(
        model_mu_sub, poly_sub, X_sub, y_mu_sub, good_mu,
        f'\u03bcmax ({name})',
        f'figures/Figure2B_mumax_{name}.png',
        '\u03bcmax (h\u207b\u00b9)',
        azim=azim_mu
    )

print('\nAll subset figures generated.')
