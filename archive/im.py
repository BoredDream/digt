import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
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

def predict(model, xa, xb, idx_a, idx_b, fixed=None):
    """在第 idx_a、idx_b 轴构成的网格上预测响应值，其余变量固定为 0。"""
    base = np.zeros(4) if fixed is None else np.array(fixed, dtype=float)
    za = xa.ravel()
    zb = xb.ravel()
    pts = np.tile(base, (len(za), 1))
    pts[:, idx_a] = za
    pts[:, idx_b] = zb
    pred = model.predict(poly.transform(pts))
    return pred.reshape(xa.shape)

# ==========================================
# 2. 变量定义
# ==========================================
VAR_NAMES = ['RN (x1)', 'RC (x2)', 'AN (x3)', 'AC (x4)']
PAIRS = [
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 3), (2, 3),
]
PANEL_LABELS = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

grid = np.linspace(-1, 1, 80)
GA, GB = np.meshgrid(grid, grid)

# ==========================================
# 3. 通用绘图函数
# ==========================================
def plot_figure2(model, response_label, filename, z_label):
    fig = plt.figure(figsize=(12, 24))
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10})

    for row, (ia, ib) in enumerate(PAIRS):
        fixed = [0.0, 0.0, 0.0, 0.0]
        Z = predict(model, GA, GB, ia, ib, fixed)

        x_label = VAR_NAMES[ia]
        y_label = VAR_NAMES[ib]

        # 实验散点（投影到该平面，其余变量在 0 附近的点）
        mask = np.ones(len(df), dtype=bool)
        for k in range(4):
            if k != ia and k != ib:
                mask &= (np.abs(X[:, k]) <= 0.01)
        scatter_a = X[mask, ia]
        scatter_b = X[mask, ib]
        scatter_z = (y_od600 if response_label == 'OD\u2086\u2080\u2080' else y_mumax)[mask]

        # ---- 3D 响应面 ----
        ax3d = fig.add_subplot(6, 2, row * 2 + 1, projection='3d')
        surf = ax3d.plot_surface(GA, GB, Z, cmap='jet', alpha=0.85,
                                 edgecolor='k', linewidth=0.2)
        if len(scatter_a) > 0:
            ax3d.scatter(scatter_a, scatter_b, scatter_z,
                         color='red', s=30, edgecolors='black',
                         linewidths=0.5, zorder=5)
        ax3d.set_xlabel(x_label, fontsize=9, labelpad=6)
        ax3d.set_ylabel(y_label, fontsize=9, labelpad=6)
        ax3d.set_zlabel(z_label, fontsize=9, labelpad=6)
        ax3d.view_init(elev=30, azim=135)
        ax3d.text2D(0.05, 0.95, PANEL_LABELS[row],
                    transform=ax3d.transAxes, fontsize=11, fontweight='bold')
        fig.colorbar(surf, ax=ax3d, shrink=0.5, aspect=10, pad=0.1)

        # ---- 2D 等高线 ----
        ax2d = fig.add_subplot(6, 2, row * 2 + 2)
        cf = ax2d.contourf(GA, GB, Z, levels=20, cmap='jet', alpha=0.85)
        cl = ax2d.contour(GA, GB, Z, levels=20, colors='black', linewidths=0.4)
        ax2d.clabel(cl, inline=True, fontsize=7, colors='black')
        if len(scatter_a) > 0:
            ax2d.scatter(scatter_a, scatter_b, color='red', s=25,
                         edgecolors='black', linewidths=0.5, zorder=5)
        ax2d.set_xlabel(x_label, fontsize=9)
        ax2d.set_ylabel(y_label, fontsize=9)
        ax2d.text(0.05, 0.95, PANEL_LABELS[row],
                  transform=ax2d.transAxes, fontsize=11,
                  fontweight='bold', va='top')
        fig.colorbar(cf, ax=ax2d, shrink=0.8, aspect=15)

    fig.suptitle(f'Figure 2 — Response surface and contour plots for {response_label}',
                 fontsize=13, fontweight='bold', y=1.002)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f'Saved: {filename}')
    plt.close(fig)

# ==========================================
# 4. 生成 Figure 2(A) 和 Figure 2(B)
# ==========================================
plot_figure2(model_od600, 'OD\u2086\u2080\u2080',
             'Figure2A_OD600.png', 'OD\u2086\u2080\u2080')

plot_figure2(model_mumax, '\u03bcmax',
             'Figure2B_mumax.png', '\u03bcmax (h\u207b\u00b9)')

print('Done.')
