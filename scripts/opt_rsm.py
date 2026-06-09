import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize

x1q = 'Q("x1_乳糖")'
x2q = 'Q("x2_马铃薯浸粉")'
x3q = 'Q("x3_磷酸二氢钾")'
x4q = 'Q("x4_半胱氨酸")'

formula_od = (
    f'OD600 ~ {x1q} + {x2q} + {x3q} + {x4q}'
    f' + {x1q}:{x2q} + {x1q}:{x3q} + {x1q}:{x4q} + {x2q}:{x3q} + {x2q}:{x4q} + {x3q}:{x4q}'
    f' + I({x1q}**2) + I({x2q}**2) + I({x3q}**2) + I({x4q}**2)'
)
formula_mu = (
    f'Q("μmax") ~ {x1q} + {x2q} + {x3q} + {x4q}'
    f' + {x1q}:{x2q} + {x1q}:{x3q} + {x1q}:{x4q} + {x2q}:{x3q} + {x2q}:{x4q} + {x3q}:{x4q}'
    f' + I({x1q}**2) + I({x2q}**2) + I({x3q}**2) + I({x4q}**2)'
)

# 基于全量实验数据（n=54）拟合 RSM 全二阶模型
df_full = pd.read_csv('data/data.csv')
model_od = smf.ols(formula=formula_od, data=df_full).fit()
model_mu = smf.ols(formula=formula_mu, data=df_full).fit()


def make_predictor(model):
    """提取回归系数，生成基于 numpy 的快速预测函数。"""
    b = model.params
    # 列名映射：确保兼容不同 statsmodels 版本生成的列名格式
    def _name(base, suffix=""):
        if suffix:
            return f"{base}:{suffix}"
        return base

    def predict(xarr):
        x1, x2, x3, x4 = xarr
        return (b['Intercept']
                + b[x1q] * x1 + b[x2q] * x2 + b[x3q] * x3 + b[x4q] * x4
                + b[_name(x1q, x2q)] * x1 * x2
                + b[_name(x1q, x3q)] * x1 * x3
                + b[_name(x1q, x4q)] * x1 * x4
                + b[_name(x2q, x3q)] * x2 * x3
                + b[_name(x2q, x4q)] * x2 * x4
                + b[_name(x3q, x4q)] * x3 * x4
                + b[f'I({x1q} ** 2)'] * x1 ** 2
                + b[f'I({x2q} ** 2)'] * x2 ** 2
                + b[f'I({x3q} ** 2)'] * x3 ** 2
                + b[f'I({x4q} ** 2)'] * x4 ** 2)
    return predict


predict_od = make_predictor(model_od)
predict_mu = make_predictor(model_mu)

bounds = [(-1, 1)] * 4
np.random.seed(0)

best_od = None
best_mu = None
for _ in range(3000):
    x0 = np.random.uniform(-1, 1, 4)
    r1 = minimize(lambda x: -predict_od(x), x0, method='L-BFGS-B', bounds=bounds)
    r2 = minimize(lambda x: -predict_mu(x), x0, method='L-BFGS-B', bounds=bounds)
    if best_od is None or r1.fun < best_od.fun:
        best_od = r1
    if best_mu is None or r2.fun < best_mu.fun:
        best_mu = r2

x_od = best_od.x
x_mu = best_mu.x

print("=== OD600 最优编码值 ===")
print("  [基于全量数据 n=54 的 RSM 全二阶模型]")
print(f"  X1={x_od[0]:.4f}, X2={x_od[1]:.4f}, X3={x_od[2]:.4f}, X4={x_od[3]:.4f}")
print(f"  预测 OD600 = {predict_od(x_od):.4f}")
print(f"  此时 μmax = {predict_mu(x_od):.4f} h⁻¹")

print("\n=== μmax 最优编码值 ===")
print("  [基于全量数据 n=54 的 RSM 全二阶模型]")
print(f"  X1={x_mu[0]:.4f}, X2={x_mu[1]:.4f}, X3={x_mu[2]:.4f}, X4={x_mu[3]:.4f}")
print(f"  预测 μmax = {predict_mu(x_mu):.4f} h⁻¹")
print(f"  此时 OD600 = {predict_od(x_mu):.4f}")

print("\n=== OD600 显著项 (p≤0.05, 全量模型) ===")
pvals_od = model_od.pvalues.drop("Intercept")
sig = pvals_od[pvals_od <= 0.05].sort_values()
for term, p in sig.items():
    coef = model_od.params[term]
    print(f"  {term:<50} coef={coef:+.6f}  p={p:.4f}")

print("\n=== μmax 显著项 (p≤0.05, 全量模型) ===")
pvals_mu = model_mu.pvalues.drop("Intercept")
sig = pvals_mu[pvals_mu <= 0.05].sort_values()
for term, p in sig.items():
    coef = model_mu.params[term]
    print(f"  {term:<50} coef={coef:+.6f}  p={p:.4f}")
