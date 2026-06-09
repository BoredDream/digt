#!/usr/bin/env python3
"""
生成验证实验与补充实验的 Excel 文件
格式仿照：Nisin实验设计（讨论）.xlsx
"""

import os
import pickle
import numpy as np
import pandas as pd

# ============================================================================
# 编码 ↔ 实际浓度换算
# ============================================================================
center = np.array([20.0, 40.0, 20.0, 3.0])
step   = np.array([5.0,  20.0, 10.0, 2.0])

def coded_to_actual(x):
    return center + x * step

def fmt_value(actual, coded):
    """格式化为：真实值(编码值)，如 15(-1)、22.28(0.46)"""
    # 对编码值为整数的，不显示小数点；非整数的保留两位
    if abs(coded - round(coded)) < 1e-6:
        code_str = f"{int(round(coded))}"
    else:
        code_str = f"{coded:.2f}"
    # 真实值：整数时不显示小数，非整数时保留两位并去尾0
    if abs(actual - round(actual)) < 1e-6:
        act_str = f"{int(round(actual))}"
    else:
        act_str = f"{actual:.2f}".rstrip('0').rstrip('.')
    return f"{act_str}({code_str})"

# ============================================================================
# 读取缓存或重新导入 generate_schemes 的逻辑获取 all_schemes
# ============================================================================
CACHE_FILE = ".schemes_cache.pkl"
all_schemes = None

if os.path.exists(CACHE_FILE):
    try:
        with open(CACHE_FILE, "rb") as f:
            cache = pickle.load(f)
        all_schemes = cache["all_schemes"]
        print(f"[缓存] 已读取 {CACHE_FILE}")
    except Exception as e:
        print(f"[缓存] 读取失败：{e}")

if all_schemes is None:
    print("[错误] 未找到缓存文件，请先运行 generate_schemes.py 生成缓存。")
    print("       cd /home/yaoyao/digt && source .venv/bin/activate && python generate_schemes.py")
    raise SystemExit(1)

# ============================================================================
# 构建验证实验 DataFrame
# ============================================================================

validation_rows = []
exp_no = 1

# 顺序：OD600 先，μmax 后；模型顺序：RSM, Ridge, Lasso, ElasticNet
for target in ["OD600", "μmax"]:
    for model_name in ["RSM", "Ridge", "Lasso", "ElasticNet"]:
        schemes = all_schemes[target][model_name]
        for i, (x, val) in enumerate(schemes, 1):
            act = coded_to_actual(x)
            row = {
                "实验号": exp_no,
                "乳糖(g/L)": fmt_value(act[0], x[0]),
                "马铃薯浸粉(g/L)": fmt_value(act[1], x[1]),
                "磷酸二氢钾(g/L)": fmt_value(act[2], x[2]),
                "半胱氨酸(g/L)": fmt_value(act[3], x[3]),
                "响应值y1": np.nan,
                "响应值y2": np.nan,
                "备注": f"{target}-{model_name}-{i}（预测{target}={val:.4f}）"
            }
            validation_rows.append(row)
            exp_no += 1

df_validation = pd.DataFrame(validation_rows)

# ============================================================================
# 构建补充实验 DataFrame
# ============================================================================

supplementary_rows = [
    # 第一批：+2 轴向点
    {
        "实验号": 1,
        "乳糖(g/L)": fmt_value(30.0, 2.0),
        "马铃薯浸粉(g/L)": fmt_value(40.0, 0.0),
        "磷酸二氢钾(g/L)": fmt_value(20.0, 0.0),
        "半胱氨酸(g/L)": fmt_value(3.0, 0.0),
        "响应值y1": np.nan,
        "响应值y2": np.nan,
        "备注": "+2轴向点-x1（测试高乳糖效应）"
    },
    {
        "实验号": 2,
        "乳糖(g/L)": fmt_value(20.0, 0.0),
        "马铃薯浸粉(g/L)": fmt_value(80.0, 2.0),
        "磷酸二氢钾(g/L)": fmt_value(20.0, 0.0),
        "半胱氨酸(g/L)": fmt_value(3.0, 0.0),
        "响应值y1": np.nan,
        "响应值y2": np.nan,
        "备注": "+2轴向点-x2（测试高马铃薯浸粉效应）"
    },
    {
        "实验号": 3,
        "乳糖(g/L)": fmt_value(20.0, 0.0),
        "马铃薯浸粉(g/L)": fmt_value(40.0, 0.0),
        "磷酸二氢钾(g/L)": fmt_value(40.0, 2.0),
        "半胱氨酸(g/L)": fmt_value(3.0, 0.0),
        "响应值y1": np.nan,
        "响应值y2": np.nan,
        "备注": "+2轴向点-x3（测试高磷酸盐效应）"
    },
    {
        "实验号": 4,
        "乳糖(g/L)": fmt_value(20.0, 0.0),
        "马铃薯浸粉(g/L)": fmt_value(40.0, 0.0),
        "磷酸二氢钾(g/L)": fmt_value(20.0, 0.0),
        "半胱氨酸(g/L)": fmt_value(7.0, 2.0),
        "响应值y1": np.nan,
        "响应值y2": np.nan,
        "备注": "+2轴向点-x4（测试高半胱氨酸效应）"
    },
    # 第二批：中心点重复
    {
        "实验号": 5,
        "乳糖(g/L)": fmt_value(20.0, 0.0),
        "马铃薯浸粉(g/L)": fmt_value(40.0, 0.0),
        "磷酸二氢钾(g/L)": fmt_value(20.0, 0.0),
        "半胱氨酸(g/L)": fmt_value(3.0, 0.0),
        "响应值y1": np.nan,
        "响应值y2": np.nan,
        "备注": "中心点重复-1"
    },
    {
        "实验号": 6,
        "乳糖(g/L)": fmt_value(20.0, 0.0),
        "马铃薯浸粉(g/L)": fmt_value(40.0, 0.0),
        "磷酸二氢钾(g/L)": fmt_value(20.0, 0.0),
        "半胱氨酸(g/L)": fmt_value(3.0, 0.0),
        "响应值y1": np.nan,
        "响应值y2": np.nan,
        "备注": "中心点重复-2"
    },
    {
        "实验号": 7,
        "乳糖(g/L)": fmt_value(20.0, 0.0),
        "马铃薯浸粉(g/L)": fmt_value(40.0, 0.0),
        "磷酸二氢钾(g/L)": fmt_value(20.0, 0.0),
        "半胱氨酸(g/L)": fmt_value(3.0, 0.0),
        "响应值y1": np.nan,
        "响应值y2": np.nan,
        "备注": "中心点重复-3"
    },
    {
        "实验号": 8,
        "乳糖(g/L)": fmt_value(20.0, 0.0),
        "马铃薯浸粉(g/L)": fmt_value(40.0, 0.0),
        "磷酸二氢钾(g/L)": fmt_value(20.0, 0.0),
        "半胱氨酸(g/L)": fmt_value(3.0, 0.0),
        "响应值y1": np.nan,
        "响应值y2": np.nan,
        "备注": "中心点重复-4"
    },
]

df_supplementary = pd.DataFrame(supplementary_rows)

# ============================================================================
# 构建综合表（接续编号）
# ============================================================================

df_combined_validation = df_validation.copy()
df_combined_supplementary = df_supplementary.copy()
df_combined_supplementary["实验号"] = df_combined_supplementary["实验号"] + len(df_validation)
df_combined = pd.concat([df_combined_validation, df_combined_supplementary], ignore_index=True)
df_combined["实验号"] = range(1, len(df_combined) + 1)

# ============================================================================
# 写入 Excel（先写 DataFrame，再用 openpyxl 插入标题行）
# ============================================================================

output_path = "data/Nisin验证与补充实验设计.xlsx"

with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
    df_combined.to_excel(writer, sheet_name='综合表', index=False)
    df_validation.to_excel(writer, sheet_name='验证实验', index=False)
    df_supplementary.to_excel(writer, sheet_name='补充实验', index=False)

# 使用 openpyxl 进行后处理：插入标题行、合并单元格、调整列宽
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, Border, Side

wb = load_workbook(output_path)

thin_border = Border(
    left=Side(style='thin'), right=Side(style='thin'),
    top=Side(style='thin'), bottom=Side(style='thin')
)

def insert_title_and_format(ws, title_text):
    """在 worksheet 顶部插入标题行，并格式化"""
    # 插入新行在顶部
    ws.insert_rows(1)
    
    # 写入标题
    title_cell = ws.cell(row=1, column=1)
    title_cell.value = title_text
    title_cell.font = Font(bold=True, size=12)
    title_cell.alignment = Alignment(horizontal='left', vertical='center')
    
    # 合并标题行所有列
    max_col = ws.max_column
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
    
    # 设置列宽
    col_widths = [10, 18, 24, 24, 22, 12, 12, 50]
    for i, width in enumerate(col_widths, 1):
        col_letter = ws.cell(row=2, column=i).column_letter
        ws.column_dimensions[col_letter].width = width
    
    # 设置表头样式（第二行）
    for col in range(1, max_col + 1):
        cell = ws.cell(row=2, column=col)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = thin_border
    
    # 设置数据行样式
    for row in range(3, ws.max_row + 1):
        for col in range(1, max_col + 1):
            cell = ws.cell(row=row, column=col)
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            cell.border = thin_border
            if col == 1:  # 实验号列加粗
                cell.font = Font(bold=True)

insert_title_and_format(wb['综合表'], f"综合实验设计（共{len(df_combined)}组，验证实验+补充实验）")
insert_title_and_format(wb['验证实验'], f"验证实验设计（共{len(df_validation)}组，多模型最优方案验证）")
insert_title_and_format(wb['补充实验'], f"补充实验设计（共{len(df_supplementary)}组，+2轴点与中心点重复）")

wb.save(output_path)
print(f"✅ Excel 文件已生成：{output_path}")
print(f"   - 综合表：{len(df_combined)} 组")
print(f"   - 验证实验：{len(df_validation)} 组")
print(f"   - 补充实验：{len(df_supplementary)} 组")
