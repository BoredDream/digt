#!/usr/bin/env python3
"""
合并原始实验数据与验证实验数据

输入：
  - data/data.csv                    原始 54 组数据
  - data/Nisin验证与补充实验设计.xlsx  验证实验数据（综合表）

输出：
  - merged_analysis/merged_data.csv  合并后 108 组数据
"""

import re
import pandas as pd
import numpy as np

# 读取原始数据
train_df = pd.read_csv("data/data.csv")
print(f"原始数据: {len(train_df)} 组")

# 读取验证数据（跳过合并标题行）
val_df = pd.read_excel("data/Nisin验证与补充实验设计.xlsx", sheet_name="综合表", header=1)
# 过滤掉无实际测量值的行
val_df = val_df.dropna(subset=["平均值μmax", "平均值OD600"]).reset_index(drop=True)
print(f"验证数据: {len(val_df)} 组")


def parse_coded_value(s):
    """从 '22.28(0.46)' 中提取编码值 0.46"""
    if isinstance(s, str):
        m = re.search(r"\(([\-0-9.]+)\)", s)
        if m:
            return float(m.group(1))
    return float(s)


# 提取验证数据的编码因子值
factor_cols = ["乳糖(g/L)", "马铃薯浸粉(g/L)", "磷酸二氢钾(g/L)", "半胱氨酸(g/L)"]
val_coded_data = {}
for col in factor_cols:
    val_coded_data[col] = [parse_coded_value(row[col]) for _, row in val_df.iterrows()]

val_coded = pd.DataFrame({
    "x1_乳糖": val_coded_data["乳糖(g/L)"],
    "x2_马铃薯浸粉": val_coded_data["马铃薯浸粉(g/L)"],
    "x3_磷酸二氢钾": val_coded_data["磷酸二氢钾(g/L)"],
    "x4_半胱氨酸": val_coded_data["半胱氨酸(g/L)"],
})

# 构建验证数据的标准格式
val_clean = pd.DataFrame({
    "实验号": val_df["实验号"].values,
    "x1_乳糖": val_coded["x1_乳糖"].values,
    "x2_马铃薯浸粉": val_coded["x2_马铃薯浸粉"].values,
    "x3_磷酸二氢钾": val_coded["x3_磷酸二氢钾"].values,
    "x4_半胱氨酸": val_coded["x4_半胱氨酸"].values,
    "μmax": val_df["平均值μmax"].values,
    "OD600": val_df["平均值OD600"].values,
    "数据来源": "验证",
})

# 原始数据添加来源标记
train_clean = train_df.copy()
train_clean["数据来源"] = "原始"

# 合并
merged = pd.concat([train_clean, val_clean], ignore_index=True)
merged["实验号"] = range(1, len(merged) + 1)

# 保存
merged.to_csv("merged_analysis/merged_data.csv", index=False, encoding="utf-8-sig")
print(f"\n合并完成: 共 {len(merged)} 组数据")
print(f"  原始: {(merged['数据来源']=='原始').sum()} 组")
print(f"  验证: {(merged['数据来源']=='验证').sum()} 组")
print(f"已保存: merged_analysis/merged_data.csv")

# 简单统计
print("\n合并数据统计:")
print(merged[["x1_乳糖", "x2_马铃薯浸粉", "x3_磷酸二氢钾", "x4_半胱氨酸", "OD600", "μmax"]].describe().round(4))
