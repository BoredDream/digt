# 论文写作执行计划(逐章 subagent 隔离)

## 全局约束(适用于所有 subagent)
- 中文学术书面语,禁用 AI 套话("随着…的发展""在当今""值得注意的是"等)
- 数据、数值、结论一律以指定的 reports/ 和 data/ 文件为准,严禁编造或美化
- 每个 subagent 只读分配给它的文件,不得自行扩展到其他章节的材料
- μmax 相关数值统一口径:中心点 CV 用 ____%(开写前由我确认后填入)
- 每章输出到 draft/ 目录下对应的 .md 文件,不要碰其他文件
- 只写正文,不要自己加图(图后续手动插),但要在该引用图表处标注 [图:文件名]

## 执行原则
- 一次只派一个 subagent 写一章,等它写完、我审过,再派下一章
- 每个 subagent 的 prompt 必须包含:① 该章大纲(从详细大纲里摘对应章节)② 该章允许读取的文件白名单 ③ 上一章已定稿的结论摘要(保证衔接,但不重写)
- subagent 之间不共享上下文,衔接信息由主 agent 显式传递

## 写作顺序(按材料把握度,非章节顺序)

### 任务 1 — 第四章 跨批次独立验证(高潮,先写)
- 输出:draft/ch4_validation.md
- 大纲:[第四章 4.1–4.7]
- 文件白名单:
  - reports/验证实验与补充实验设计分析.md
  - reports/Nisin论文大纲.md §7.2
  - reports/文献方法对比分析.md §3.2 §4
  - reports/综合分析报告.md
  - merged_analysis/merged_data.csv
  - merged_analysis/selected_schemes.csv
  - merged_analysis/分析报告.md
  - data/Nisin验证与补充实验设计.xlsx
- 重点:ML预测崩塌(1.73→1.00-1.26)是最硬证据,逻辑链要清晰

### 任务 2 — 第三章 OD600 建模与多模型对比
- 输出:draft/ch3_od600.md
- 大纲:[第三章 3.1–3.6]
- 文件白名单:
  - reports/rsm_report.md
  - reports/ml_report.md
  - reports/文献方法对比分析.md §3.3 §5.3
  - reports/μmax_OD600差异分析.md §2.1–2.3
  - reports/综合分析报告.md
  - data/data.csv
- 衔接:结尾引出"用独立验证检验ML最优是否为真"(接第四章)

### 任务 3 — 第五章 μmax 负结果与 MSA
- 输出:draft/ch5_mumax.md
- 大纲:[第五章 5.1–5.7]
- 文件白名单:
  - reports/μmax_OD600差异分析.md
  - reports/文献方法对比分析.md §2.3 §3.3 §4.1
  - reports/Nisin论文大纲.md §7.4
  - data/data.csv
- 硬约束:全程作"诚实负结果+测量系统诊断",严禁写成优化依据;CV 口径统一

### 任务 4 — 第二章 材料与方法
- 输出:draft/ch2_methods.md
- 大纲:[第二章 2.1–2.9]
- 文件白名单:
  - reports/Nisin论文大纲.md §6
  - reports/rsm_report.md、reports/ml_report.md
  - reports/文献方法对比分析.md §2.3 §3
  - scripts/rsm.py、scripts/ml.py、scripts/opt_rsm.py、scripts/validate_models.py
  - data/data.csv、data/ccf.csv、data/bbd.csv
- 注:2.9 方法学复现节标注为"建议移至附录"

### 任务 5 — 第一章 引言 + 第六章 结论展望(最后写,需回扣全文)
- 输出:draft/ch1_intro.md、draft/ch6_conclusion.md
- 前置条件:任务 1-4 全部定稿
- 大纲:[第一章 1.1–1.5]、[第六章 6.1–6.2]
- 文件白名单:
  - reports/Nisin论文大纲.md §5 §8 §9
  - draft/ 下已定稿的 ch2-ch5(用于回扣,不重写)
- 引言 1.3 是转折枢纽(RSM小样本局限→引出验证);结论要量化战绩;展望一句话带过代谢/DL/效价

## 收尾(全部章节定稿后)
- 派一个 review subagent 通读 draft/ 全部章节,只检查:① 跨章数值是否一致(尤其μmax CV、OD600各R²)② 术语前后是否统一 ③ 有无AI套话残留 ④ 衔接是否顺。只出问题清单,不改文字。
