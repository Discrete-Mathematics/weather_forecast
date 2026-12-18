# 基于时空耦合 LSTM 的大连近海气候与洋流七日智能预测

> 本稿由 `paper/generate_docx.py` 据 `results/metrics.json` 同步生成 Word 版。数值以实验结果为准，不使用混合量纲总体 R² 作为主指标。

## 摘要

传统统计预报与单变量时间序列模型难以刻画近海风、浪、流、温、压之间的非线性耦合。本文在无数据库约束下，构建“采集—预处理—时空耦合 LSTM—风险评估—可视化”五层系统。数据来自 Open-Meteo 对 ERA5、海浪与海流产品的统一接口，earth.nullschool.net 仅作可视化。研究区为大连近海五个格点（2021-10 至 2026-10）。测试集上，ST-LSTM 与中心站 LSTM 标准化 RMSE 均优于持续性预报与 Ridge；浪高、海流相对持续性具有正技巧，海温因热惯性仍以持续性更优。系统可输出未来七日海况与四级出海建议。

**关键词：** 海洋气象；LSTM；时空耦合；洋流预测；交互项；海洋风险评估

## 1–5 章

完整公式、实验表、图注与参考文献见：

- `paper/大连近海气候洋流七日预测_中文稿.docx`
- `paper/Dalian_STLSTM_7day_marine_forecast_manuscript.docx`

图件位于 `figures/`，指标位于 `results/metrics.json`。
