# 大连近海气候与洋流七日预测

无数据库实验系统：调用 Open-Meteo（ERA5 / 海浪 / 海流），用多变量交互特征 + LSTM 预测未来 7 天海浪、风、海温、洋流与气压，并给出四级出海风险。[earth.nullschool.net](https://earth.nullschool.net/?push_animated=1&show_loading=0&webview_progress_bar=1&theme=light) 只做可视化，不当训练标签。

## 运行

```bash
pip install -r requirements.txt
python experiments/train.py
python app/server.py
```

浏览器打开 http://127.0.0.1:8765

若本机 `HTTP_PROXY=127.0.0.1:10810` 已失效，采集端已设置 `trust_env=False`，会直连 Open-Meteo。

## 论文与结果

- 中文稿：`paper/manuscript_zh.docx`
- 英文 SCI 稿：`paper/manuscript_en.docx`
- 指标：`results/metrics.json`
- 图：`figures/`

独立测试集（时间切分）上，浪高、海流相对持续性预报有正技巧（约 21% / 30% RMSE），海温因热惯性仍以持续性更好。不要使用混合量纲的总体 R²。
