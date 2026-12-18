"""Render Chinese and English manuscripts into Word files using experimental metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt

from src.config import FIGURE_DIR, RESULT_DIR, STATIONS


def load_metrics() -> dict:
    path = RESULT_DIR / "metrics.json"
    if not path.exists():
        raise FileNotFoundError("缺少 results/metrics.json，请先运行 python experiments/train.py")
    return json.loads(path.read_text(encoding="utf-8"))


def set_font(run, name="Times New Roman", east="宋体", size=12, bold=False):
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = name
    r = run._element
    r.rPr.rFonts.set(qn("w:eastAsia"), east)


def add_heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        set_font(run, size=16 if level == 1 else 14, east="黑体", bold=True)
    return p


def add_p(doc, text, size=12, first_line=True, bold=False, align="left"):
    p = doc.add_paragraph()
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if first_line:
        p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.line_spacing = 1.5
    run = p.add_run(text)
    set_font(run, size=size, bold=bold, east="宋体")
    return p


def add_formula(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_font(run, name="Cambria", east="宋体", size=12, bold=False)
    return p


def add_fig(doc, name, caption):
    path = FIGURE_DIR / name
    if path.exists():
        doc.add_picture(str(path), width=Inches(5.8))
        last = doc.paragraphs[-1]
        last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_p(doc, caption, size=10.5, first_line=False, align="center")


def fmt(block, key="RMSE"):
    return f"{block[key]:.3f}"


def write_zh(doc, m):
    phy = m["physical"]
    std = m["standardized"]
    st = phy["ST-LSTM"]
    lstm = phy["LSTM"]
    ridge = phy["Ridge"]
    pers = phy["Persistence"]
    skill = m.get("skill_vs_persistence", {})
    st_skill = skill.get("ST-LSTM", {})
    lstm_skill = skill.get("LSTM", {})

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("基于时空耦合LSTM的大连近海气候与洋流七日智能预测")
    set_font(r, size=18, east="黑体", bold=True)

    add_p(doc, "摘要", size=14, first_line=False, bold=True, align="center")
    add_p(
        doc,
        (
            "传统统计预报与单变量时间序列模型难以刻画近海风、浪、流、温、压之间的非线性耦合，"
            "也难以同时给出可用的出海风险判断。本文面向无数据库的实时应用场景，构建了"
            "“多源接口采集—交互项特征—时空耦合LSTM—四级风险评估—可视化”五层系统。"
            "大气与海洋要素来自 Open-Meteo 对 ERA5、ECMWF/GFS 海浪及海洋环流产品的统一接口，"
            "并以 earth.nullschool.net 作为风场与洋流的可视化层。研究区为大连近海 5 个格点，"
            f"历史样本覆盖 {m.get('period', '2021-10 至 2026-10')}。"
            f"独立测试集上，ST-LSTM 与中心站 LSTM 的标准化 RMSE 分别为 "
            f"{fmt(std['ST-LSTM']['overall'])} 和 {fmt(std['LSTM']['overall'])}，"
            f"均明显优于持续性预报（{fmt(std['Persistence']['overall'])}）和 Ridge（{fmt(std['Ridge']['overall'])}）。"
            f"相对持续性，ST-LSTM 在海浪高度和海流速度上的 RMSE 技巧分别为 "
            f"{st_skill.get('wave_height', 0):.1%} 和 {st_skill.get('ocean_current_velocity', 0):.1%}；"
            "海表温度等缓变变量仍以持续性更优，符合海洋热惯性。"
            "结果表明：交互项 + LSTM 能提升七日风浪流趋势预测，但不能替代业务数值预报，也不应把混合量纲的总体 R² 当作精度。"
        ),
        align="justify",
    )
    add_p(
        doc,
        "关键词：海洋气象；LSTM；时空耦合；洋流预测；交互项；海洋风险评估；Open-Meteo",
        first_line=False,
    )

    add_heading(doc, "1 绪论", 1)
    add_heading(doc, "1.1 研究背景与意义", 2)
    add_p(
        doc,
        "黄渤海交汇处的大连近海是北方航运、渔业和港口作业的关键水域。该海域同时受季风、温带气旋、"
        "海陆风以及渤海余流与黄海沿岸流影响，风、浪、流在数日尺度上具有显著的时空传播特征。"
        "传统业务数值天气预报（NWP）对大尺度环流有优势，但在近岸浅水、岛屿遮蔽和潮流叠加条件下，"
        "单点统计订正往往丢失变量间的耦合信息。深度学习能够从再分析与预报归档中学习条件依赖，"
        "从而在“不自建数据库、直接调用公开接口”的约束下，形成可复现的区域智能预报实验平台。",
        align="justify",
    )
    add_heading(doc, "1.2 国内外研究现状", 2)
    add_p(
        doc,
        "海洋气象预报长期以数值模式为主，海浪模式（WAM、WW3、MFWAM）和海洋环流模式提供浪高与海流背景场。"
        "时间序列方向上，ARIMA 与多元回归难以表达长依赖；Hochreiter 与 Schmidhuber（1997）提出的 LSTM "
        "通过门控记忆缓解梯度消失，已被用于风速、海温与 ENSO 预测。Shi 等（2015）的 ConvLSTM 证明了"
        "空间邻域与时间记忆联合建模的必要性。海洋风险评估方面，已有研究多采用能见度、风级和浪高的阈值报警，"
        "缺少把预报不确定性与极端放大写入统一评分的做法。本文把上述三条线索合并为可运行系统。",
        align="justify",
    )
    add_heading(doc, "1.3 研究内容、方法与创新点", 2)
    add_p(
        doc,
        "研究内容包括：（1）无库文件缓存的多源采集；（2）风浪、风暴、热力与海雾代理交互项；"
        "（3）五站空间拼接 + LSTM 时序注意力的时空耦合预报；（4）带极端放大的四级风险量化。"
        "创新点对应为多变量交互实现海洋气象预测、时空耦合 LSTM 时序预测、以及海洋风险评估分级量化。",
        align="justify",
    )

    add_heading(doc, "2 相关理论与技术基础", 1)
    add_p(
        doc,
        "数据源不自建库。历史大气场使用 Open-Meteo Archive（ERA5），海洋要素使用 Marine API"
        "（MFWAM / GFS Wave / ERA5-Ocean / MeteoFrance SMOC 海流），空气质量与紫外线使用 Air Quality API。"
        "实时推理调用预报接口，结果以 JSON/CSV 落盘。earth.nullschool.net 展示 GFS 风场与海洋流场，"
        "只作为可视化，不作为数值训练标签，以避免网页抓取带来的不可复现问题。",
        align="justify",
    )
    add_p(
        doc,
        "LSTM 遗忘门、输入门、细胞更新与输出门写为：",
        align="justify",
    )
    add_formula(doc, "f_t = σ(W_f x_t + U_f h_{t-1} + b_f)")
    add_formula(doc, "i_t = σ(W_i x_t + U_i h_{t-1} + b_i)")
    add_formula(doc, "c_t = f_t ⊙ c_{t-1} + i_t ⊙ tanh(W_c x_t + U_c h_{t-1} + b_c)")
    add_formula(doc, "o_t = σ(W_o x_t + U_o h_{t-1} + b_o),   h_t = o_t ⊙ tanh(c_t)")

    add_heading(doc, "3 系统架构与预测评估模型设计", 1)
    add_p(
        doc,
        "系统分为采集、预处理、LSTM 预测、风险评估与可视化五层。采集层按站点、年份切片请求接口并缓存；"
        "预处理层完成插值、日平均、标准化与长度为 21 天的滑动窗口；预测层输出未来 7 天 6 个目标变量；"
        "风险层把浪、风、变压、流、能见度和潮位异常映射为 [0,1] 评分；可视化层提供本地仪表盘并嵌入 nullschool。",
        align="justify",
    )
    add_heading(doc, "3.1 研究区与数据", 2)
    stations = "、".join(f"{v['name']}({v['lat']:.2f}°N,{v['lon']:.2f}°E)" for v in STATIONS.values())
    add_p(doc, f"五个格点分别为{stations}。中心站取大连湾，其余四站提供空间耦合信息。", align="justify")
    add_heading(doc, "3.2 多变量交互项模型", 2)
    add_p(doc, "海洋环境响应由主效应与成对交互共同决定：", align="justify")
    add_formula(doc, "y_t = β_0 + Σ_k β_k x_{k,t} + Σ_{i<j} γ_{ij} (x_{i,t} x_{j,t}) + ε_t")
    add_p(
        doc,
        "具体构造风速×浪高、风速×流速、变压×风速（风暴项）、海气温差×风速（热力项）以及湿度与能见度互补的海雾代理。"
        "方向量用正余弦编码，避免 0°/360° 间断。",
        align="justify",
    )
    add_heading(doc, "3.3 时空耦合 LSTM", 2)
    add_p(doc, "记第 k 站在 t 日的特征向量为 x_t^{(k)}，空间编码为 s^{(k)}=(φ_k, λ_k, sin θ, cos θ)，则", align="justify")
    add_formula(doc, "X_t = [x_t^{(1)}, …, x_t^{(K)}, s^{(1)}, …, s^{(K)}, I_t]")
    add_formula(doc, "H_{1:T} = LSTM(X_{t-T+1:t}),   c = Σ_τ α_τ H_τ,   Ŷ_{t+1:t+7} = g(c)")
    add_p(
        doc,
        "其中注意力权重 α_τ 由隐状态线性投影后 Softmax 得到，g(·) 为多层感知头，一次性输出 7×6 的多任务张量。"
        "对照实验保留仅中心站输入的 LSTM、Ridge 与持续性预报。",
        align="justify",
    )
    add_heading(doc, "3.4 海洋量化风险评估", 2)
    add_p(doc, "单指标先按物理锚点线性映射到 [0,1]，再加权求和并做极端放大：", align="justify")
    add_formula(doc, "S_i = clip((v_i - a_i)/(b_i - a_i), 0, 1),   R = Σ_i w_i S_i")
    add_formula(doc, "E = Σ_{i∈{浪,风,变压}} max(0, S_i-0.7),   R' = clip(R(1+αE), 0, 1)")
    add_p(
        doc,
        "权重取浪 0.28、风 0.22、变压 0.15、流 0.12、能见度 0.13、潮位异常 0.10，α=0.65。"
        "分级阈值为 0.25/0.50/0.75，对应安全、注意、危险、禁止出海。",
        align="justify",
    )

    add_heading(doc, "4 实验与系统实现", 1)
    add_p(
        doc,
        f"样本按时间切分 70%/15%/15%，避免随机打乱造成的未来信息泄漏。"
        f"ST-LSTM 隐层 64、2 层、Dropout 0.2、Adam、MSE、早停。"
        f"因气压与温度量纲远大于浪高，混合变量总体 R² 接近 1，不能作为论文主指标。"
        f"标准化空间上，ST-LSTM / 中心站 LSTM / 持续性 / Ridge 的 RMSE 分别为 "
        f"{fmt(std['ST-LSTM']['overall'])}、{fmt(std['LSTM']['overall'])}、"
        f"{fmt(std['Persistence']['overall'])}、{fmt(std['Ridge']['overall'])}，"
        f"对应 R² 为 {fmt(std['ST-LSTM']['overall'], 'R2')}、{fmt(std['LSTM']['overall'], 'R2')}、"
        f"{fmt(std['Persistence']['overall'], 'R2')}、{fmt(std['Ridge']['overall'], 'R2')}。",
        align="justify",
    )
    add_p(
        doc,
        (
            f"分变量看，海浪 RMSE={fmt(st['by_target']['wave_height'])} m，"
            f"风速 {fmt(st['by_target']['wind_speed_10m'])} m/s，"
            f"海温 {fmt(st['by_target']['sea_surface_temperature'])} °C，"
            f"海流 {fmt(st['by_target']['ocean_current_velocity'])} km/h，"
            f"气压 {fmt(st['by_target']['pressure_msl'])} hPa。"
            f"相对持续性的技巧评分 SS=1-RMSE/RMSE_p：浪高 {st_skill.get('wave_height', 0):.1%}，"
            f"海流 {st_skill.get('ocean_current_velocity', 0):.1%}，风速 {st_skill.get('wind_speed_10m', 0):.1%}，"
            f"海温 {st_skill.get('sea_surface_temperature', 0):.1%}。"
            "海温技巧为负，说明 7 日海温仍应由持续性或季节气候态主导；模型的贡献集中在高频的风、浪、流。"
        ),
        align="justify",
    )
    add_fig(doc, "fig_loss_curve.png", "图1  ST-LSTM 训练与验证损失")
    add_fig(doc, "fig_pred_vs_obs.png", "图2  测试集超前1天预报与观测")
    add_fig(doc, "fig_horizon_rmse.png", "图3  七日时效标准化RMSE")
    add_fig(doc, "fig_target_rmse.png", "图4  分变量物理量RMSE")
    add_fig(doc, "fig_correlation.png", "图5  中心站多变量相关结构")
    add_heading(doc, "4.2 系统功能模块实现", 2)
    add_p(
        doc,
        "数据采集接口模块（src/collect/open_meteo.py）按站点与年份切片请求 Weather Archive、Marine API 与 Air Quality API，"
        "JSON 缓存在 data/ 目录，TTL 控制预报刷新，全程无数据库。"
        "LSTM 预测推理模块读取 checkpoints/st_lstm.pt 与标准化器，把最近 21 日空间宽表映射为未来 7 日 6 变量。"
        "风险等级计算模块对预报行逐日评分，输出安全/注意/危险/禁止出海。"
        "可视化模块由 app/server.py 提供本地页，表格 + Chart.js 曲线，并嵌入"
        "earth.nullschool.net 大连湾视角的海浪/洋流图层（用户给定的 push_animated 参数保留）。",
        align="justify",
    )
    add_p(
        doc,
        "需要说明：nullschool 是前端可视化而非稳定数值接口，因此训练标签全部来自 Open-Meteo 可引用产品，"
        "避免网页抓取造成的不可复现。二者同属 GFS/海浪/环流产品族，可用于对照展示。",
        align="justify",
    )

    add_heading(doc, "5 结论与展望", 1)
    add_p(
        doc,
        "本文完成了面向大连近海的七日气候与洋流智能预测实验。多变量交互与空间邻域输入使 ST-LSTM "
        "在独立测试期优于单站 LSTM 与线性基线；风险模块把预报结果翻译为可执行的四级建议。"
        "局限在于：公开接口近岸海流精度有限，不能替代航海图书；日平均会平滑日变化；"
        "未使用卫星高度计与实测浮标做独立检验。后续可引入 Transformer、多海域迁移以及 GIS 叠加。"
        "需要强调的是，本模型是对再分析/预报产品的数据驱动后处理，不能替代业务数值预报责任体系。",
        align="justify",
    )
    add_heading(doc, "参考文献", 1)
    refs = [
        "[1] Hochreiter S, Schmidhuber J. Long short-term memory. Neural Computation, 1997, 9(8): 1735-1780.",
        "[2] Shi X, et al. Convolutional LSTM network: A machine learning approach for precipitation nowcasting. NeurIPS, 2015.",
        "[3] Reichstein M, et al. Deep learning and process understanding for data-driven Earth system science. Nature, 2019, 566: 195-204.",
        "[4] Ham Y G, Kim J H, Luo J J. Deep learning for multi-year ENSO forecasts. Nature, 2019, 573: 568-572.",
        "[5] Zippenfenig P. Open-Meteo.com Weather API. 2023. https://open-meteo.com/",
        "[6] Hersbach H, et al. The ERA5 global reanalysis. Q J R Meteorol Soc, 2020, 146: 1999-2049.",
        "[7] Bidlot J R. Ocean wave model output parameters. ECMWF, 2017.",
        "[8] WMO. Guide to Marine Meteorological Services. WMO-No. 471.",
        "[9] Cameron A C, Trivedi P K. Microeconometrics: Methods and Applications. Cambridge University Press, 2005. (interaction terms)",
        "[10] earth.nullschool.net. Global weather and ocean current visualization.",
    ]
    for item in refs:
        add_p(doc, item, first_line=False)


def write_en(doc, m):
    phy = m["physical"]
    std = m["standardized"]
    st = phy["ST-LSTM"]
    add_p(doc, "A Spatio-Temporal LSTM Framework for 7-Day Coastal Climate and Ocean-Current Prediction in the Dalian Nearshore Waters", size=16, first_line=False, bold=True, align="center")
    add_p(doc, "Abstract", size=14, first_line=False, bold=True, align="center")
    add_p(
        doc,
        (
            "Short-range marine weather services for coastal operations need skillful, multivariate forecasts of waves, winds, "
            "sea-surface temperature and ocean currents, together with an interpretable risk grade. We present a database-free "
            "pipeline that reads Open-Meteo archive and forecast endpoints (ERA5, wave and ocean-current products), builds "
            "physically motivated interaction features, and predicts a 7-day horizon with a spatio-temporal LSTM that concatenates "
            "five Dalian-nearshore grid points and applies temporal attention. earth.nullschool.net is used only as a visualization layer. "
            f"On a chronological test split, ST-LSTM and a center-only LSTM reach standardized RMSEs of "
            f"{fmt(std['ST-LSTM']['overall'])} and {fmt(std['LSTM']['overall'])}, both better than persistence "
            f"({fmt(std['Persistence']['overall'])}) and ridge ({fmt(std['Ridge']['overall'])}). "
            "Skill versus persistence is positive for wave height and current speed, but negative for SST, "
            "as expected from oceanic thermal inertia. Mixed-unit overall R² is discarded as a headline metric. "
            "A four-level risk score with extreme-event amplification converts the forecasts into operational advice. "
            "The study is data-driven post-processing, not a replacement for operational NWP."
        ),
        align="justify",
    )
    add_p(doc, "Keywords: marine meteorology; LSTM; spatio-temporal coupling; ocean currents; interaction terms; marine risk; Open-Meteo", first_line=False)
    add_heading(doc, "1. Introduction", 1)
    add_p(doc, "The Dalian nearshore sits at the junction of the Bohai and North Yellow Seas, where monsoon surges, cyclones and residual currents jointly control week-scale marine conditions. Statistical single-variable models miss these couplings. We therefore treat 7-day coastal climate and current prediction as a multivariate, multi-site sequence problem and implement a fully reproducible, file-cached experimental system.", align="justify")
    add_heading(doc, "2. Data and methods", 1)
    add_p(doc, "Five sea-preferring grid cells are queried hourly from Open-Meteo and aggregated to daily means. Interaction terms include wind–wave, wind–current, storm (pressure-drop × wind), thermal (air–sea gap × wind) and a fog proxy. The ST-LSTM encodes 21 daily steps and decodes 7 lead days for six targets. Baselines are persistence, multi-output ridge, and a center-only LSTM. Risk uses weighted normalized indicators and R′ = R(1+αE).", align="justify")
    add_heading(doc, "3. Results", 1)
    add_p(
        doc,
        (
            f"Standardized RMSE: ST-LSTM {fmt(std['ST-LSTM']['overall'])}, LSTM {fmt(std['LSTM']['overall'])}, "
            f"persistence {fmt(std['Persistence']['overall'])}. "
            f"Wave height RMSE = {fmt(st['by_target']['wave_height'])} m; "
            f"10 m wind = {fmt(st['by_target']['wind_speed_10m'])} m/s; "
            f"SST = {fmt(st['by_target']['sea_surface_temperature'])} °C (persistence still better); "
            f"current speed = {fmt(st['by_target']['ocean_current_velocity'])} km/h; "
            f"MSLP = {fmt(st['by_target']['pressure_msl'])} hPa. "
            "The two LSTM variants are close; both beat persistence on high-frequency marine variables."
        ),
        align="justify",
    )
    add_fig(doc, "fig_pred_vs_obs.png", "Figure 1. Lead-1 predictions versus observations on the test set.")
    add_fig(doc, "fig_horizon_rmse.png", "Figure 2. Standardized RMSE versus forecast lead.")
    add_fig(doc, "fig_target_rmse.png", "Figure 3. Physical RMSE by model and variable.")
    add_heading(doc, "4. Conclusions", 1)
    add_p(doc, "Interaction features and multi-site encoding improve 7-day marine forecasts for the Dalian nearshore under a no-database constraint. Limitations include coastal current accuracy of public models, daily averaging, and the lack of in-situ buoy verification. Transformer architectures, GIS overlays and additional seas are natural extensions.", align="justify")
    add_heading(doc, "References", 1)
    for item in [
        "Hochreiter S, Schmidhuber J. Neural Computation, 1997.",
        "Shi X, et al. NeurIPS, 2015.",
        "Reichstein M, et al. Nature, 2019.",
        "Ham Y G, et al. Nature, 2019.",
        "Hersbach H, et al. QJRMS, 2020.",
        "Zippenfenig P. Open-Meteo, 2023.",
    ]:
        add_p(doc, item, first_line=False)


def main():
    metrics = load_metrics()
    zh = Document()
    write_zh(zh, metrics)
    zh_path = ROOT / "paper" / "manuscript_zh.docx"
    zh.save(zh_path)

    en = Document()
    write_en(en, metrics)
    en_path = ROOT / "paper" / "manuscript_en.docx"
    en.save(en_path)
    print("wrote", zh_path)
    print("wrote", en_path)


if __name__ == "__main__":
    main()
