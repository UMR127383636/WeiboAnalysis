"""生成 TextCNN 模型训练与误差分析 Word 报告。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESDIR = PROJECT_ROOT / "model_train" / "results_textcnn_d"
ERR = RESDIR / "error_analysis"
FIG = RESDIR / "figures"
BASE = PROJECT_ROOT / "model_train" / "baseline_textcnn_d"
NEW_DATA = PROJECT_ROOT.parent / "新数据" / "最新过滤"
OUT = PROJECT_ROOT.parent / "中文微博六类情绪分类_TextCNN训练与误差分析报告.docx"
LABELS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
CN = {"angry": "愤怒", "fear": "恐惧", "happy": "开心", "neutral": "中性", "sad": "悲伤", "surprise": "惊讶"}
BLACK = (0, 0, 0)
GRAY = (0x59, 0x59, 0x59)


def set_run_font(run, size=10.5, bold=False, color=BLACK, east="宋体"):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = False
    run.font.color.rgb = RGBColor(*(color or BLACK))


def set_style_font(style, size, bold=False, color=BLACK, east="黑体"):
    style.font.name = "Times New Roman"
    style.element.rPr.rFonts.set(qn("w:eastAsia"), east)
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = False
    style.font.color.rgb = RGBColor(*(color or BLACK))


def shade_cell(cell, fill="E7E6E6"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_table(doc, headers, rows, col_widths=None, font_size=9):
    font_size = 9  # 统一表格字号
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, text in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shade_cell(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        set_run_font(p.add_run(str(text)), size=font_size, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = ""
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(str(text)) <= 14 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            set_run_font(p.add_run(str(text)), size=font_size)
    return table


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(8)
    set_run_font(p.add_run(text), size=9, color=GRAY)


def add_figure(doc, path, caption, width=5.8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def para(doc, text, size=10.5, bold=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(4)
    set_run_font(p.add_run(text), size=size, bold=bold)
    return p


def build() -> None:
    train_df = pd.read_csv(NEW_DATA / "smp_train.csv", encoding="utf-8-sig")
    val_df = pd.read_csv(NEW_DATA / "smp_val.csv", encoding="utf-8-sig")
    test_df = pd.read_csv(NEW_DATA / "smp_test.csv", encoding="utf-8-sig")
    pred42 = pd.read_csv(RESDIR / "pred_textcnn_d_s42_test.csv", encoding="utf-8-sig")
    eval42 = json.loads((RESDIR / "eval_textcnn_d_s42.json").read_text(encoding="utf-8"))
    metrics42 = json.loads((BASE / "s42" / "baseline_metrics.json").read_text(encoding="utf-8"))
    history42 = json.loads((BASE / "s42" / "baseline_history.json").read_text(encoding="utf-8"))
    summary = json.loads((ERR / "summary_textcnn_d_s42.json").read_text(encoding="utf-8"))
    per_class = pd.read_csv(ERR / "per_class_errors_textcnn_d_s42.csv", encoding="utf-8-sig").set_index("label")
    pairs = pd.read_csv(ERR / "top_confusions_textcnn_d_s42.csv", encoding="utf-8-sig")
    domain_err = pd.read_csv(ERR / "domain_errors_textcnn_d_s42.csv", encoding="utf-8-sig")
    length_err = pd.read_csv(ERR / "length_errors_textcnn_d_s42.csv", encoding="utf-8-sig")
    reliability = pd.read_csv(ERR / "reliability_textcnn_d_s42.csv", encoding="utf-8-sig")
    cmp_metrics = pd.read_csv(RESDIR / "textcnn_d_vs_bert_rdrop_指标.csv", encoding="utf-8-sig")
    cmp_eff = pd.read_csv(RESDIR / "textcnn_d_vs_bert_rdrop_效率对比.csv", encoding="utf-8-sig")

    test_m = test_df.merge(pred42[["id", "domain", "pred_label", "confidence"]], on=["id", "domain"])
    domain_recall = {}
    for dom in ("usual", "virus"):
        sub = test_m[test_m["domain"] == dom]
        domain_recall[dom] = {}
        for label in LABELS:
            mask_t = sub["label"] == label
            domain_recall[dom][label] = ((sub.loc[mask_t, "pred_label"] == label).sum() / max(mask_t.sum(), 1))

    doc = Document()
    for section in doc.sections:
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
    set_style_font(doc.styles["Normal"], 10.5, east="宋体")
    set_style_font(doc.styles["Title"], 18, bold=True, east="黑体")
    set_style_font(doc.styles["Heading 1"], 14, bold=True, east="黑体")
    set_style_font(doc.styles["Heading 2"], 12, bold=True, east="黑体")
    set_style_font(doc.styles["Heading 3"], 11, bold=True, east="黑体")
    for style_name, before, after in [("Heading 1", 12, 6), ("Heading 2", 8, 4), ("Heading 3", 6, 3)]:
        fmt = doc.styles[style_name].paragraph_format
        fmt.space_before = Pt(before)
        fmt.space_after = Pt(after)
        fmt.keep_with_next = True

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(6)
    title.paragraph_format.space_after = Pt(14)
    set_run_font(title.add_run("中文微博六类情绪分类 TextCNN 模型训练与误差分析报告"), size=18, bold=True, east="黑体")

    # 一、研究任务与数据
    doc.add_heading("一、研究任务与数据", level=1)
    doc.add_heading("1.1 研究任务与数据集", level=2)
    para(doc, "本研究使用 SMP2020-EWECT 中文微博情绪数据集，开展六类情绪分类的 TextCNN 对照实验。数据包含通用微博（usual）与疫情微博（virus）两个领域，标签共六类：愤怒（angry）、恐惧（fear）、开心（happy）、中性（neutral）、悲伤（sad）、惊讶（surprise）。")
    para(doc, "项目正式主模型为 BERT R-Drop（bert_rdrop10_s42）。本报告中的 TextCNN 仅作为模型对照基线，用于比较轻量词级卷积模型与大规模预训练模型在效果与效率上的差异。")
    para(doc, "TextCNN 使用 SMP2020-EWECT 的 tokens_textcnn_d 词序列作为输入。该列在常规停用词过滤的基础上进一步去除否定词与程度词（如“不、没、很、太”等），用于考察删词策略对词级模型的影响。训练、验证、测试集分别保持 34,038 / 3,858 / 8,000 条，标签与划分沿用官方口径。")

    doc.add_heading("1.2 数据集划分", level=2)
    rows = []
    for name, df, use in [
        ("训练集", train_df, "学习文本与情绪标签之间的关系"),
        ("验证集", val_df, "比较训练轮次并选择最佳权重"),
        ("测试集", test_df, "评估最终模型分类效果"),
    ]:
        vc = df["domain"].value_counts()
        rows.append([name, f"{int(vc.get('usual', 0)):,}", f"{int(vc.get('virus', 0)):,}", f"{len(df):,}", use])
    add_table(doc, ["数据集", "通用微博", "疫情微博", "合计", "主要用途"], rows)
    add_caption(doc, "表1  数据集划分及用途")

    doc.add_heading("1.3 文本表示与随机种子", level=2)
    para(doc, "模型输入为 tokens_textcnn_d 词序列。词表只由训练集拟合，共 30,576 个词（min_freq=2）；自由文本推理时使用配套的 data/dict/stopwords_textcnn_d.txt 进行过滤。为与项目主模型 BERT R-Drop（bert_rdrop10_s42）保持一致，主模型采用 seed=42；同时补充 seed=17 与 seed=73 的三种子实验，用于观察随机种子对结果的影响。")

    # 二、评价指标与模型选择标准
    doc.add_heading("二、评价指标与模型选择标准", level=1)
    para(doc, "本报告计算准确率（Accuracy）、Macro-Precision、Macro-Recall 与 Macro-F1；在主指标之外同时报告通用微博（usual）、疫情微博（virus）与整体（overall）三个口径的结果。由于六类情绪样本量不均衡（如 happy 远多于 fear、surprise），Macro-F1 对每一类等权平均，更适合衡量稀有类别的识别能力，因此作为主要比较指标。")
    para(doc, "模型选择沿用 TextCNN 原协议：每轮在验证集上计算整体与疫情子集的 Macro-F1，以疫情验证集 Macro-F1 保存最佳权重；最多训练 8 轮，若连续 3 轮未提升则提前停止。测试集只用于最终评估，不参与选模。")
    para(doc, "由于单次训练的随机初始化与数据打乱会带来波动，本报告同时给出 17、42、73 三个种子的结果，并以 seed=42 作为与 BERT R-Drop 对照的主模型。")

    # 三、模型结构
    doc.add_heading("三、TextCNN 模型结构", level=1)
    para(doc, "TextCNN（Kim，2014）通过多个不同宽度的卷积核提取局部 n-gram 特征，再经全局最大池化得到固定长度的句子表示。该结构参数量小、训练和推理速度快，适合作为中文微博短文本情绪分类的轻量基线。")
    para(doc, "本模型不加载预训练词向量，词嵌入层（128 维）随分类目标端到端训练。输入序列统一截断或补齐到 96 个词；卷积窗口为 2/3/4 个词，每种 100 个特征图；经 ReLU 与全局最大池化后得到 300 维向量，再经 Dropout(0.5) 与全连接层输出六类 logits，最后使用 Softmax 得到类别概率。")
    add_table(
        doc,
        ["层", "配置", "输出维度/说明"],
        [
            ["输入", "tokens_textcnn_d，最大长度 96", "[batch, 96]"],
            ["词嵌入", "词表 30,576（只由训练集拟合），embed_dim=128", "[batch, 96, 128]"],
            ["卷积", "窗口 2/3/4，各 100 个特征图，ReLU", "[batch, 100, L-w+1]"],
            ["全局最大池化", "按时间维取最大值并拼接", "[batch, 300]"],
            ["Dropout + 全连接", "Dropout 0.5，FC 300→6", "[batch, 6]"],
        ],
    )
    add_caption(doc, "表2  TextCNN 结构配置")
    para(doc, "可训练参数量为 4,031,034，其中绝大部分来自 30,576×128 的词嵌入矩阵。损失函数为带标签平滑（label_smoothing=0.1）的交叉熵，使用 Adam 优化器（lr=2×10⁻³，weight_decay=1×10⁻⁴），batch_size=64。")

    # 四、训练配置与结果
    doc.add_heading("四、TextCNN 模型训练与优化", level=1)
    doc.add_heading("4.1 训练配置", level=2)
    add_table(
        doc,
        ["参数", "设置", "说明"],
        [
            ["文本列", "tokens_textcnn_d", "过滤常规停用词及否定/程度词"],
            ["max_len", "96", "覆盖绝大多数训练样本（p99≈49 词）"],
            ["vocab", "min_freq=2，max=50,000，实际 30,576", "只用训练集拟合"],
            ["embed_dim / num_filters", "128 / 100", "卷积核 2、3、4"],
            ["dropout", "0.5", "池化后、全连接前"],
            ["lr / batch_size", "2×10⁻³ / 64", "Adam，weight_decay=1×10⁻⁴"],
            ["label_smoothing", "0.1", "缓解过度自信"],
            ["epochs / patience", "最多 8 轮 / 3", "按疫情验证集 Macro-F1 早停选模"],
            ["seed", "42（17、73 补充实验）", "主模型 42，与 BERT R-Drop 一致"],
        ],
    )
    add_caption(doc, "表3  TextCNN 训练配置")

    doc.add_heading("4.2 训练过程与验证集表现（seed 42）", level=2)
    para(doc, "seed=42 实际训练 8 轮，最佳轮次为第 6 轮（按疫情验证集 Macro-F1 选出）。第 6 轮之后训练集准确率继续升至 0.8304，但验证集 Loss 由 0.9881 升至 1.0206、验证 Macro-F1 回落，出现过拟合迹象，因此保存第 6 轮权重。")
    rows = []
    for e in history42:
        flag = "（最佳）" if e["epoch"] == 6 else ""
        rows.append([
            f"{e['epoch']}{flag}",
            f"{e['train_loss']:.4f}",
            f"{e['train_acc']:.4f}",
            f"{e['val_loss']:.4f}",
            f"{e['val_acc']:.4f}",
            f"{e['val_macro_f1']:.4f}",
            f"{e['val_virus_macro_f1']:.4f}",
        ])
    add_table(doc, ["轮次", "训练 Loss", "训练 Acc", "验证 Loss", "验证 Acc", "验证 Macro-F1", "疫情验证 Macro-F1"], rows, [0.8, 0.85, 0.8, 0.85, 0.8, 1.0, 1.1], font_size=8.5)
    add_caption(doc, "表4  seed=42 逐轮训练与验证记录")
    add_figure(doc, FIG / "training_curve_textcnn_d_s42.png", "图4-1  TextCNN（seed 42）训练曲线与验证指标变化", width=6.0)

    doc.add_heading("4.3 三种子结果与稳定性", level=2)
    rows = []
    seed_data = {}
    for seed in (17, 42, 73):
        bm = json.loads((BASE / f"s{seed}" / "baseline_metrics.json").read_text(encoding="utf-8"))
        ev = json.loads((RESDIR / f"eval_textcnn_d_s{seed}.json").read_text(encoding="utf-8"))
        seed_data[seed] = (bm, ev)
        tm = ev["test_metrics"]
        rows.append([
            str(seed),
            str(bm["best_epoch"]),
            f"{bm['val_overall']['macro_f1']:.4f}",
            f"{bm['val_virus']['macro_f1']:.4f}",
            f"{tm['overall']['accuracy']:.4f}",
            f"{tm['overall']['macro_f1']:.4f}",
            f"{tm['usual']['macro_f1']:.4f}",
            f"{tm['virus']['macro_f1']:.4f}",
            f"{bm['train_time_sec']:.1f} s",
        ])
    add_table(doc, ["种子", "最佳轮次", "验证 Macro-F1", "疫情验证 F1", "测试 Acc", "测试 Macro-F1", "usual F1", "virus F1", "训练耗时"], rows, font_size=8.2)
    add_caption(doc, "表5  三种子 TextCNN 训练与测试结果")
    sum_test = pd.read_csv(RESDIR / "textcnn_d_三种子汇总_test.csv", encoding="utf-8-sig")
    overall_row = sum_test[sum_test["范围"] == "overall"].iloc[0]
    para(doc, f"三个种子的测试集 Macro-F1 均值为 {overall_row['均值']:.4f}，标准差 {overall_row['标准差']:.4f}，种子间波动很小（约 0.2~0.6 个百分点）。主模型取 seed=42，与 BERT R-Drop 保持一致。")

    doc.add_heading("4.4 与 BERT R-Drop 的对比", level=2)
    overall = {r["model"]: r for _, r in cmp_metrics[cmp_metrics["scope"] == "overall"].iterrows()}
    usual = {r["model"]: r for _, r in cmp_metrics[cmp_metrics["scope"] == "usual"].iterrows()}
    virus = {r["model"]: r for _, r in cmp_metrics[cmp_metrics["scope"] == "virus"].iterrows()}
    bert = overall["bert_rdrop10_s42"]
    tc = overall["textcnn_d_s42"]
    add_table(
        doc,
        ["模型", "数据/文本列", "seed", "测试 Acc", "测试 Macro-F1", "usual F1", "virus F1"],
        [
            ["BERT R-Drop（正式主模型）", "content / BERT tokenizer", "42", f"{bert['accuracy']:.4f}", f"{bert['macro_f1']:.4f}", f"{usual['bert_rdrop10_s42']['macro_f1']:.4f}", f"{virus['bert_rdrop10_s42']['macro_f1']:.4f}"],
            ["TextCNN（本报告模型）", "tokens_textcnn_d", "42", f"{tc['accuracy']:.4f}", f"{tc['macro_f1']:.4f}", f"{usual['textcnn_d_s42']['macro_f1']:.4f}", f"{virus['textcnn_d_s42']['macro_f1']:.4f}"],
        ],
        [1.5, 1.6, 0.5, 0.8, 0.9, 0.7, 0.7],
        font_size=8.3,
    )
    add_caption(doc, "表6  TextCNN 与 BERT R-Drop 测试集表现对比")
    para(doc, "与正式主模型 BERT R-Drop 相比，TextCNN 整体 Macro-F1 低约 12.5 个百分点（0.6030 vs 0.7284），符合轻量词级模型缺少上下文建模能力的预期；其优势在于参数量约 400 万（BERT 的 1/25）且 CPU 推理约 0.17 ms/条（BERT 约 45.9 ms/条）。")
    eff_tc = cmp_eff[cmp_eff["model"] == "textcnn_d_s42"].iloc[0]
    eff_bert = cmp_eff[cmp_eff["model"] == "bert_rdrop10_s42"].iloc[0]
    add_table(
        doc,
        ["模型", "参数量", "训练耗时", "推理速度", "测试 Acc", "测试 Macro-F1", "设备"],
        [
            ["TextCNN s42", f"{int(eff_tc['params']):,}", f"{eff_tc['train_time_sec']} s", f"{eff_tc['infer_ms_per_sample']:.3f} ms/条", f"{eff_tc['test_accuracy']:.4f}", f"{eff_tc['test_macro_f1']:.4f}", "CPU (8 threads)"],
            ["BERT R-Drop s42", f"{int(eff_bert['params']):,}", "未记录", f"{eff_bert['infer_ms_per_sample']:.2f} ms/条", f"{eff_bert['test_accuracy']:.4f}", f"{eff_bert['test_macro_f1']:.4f}", "CPU（仓库清单）"],
        ],
        [1.2, 0.9, 0.8, 0.9, 0.75, 0.85, 0.95],
        font_size=8.3,
    )
    add_caption(doc, "表7  性能与效率对比（推理计时口径不完全相同，仅看量级）")

    # 五、测试结果
    doc.add_heading("五、最终模型测试结果（seed 42）", level=1)
    doc.add_heading("5.1 整体与分领域测试指标", level=2)
    rows = []
    for scope, cn in [("overall", "全部测试集"), ("usual", "通用微博"), ("virus", "疫情微博")]:
        m = eval42["test_metrics"][scope]
        rows.append([cn, f"{m['n']:,}", f"{m['accuracy']:.4f}", f"{m['macro_precision']:.4f}", f"{m['macro_recall']:.4f}", f"{m['macro_f1']:.4f}"])
    add_table(doc, ["评价范围", "样本数量", "Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"], rows, [1.0, 0.9, 0.9, 1.1, 1.0, 0.9])
    add_caption(doc, "表8  最终 TextCNN（seed 42）测试集表现")
    para(doc, "疫情微博（virus）的 Accuracy（0.7220）高于通用微博（usual，0.6444），但 Macro-F1 反而更低（0.5616 vs 0.6046）。这是因为疫情微博中 happy 占比高且易识别，而 surprise、fear 等稀有类别召回率偏低，宏平均被稀有类拉低。")

    doc.add_heading("5.2 六类情绪分类表现", level=2)
    train_counts = train_df["label"].value_counts()
    rows = []
    for label in LABELS:
        r = per_class.loc[label]
        rows.append([
            f"{label}（{CN[label]}）",
            f"{int(train_counts.get(label, 0)):,}",
            f"{int(r['support']):,}",
            f"{int(r['errors']):,}",
            f"{r['error_rate']:.2%}",
            f"{r['precision']:.3f}",
            f"{r['recall']:.3f}",
            f"{r['f1']:.3f}",
        ])
    add_table(doc, ["类别", "训练样本", "测试样本", "误判数", "错误率", "Precision", "Recall", "F1"], rows, [1.1, 0.75, 0.7, 0.65, 0.7, 0.75, 0.65, 0.6], font_size=8.5)
    add_caption(doc, "表9  六类情绪训练样本量与测试集分类结果")

    # 六、误差分析
    doc.add_heading("六、最终模型误差分析", level=1)
    para(doc, f"seed=42 模型在 8,000 条测试样本上正确 {8000 - summary['errors']:,} 条、错误 {summary['errors']:,} 条，错误率 {summary['error_rate']:.2%}，准确率 {summary['accuracy']:.4f}。以下从类别混淆、领域差异、文本长度、置信度可靠性和典型误判样例五个角度展开。")

    doc.add_heading("6.1 分类错误与情绪混淆", level=2)
    para(doc, "按类别看，错误率最高的是 surprise（67.42%，298/442）和 sad（54.24%，607/1119）；错误率最低的是 happy（20.76%）。surprise 的 F1 仅 0.393，说明模型几乎无法稳定识别“惊讶”这种依赖语境与语气词的类别；sad 则经常被误判为 angry 或 happy。")
    add_figure(doc, FIG / "error_analysis_textcnn_d_s42_confusion.png", "图6-1  TextCNN（seed 42）测试集归一化混淆矩阵（行=真实类别）", width=5.3)
    rows = [
        [f"{r['true_label']} → {r['pred_label']}", f"{int(r['count'])}", f"{r['share_of_true']:.2%}"]
        for _, r in pairs.head(10).iterrows()
    ]
    add_table(doc, ["真实 → 预测", "条数", "占该类比例"], rows, [1.6, 0.8, 1.0])
    add_caption(doc, "表10  Top 10 混淆对")
    add_figure(doc, FIG / "error_analysis_textcnn_d_s42_top_confusions.png", "图6-2  误判条数最多的 Top 10 混淆对", width=5.5)
    top = pairs.iloc[0]
    para(doc, f"数量最多的混淆方向是 happy → neutral（{int(top['count'])} 条，占 happy 的 {top['share_of_true']:.2%}），紧随其后的是 sad → angry（220 条）与 sad → happy（207 条）。整体来看，错误集中在语义相近或情绪强度边界模糊的类别之间：中性事实陈述与含蓄的开心容易混淆，悲伤与愤怒都带有强烈负面表达。TextCNN 基于局部 n-gram 的最大池化会放大“烦死了”“想哭”这类局部情绪词的作用，却难以利用整句上下文和转折关系。")

    doc.add_heading("6.2 不同领域的分类差异", level=2)
    rows = []
    for label in LABELS:
        rows.append([f"{label}（{CN[label]}）", f"{domain_recall['usual'][label]:.3f}", f"{domain_recall['virus'][label]:.3f}"])
    add_table(doc, ["类别", "usual Recall", "virus Recall"], rows, [1.4, 1.1, 1.1])
    add_caption(doc, "表11  通用微博与疫情微博的各类别召回率")
    dmap = {r["domain"]: r for _, r in domain_err.iterrows()}
    para(doc, f"分领域看，usual 错误率 {dmap['usual']['error_rate']:.2%}（{int(dmap['usual']['errors'])}/{int(dmap['usual']['n'])}），virus 错误率 {dmap['virus']['error_rate']:.2%}（{int(dmap['virus']['errors'])}/{int(dmap['virus']['n'])}）。usual 的 fear 召回率较高（0.705），而 virus 的 fear 与 surprise 召回率明显更低（0.437、0.235）；相反 virus 的 happy 召回率较高（0.881）。疫情领域话题集中、积极/加油类表达占比大，使多数类 happy 较易识别，但少数类情绪更容易被淹没。")

    doc.add_heading("6.3 文本长度与错误", level=2)
    rows = []
    for _, r in length_err.dropna(subset=["error_rate"]).iterrows():
        rows.append([str(r["length_bin"]), f"{int(r['n']):,}", f"{int(r['errors']):,}", f"{r['error_rate']:.2%}", f"{r['mean_confidence']:.3f}"])
    add_table(doc, ["长度（词）", "样本数", "错误数", "错误率", "平均置信度"], rows, [1.0, 0.8, 0.8, 0.8, 1.0])
    add_caption(doc, "表12  文本长度与错误率（按 tokens_textcnn_d 词数分箱）")
    add_figure(doc, FIG / "error_analysis_textcnn_d_s42_length.png", "图6-3  错误率随文本长度变化", width=5.4)
    para(doc, "样本以短文本为主：0-10 词占 4,366 条（54.6%），11-20 词占 2,271 条。错误率最高的是 46-60 词区间（43.08%），但该区间只有 65 条样本；61-96 词区间错误率反而最低（25.00%，仅 28 条）。整体上长度与错误率没有单调关系，短文本（0-10 词）错误率 34.06% 略高于中短文本（11-20 词 29.72%），说明极短微博上下文不足仍然是误判来源之一；长文本区间样本量太小，不宜过度解读。")

    doc.add_heading("6.4 置信度与可靠性", level=2)
    correct_conf = test_m.loc[test_m["pred_label"] == test_m["label"], "confidence"]
    error_conf = test_m.loc[test_m["pred_label"] != test_m["label"], "confidence"]
    high_conf_err = int(((test_m["pred_label"] != test_m["label"]) & (test_m["confidence"] >= 0.9)).sum())
    para(doc, f"正确样本平均置信度为 {correct_conf.mean():.3f}，错误样本平均置信度为 {error_conf.mean():.3f}；置信度 ≥0.9 但仍判错的样本有 {high_conf_err} 条，占全部错误的 {high_conf_err / max(summary['errors'], 1):.2%}。期望校准误差 ECE={summary['ece']:.3f}，说明整体置信度与实际准确率的平均偏差较小，但仍有少量高置信度误判，不能仅凭置信度阈值决定是否跳过人工复核。")
    rows = []
    for _, r in reliability.iterrows():
        rows.append([str(r["label"]), f"{int(r['n'])}", f"{r['accuracy']:.3f}", f"{r['mean_confidence']:.3f}", f"{r['gap']:.3f}"])
    add_table(doc, ["置信度区间", "样本数", "实际准确率", "平均置信度", "偏差"], rows, [1.1, 0.8, 0.95, 0.95, 0.7])
    add_caption(doc, "表13  置信度分箱可靠性检查")
    add_figure(doc, FIG / "error_analysis_textcnn_d_s42_reliability.png", "图6-4  TextCNN（seed 42）可靠性图", width=4.4)
    add_figure(doc, FIG / "error_analysis_textcnn_d_s42_confidence.png", "图6-5  正确与错误样本的置信度分布", width=5.4)

    doc.add_heading("6.5 典型误判样例分析", level=2)
    mis = pd.read_csv(ERR / "misclassified_textcnn_d_s42.csv", encoding="utf-8-sig")
    examples = [
        (1808, "virus", "sad", "angry", "“烦死了”重复出现，强烈负面情绪表达；模型偏向愤怒，反映悲伤与愤怒在暴躁抱怨语境下边界模糊。"),
        (2276, "usual", "happy", "neutral", "陈述地区经济成就，无显式积极情绪词，但人工标注为自豪/开心；词级模型缺乏世界知识，倾向判为中性。"),
        (2261, "usual", "angry", "sad", "“想哭”是悲伤线索，整句在抱怨上班；真实标签为愤怒，模型被单个情绪词“想哭”主导。"),
        (261, "virus", "neutral", "happy", "含大量表情符号与“好好玩、不错”等积极词，但标签为中性（活动通知类）；表情与积极词导致高置信度误判。"),
        (125, "virus", "fear", "sad", "“完了……沦陷了”同时含恐惧与悲伤线索，真实标签为恐惧，模型判为悲伤，属于近义负面情绪混淆。"),
        (696, "usual", "surprise", "angry", "“炸啦、屎了？”是猎奇惊讶语境，但“炸”等词与愤怒表达重叠；D 列删除语气/程度词后惊讶线索进一步减少。"),
    ]
    rows = []
    for cid, dom, t, p, note in examples:
        sub = mis[(mis["id"] == cid) & (mis["true_label"] == t) & (mis["pred_label"] == p)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        text = str(r["text"]).replace("\n", " ")
        if len(text) > 42:
            text = text[:42] + "…"
        rows.append([str(cid), f"{dom}/{t}→{p}", f"{r['confidence']:.3f}", text, note])
    add_table(doc, ["id", "领域/真实→预测", "置信度", "微博正文（截断）", "简要分析"], rows, [0.45, 1.25, 0.5, 1.7, 2.2], font_size=8)
    add_caption(doc, "表14  典型误判样例（来自测试集）")
    para(doc, "上述样例表明，误判并非随机分布：一部分来自标签本身的主观边界（如“烦死了”算愤怒还是悲伤、陈述成就算不算开心），另一部分来自模型对局部情绪词的过度依赖和对转折/反问语境的缺失。特别需要指出，tokens_textcnn_d 过滤掉了否定词与程度词（如“不、没、很、太”），虽然降低了噪声，也会削弱“不能吗”这类反问及程度修饰所携带的情绪线索。")

    doc.add_heading("6.6 误差分析总结", level=2)
    for text in [
        f"主要短板集中在稀有类：surprise 错误率 {summary['worst_class_error_rate']:.2%}、F1 0.393；sad 错误率 54.24%、F1 0.500。happy 识别最好（错误率 20.76%，F1 0.778）。",
        "最需要关注的混淆方向是 happy → neutral（229 条）、sad → angry（220 条）、sad → happy（207 条），说明情绪强度与标签边界是核心难点。",
        f"领域差异明显：usual 错误率 {dmap['usual']['error_rate']:.2%} 高于 virus 的 {dmap['virus']['error_rate']:.2%}，但 virus 的 Macro-F1 更低，主要受 fear/surprise 稀有类低召回拖累。",
        "文本长度影响非单调：0-10 词短文本占多数且错误率 34.06%，46-60 词区间错误率最高但样本仅 65 条，需谨慎解读。",
        f"置信度具有一定区分力（正确样本平均 {correct_conf.mean():.3f}，错误样本平均 {error_conf.mean():.3f}，ECE={summary['ece']:.3f}），但仍有 {high_conf_err} 条高置信度错误，建议人工复核按类别与场景分层设置阈值。",
        "从方法角度，TextCNN 作为词级轻量基线难以处理反讽、转折、表情与上下文依赖；正式分析仍应以 BERT R-Drop 为主模型，TextCNN 结果用于效率对比与误差对照。",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        set_run_font(p.add_run(text), size=10.5)

    # 七、结论与使用说明
    doc.add_heading("七、结论与使用说明", level=1)
    para(doc, "本报告完成了 TextCNN 三种子训练与测试集误差分析。主模型 seed=42 测试集 Accuracy 0.6735、Macro-F1 0.6030；作为对照模型，其性能低于正式主模型 BERT R-Drop（Macro-F1 0.7284），但训练与推理成本低，适合作为对照基线与轻量备选。")
    para(doc, "使用说明与文件位置：")
    for text in [
        "主模型权重：model_train/baseline_textcnn_d/s42/save_model/baseline_best.pth（词表与配置在同一目录）；s17/、s73/ 为三种子补充实验。",
        "输出文件：model_train/results_textcnn_d/（pred_textcnn_d_s42_test.csv、eval_textcnn_d_s42.json、weibocov_pred_textcnn_d_s42.csv 以及测试指标/分类别/混淆矩阵/三种子汇总）。",
        "统一推理接口：model_train/model_infer_api.py 默认模型为 bert；TextCNN 对照使用 model_name=\"textcnn\"（指向本次新模型）或显式传入 checkpoint。",
        "模型输入：TextCNN 读取 tokens_textcnn_d 词序列；配套停用词表为 data/dict/stopwords_textcnn_d.txt。",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        set_run_font(p.add_run(text), size=10.5)

    doc.add_heading("参考文献", level=1)
    refs = [
        "[1] Kim Y. Convolutional Neural Networks for Sentence Classification[C]. EMNLP, 2014.",
        "[2] Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding[C]. NAACL, 2019.",
        "[3] Cui Y, Jia M, Lin T Y, et al. Class-Balanced Loss Based on Effective Number of Samples[C]. CVPR, 2019.",
        "[4] Dodge J, Ilharco G, Schwartz R, et al. Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping[R]. arXiv:2002.06305, 2020.",
        "[5] 小组. EmoPulse 最终整合说明与 TextCNN 四组删词实验文档. 内部资料, 2026.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(0)
        set_run_font(p.add_run(ref), size=9.5)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"报告已生成：{OUT}")


if __name__ == "__main__":
    sys.exit(build())
