"""生成 TextCNN 与 BERT R-Drop 对比报告（Word）。"""
from __future__ import annotations

import json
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
SENS = RESDIR / "sensitivity"
FIG = SENS / "figures"
OUT = PROJECT_ROOT.parent / "中文微博六类情绪分类_TextCNN与BERT对比报告.docx"
LABELS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
CN = {"angry": "愤怒", "fear": "恐惧", "happy": "开心", "neutral": "中性", "sad": "悲伤", "surprise": "惊讶"}
BLACK = (0, 0, 0)
GRAY = (0x59, 0x59, 0x59)


def set_run_font(run, size=10.5, bold=False, color=BLACK, east="黑体"):
    # 参考 TextCNN 报告：统一使用黑体，所有文字不加粗
    run.font.name = "黑体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    run._element.rPr.rFonts.set(qn("w:ascii"), "黑体")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "黑体")
    run.font.size = Pt(size)
    run.bold = False
    run.italic = False
    run.font.color.rgb = RGBColor(*(color or BLACK))


def set_style_font(style, size, bold=False, color=BLACK, east="黑体"):
    style.font.name = "黑体"
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    style.element.rPr.rFonts.set(qn("w:ascii"), "黑体")
    style.element.rPr.rFonts.set(qn("w:hAnsi"), "黑体")
    style.font.size = Pt(size)
    style.font.bold = False
    style.font.italic = False
    style.font.color.rgb = RGBColor(*(color or BLACK))


def shade_cell(cell, fill="E7E6E6"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_table(doc, headers, rows):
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
        set_run_font(p.add_run(str(text)), size=9, bold=False)
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = ""
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            set_run_font(p.add_run(str(text)), size=9)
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


def para(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(4)
    set_run_font(p.add_run(text), size=10.5)


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.3
    set_run_font(p.add_run(text), size=10.5)


def build() -> None:
    metrics = pd.read_csv(SENS / "test_metrics_compare.csv", encoding="utf-8-sig")
    per_class = pd.read_csv(SENS / "test_per_class_compare.csv", encoding="utf-8-sig").set_index("label")
    overlap = json.loads((SENS / "test_error_overlap_summary.json").read_text(encoding="utf-8"))
    overlap_class = pd.read_csv(SENS / "test_error_overlap_by_class.csv", encoding="utf-8-sig").set_index("true_label")
    sens = json.loads((SENS / "weibocov_sensitivity_summary.json").read_text(encoding="utf-8"))
    div_weeks = pd.read_csv(SENS / "weibocov_divergent_weeks.csv", encoding="utf-8-sig")
    transition = pd.read_csv(SENS / "weibocov_label_transition.csv", encoding="utf-8-sig", index_col=0)
    eff = pd.read_csv(RESDIR / "textcnn_d_vs_bert_rdrop_效率对比.csv", encoding="utf-8-sig").set_index("model")
    hard = pd.read_csv(SENS / "hard_cases_both_wrong.csv", encoding="utf-8-sig")

    doc = Document()
    for section in doc.sections:
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
    set_style_font(doc.styles["Normal"], 10.5, east="黑体")
    for style_name, size in [("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)]:
        set_style_font(doc.styles[style_name], size, bold=True, east="黑体")
        fmt = doc.styles[style_name].paragraph_format
        fmt.space_before = Pt(12 if style_name == "Heading 1" else 8)
        fmt.space_after = Pt(6 if style_name == "Heading 1" else 4)
        fmt.keep_with_next = True

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(6)
    title.paragraph_format.space_after = Pt(14)
    set_run_font(
        title.add_run("中文微博六类情绪分类 TextCNN 与 BERT R-Drop 对比报告"),
        size=18,
        bold=True,
        east="黑体",
    )

    # ---------------- 一 ----------------
    doc.add_heading("一、对比目的与评估口径", level=1)
    doc.add_heading("1.1 对比定位", level=2)
    para(doc, "本报告对比两类模型在中文微博六类情绪分类任务上的表现：BERT R-Drop（bert_rdrop10_s42）作为项目正式主模型，TextCNN 作为轻量词级卷积基线。对比从三个层面展开：测试集分类性能与效率、两模型的误差结构及交集、以及两模型在 12,000 条 Weibo-COV 微博上对下游舆情分析结论的影响（敏感性分析）。")
    para(doc, "两类模型使用相同的训练、验证、测试划分与标签映射，但输入文本表示不同：TextCNN 使用分词后的 tokens_textcnn_d 词序列，BERT 使用正文 content 并由 BERT tokenizer 编码。两者主模型均使用 seed=42。")

    doc.add_heading("1.2 数据集划分", level=2)
    add_table(
        doc,
        ["数据集", "通用微博", "疫情微博", "合计", "主要用途"],
        [
            ["训练集", "26,582", "7,456", "34,038", "学习文本与情绪标签之间的关系"],
            ["验证集", "1,981", "1,877", "3,858", "比较配置、选择最佳权重"],
            ["测试集", "5,000", "3,000", "8,000", "评估最终分类效果"],
        ],
    )
    add_caption(doc, "表1  数据集划分及用途")

    doc.add_heading("1.3 评价指标与统一口径", level=2)
    para(doc, "分类性能采用 Accuracy、Macro-Precision、Macro-Recall 与 Macro-F1，并分别在整体（overall，8,000 条）、通用微博（usual，5,000 条）与疫情微博（virus，3,000 条）上报告。六类情绪样本量不均衡，Macro-F1 对各类等权平均，是主要比较指标。两模型测试预测文件遵循同一列结构（id、domain、content、true_label、pred_label、confidence、prob_*），确保可以逐条对齐比较。")

    # ---------------- 二 ----------------
    doc.add_heading("二、模型结构与训练配置对比", level=1)
    para(doc, "TextCNN 结构轻量、从零训练，依赖局部 n-gram 特征与最大池化；BERT R-Drop 使用 bert-base-chinese 预训练权重微调，并在训练中约束同一样本两次随机 Dropout 预测的一致性。两者参数规模、输入表示和训练成本差异显著。")
    add_table(
        doc,
        ["维度", "TextCNN（轻量基线）", "BERT R-Drop（正式主模型）"],
        [
            ["模型类型", "词级卷积网络，从零训练", "BERT-base-Chinese 微调 + R-Drop"],
            ["输入表示", "tokens_textcnn_d 词序列", "content 正文 + BERT WordPiece tokenizer"],
            ["最大长度", "96 词", "128 token"],
            ["核心结构", "Embedding 128 → Conv 2/3/4×100 → ReLU → 全局最大池化 → Dropout 0.5 → FC 6", "12 层 Transformer（768 维，12 头）+ 六分类层"],
            ["参数量", "4,031,034", "102,272,262"],
            ["正则化/损失", "交叉熵 + label smoothing 0.1，weight decay 1e-4", "交叉熵 + R-Drop（α=1.0），weight decay 0.01"],
            ["优化器 / 学习率", "Adam，2×10⁻³", "AdamW，1×10⁻⁵，warmup 10%"],
            ["Batch / 轮数", "64 / 最多 8 轮，早停 patience=3", "8 × 梯度累积 4 / 3 轮"],
            ["训练设备 / 耗时", "CPU（8 线程）/ 403.2 秒", "GPU（fp16）/ 仓库未记录耗时"],
            ["随机种子", "42", "42"],
            ["选模依据", "疫情验证集 Macro-F1", "验证集 Mean F1"],
        ],
    )
    add_caption(doc, "表2  TextCNN 与 BERT R-Drop 模型及训练配置对比")

    # ---------------- 三 ----------------
    doc.add_heading("三、测试集性能对比", level=1)
    doc.add_heading("3.1 整体与分领域指标", level=2)
    rows = []
    for scope, cn_name in [("overall", "整体"), ("usual", "通用微博"), ("virus", "疫情微博")]:
        for model_name, display in [("bert_rdrop10_s42", "BERT R-Drop"), ("textcnn_d_s42", "TextCNN")]:
            r = metrics[(metrics["scope"] == scope) & (metrics["model"] == model_name)].iloc[0]
            rows.append(
                [
                    cn_name,
                    display,
                    f"{int(r['n']):,}",
                    f"{r['accuracy']:.4f}",
                    f"{r['macro_precision']:.4f}",
                    f"{r['macro_recall']:.4f}",
                    f"{r['macro_f1']:.4f}",
                ]
            )
    add_table(doc, ["评价范围", "模型", "样本数", "Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"], rows)
    add_caption(doc, "表3  测试集整体与分领域性能对比")

    def m(scope, model, col):
        return float(metrics[(metrics["scope"] == scope) & (metrics["model"] == model)][col].iloc[0])

    d_overall_f1 = (m("overall", "bert_rdrop10_s42", "macro_f1") - m("overall", "textcnn_d_s42", "macro_f1")) * 100
    d_overall_acc = (m("overall", "bert_rdrop10_s42", "accuracy") - m("overall", "textcnn_d_s42", "accuracy")) * 100
    d_usual = (m("usual", "bert_rdrop10_s42", "macro_f1") - m("usual", "textcnn_d_s42", "macro_f1")) * 100
    d_virus = (m("virus", "bert_rdrop10_s42", "macro_f1") - m("virus", "textcnn_d_s42", "macro_f1")) * 100
    para(
        doc,
        f"BERT R-Drop 在整体、通用与疫情三个口径上均优于 TextCNN：整体 Accuracy 高 {d_overall_acc:.2f} 个百分点，Macro-F1 高 {d_overall_f1:.2f} 个百分点；分领域 Macro-F1 分别高 {d_usual:.2f}（usual）与 {d_virus:.2f}（virus）个百分点。两者在疫情域的 Macro-F1 都低于通用域，说明疫情域稀有类情绪识别更难。",
    )

    doc.add_heading("3.2 分类别表现", level=2)
    rows = []
    for label in LABELS:
        r = per_class.loc[label]
        rows.append(
            [
                f"{label}（{CN[label]}）",
                f"{int(r['support']):,}",
                f"{r['bert_precision']:.3f}",
                f"{r['bert_recall']:.3f}",
                f"{r['bert_f1']:.3f}",
                f"{r['textcnn_precision']:.3f}",
                f"{r['textcnn_recall']:.3f}",
                f"{r['textcnn_f1']:.3f}",
                f"{r['delta_f1_bert_minus_textcnn'] * 100:+.2f}",
            ]
        )
    add_table(
        doc,
        ["类别", "支持数", "BERT P", "BERT R", "BERT F1", "TextCNN P", "TextCNN R", "TextCNN F1", "ΔF1（百分点）"],
        rows,
    )
    add_caption(doc, "表4  六类情绪测试集分类表现对比")
    add_figure(doc, FIG / "per_class_f1_compare.png", "图3-1  BERT R-Drop 与 TextCNN 分类别测试集 F1 对比", width=5.8)
    best_delta = per_class["delta_f1_bert_minus_textcnn"].idxmax()
    worst_delta = per_class["delta_f1_bert_minus_textcnn"].idxmin()
    para(
        doc,
        f"BERT 在全部六个类别上均优于 TextCNN。差距最大的是 {best_delta}（{CN[best_delta]}，F1 提升 {per_class.loc[best_delta, 'delta_f1_bert_minus_textcnn'] * 100:.2f} 个百分点），其次是 sad（+18.79）与 neutral（+11.43）；差距最小的是 {worst_delta}（{CN[worst_delta]}，+{per_class.loc[worst_delta, 'delta_f1_bert_minus_textcnn'] * 100:.2f} 个百分点）。两模型最弱的类别都是 surprise（F1 分别为 0.598 与 0.393），说明惊讶是任务本身的难点；但 BERT 的上下文建模把该类的识别能力明显抬高。",
    )

    doc.add_heading("3.3 性能与效率对比", level=2)
    b_eff = eff.loc["bert_rdrop10_s42"]
    t_eff = eff.loc["textcnn_d_s42"]
    add_table(
        doc,
        ["模型", "参数量", "训练耗时", "推理速度（ms/条）", "吞吐量（条/秒）", "测试 Acc", "测试 Macro-F1", "设备"],
        [
            [
                "BERT R-Drop",
                f"{int(b_eff['params']):,}",
                "未记录",
                f"{b_eff['infer_ms_per_sample']:.2f}",
                f"{b_eff['throughput_per_sec']:.2f}",
                f"{b_eff['test_accuracy']:.4f}",
                f"{b_eff['test_macro_f1']:.4f}",
                "CPU",
            ],
            [
                "TextCNN",
                f"{int(t_eff['params']):,}",
                f"{t_eff['train_time_sec']} 秒",
                f"{t_eff['infer_ms_per_sample']:.3f}",
                f"{t_eff['throughput_per_sec']:.2f}",
                f"{t_eff['test_accuracy']:.4f}",
                f"{t_eff['test_macro_f1']:.4f}",
                "CPU（8 线程）",
            ],
        ],
    )
    add_caption(doc, "表5  性能与效率对比（推理计时环境与口径不完全相同，倍数仅作量级参考）")
    param_ratio = b_eff["params"] / t_eff["params"]
    speed_ratio = b_eff["infer_ms_per_sample"] / t_eff["infer_ms_per_sample"]
    tc_12k = t_eff["infer_ms_per_sample"] * 12000 / 1000
    bert_12k = b_eff["infer_ms_per_sample"] * 12000 / 1000
    para(
        doc,
        f"BERT R-Drop 参数量约为 TextCNN 的 {param_ratio:.1f} 倍，单条推理耗时约为其 {speed_ratio:.0f} 倍；按单条推理速度折算，12,000 条微博 TextCNN 约需 {tc_12k:.1f} 秒，BERT 约需 {bert_12k / 60:.1f} 分钟。TextCNN 的优势在成本：CPU 上训练与推理都很快，适合轻量部署、交互式演示或作为实时推理的备选；BERT 的精度优势更适合离线正式分析与高质量打标。",
    )

    # ---------------- 四 ----------------
    doc.add_heading("四、误差结构对比", level=1)
    doc.add_heading("4.1 两模型误差交集", level=2)
    n_test = overlap["n_test"]
    add_table(
        doc,
        ["误差关系", "样本数", "占测试集比例", "说明"],
        [
            ["两模型都判对", f"{overlap['both_correct']:,}", f"{overlap['both_correct'] / n_test:.2%}", "两模型均正确识别"],
            ["仅 BERT 判对（TextCNN 错）", f"{overlap['bert_only_correct']:,}", f"{overlap['bert_only_correct'] / n_test:.2%}", "预训练上下文建模带来的净收益"],
            ["仅 TextCNN 判对（BERT 错）", f"{overlap['textcnn_only_correct']:,}", f"{overlap['textcnn_only_correct'] / n_test:.2%}", "BERT 被词面线索误导的样本"],
            ["两模型都判错", f"{overlap['both_wrong']:,}", f"{overlap['both_wrong'] / n_test:.2%}", "模型无关的困难样本/疑似标签模糊"],
        ],
    )
    add_caption(doc, "表6  测试集两模型误差交集（n=8,000）")
    add_figure(doc, FIG / "test_error_overlap.png", "图4-1  测试集误差交集（按真实类别）", width=5.8)
    para(
        doc,
        f"两模型在 8,000 条测试样本上的标签一致率为 {overlap['label_agreement']:.2%}。两模型都判错的有 {overlap['both_wrong']} 条（{overlap['both_wrong'] / n_test:.2%}），这部分错误与模型选择关系不大；BERT 相对 TextCNN 的净收益主要来自“仅 BERT 判对”的 {overlap['bert_only_correct']} 条，同时付出了“仅 TextCNN 判对” {overlap['textcnn_only_correct']} 条的代价，净减少错误 {overlap['bert_only_correct'] - overlap['textcnn_only_correct']} 条。",
    )

    doc.add_heading("4.2 分类别误差交集", level=2)
    rows = []
    for label in LABELS:
        r = overlap_class.loc[label]
        rows.append(
            [
                f"{label}（{CN[label]}）",
                str(int(r["both_correct"])),
                str(int(r["bert_only_correct"])),
                str(int(r["textcnn_only_correct"])),
                str(int(r["both_wrong"])),
                f"{r['both_wrong'] / (r.sum()):.2%}",
            ]
        )
    add_table(doc, ["真实类别", "两模型都对", "仅 BERT 对", "仅 TextCNN 对", "两模型都错", "都错占该类比例"], rows)
    add_caption(doc, "表7  分类别误差交集（测试集）")
    para(
        doc,
        "分领域结果一致：在 sad、happy、angry 三类上 BERT 相对 TextCNN 的正确增量最大（分别为 342、314、305 条）；而“两模型都错”绝对数量最多的是 angry（283 条）、neutral（267 条）与 sad（265 条）；按比例看，surprise 有 153/442（34.62%）被两模型同时判错，是两模型共同的最大短板。fear 的两模型都错比例也达到 117/400（29.25%）。",
    )

    doc.add_heading("4.3 两模型均误判的困难样本", level=2)
    para(
        doc,
        f"在两模型均误判的 {overlap['both_wrong']} 条样本中，有 {overlap['both_wrong_same_pred']} 条（{overlap['both_wrong_same_pred_share']:.2%}）给出了相同的错误标签，说明这些样本对两个差异很大的模型都呈现一致的系统性误判。最常见的相同误判方向为 neutral→happy（99 条）、angry→sad（84 条）、happy→neutral（74 条）、sad→angry（67 条）与 sad→happy（64 条）。这些错误大量出现在表情符号丰富、反讽、短文本以及标签主观边界模糊的微博中，适合作为后续人工复核、标注规范补充与数据清洗规则的候选集合。全部明细保存在 hard_cases_both_wrong.csv。",
    )
    example_notes = {
        1908: "表达对医护的敬意与骄傲，标注为中性，模型倾向判为开心；属于情绪强度/标签边界模糊。",
        196: "“最可爱的人??”为赞扬与情感表达，真实标签为惊讶，两模型均判开心，属于惊讶标注线索弱。",
        261: "含大量积极表情与“好好玩”，真实标签为中性（活动通知），两模型高置信度判为开心。",
        532: "食物口感描述，真实标签为开心，但文本缺少显式情绪词，两模型均判中性。",
        2907: "“有个锤子用[太开心]”为反讽表达，真实标签为愤怒，两模型均被表情符号误导判为开心。",
    }
    rows = []
    for cid, note in example_notes.items():
        sub = hard[hard["id"] == cid]
        if sub.empty:
            continue
        r = sub.iloc[0]
        text = str(r["content"]).replace("\n", " ")
        if len(text) > 36:
            text = text[:36] + "…"
        rows.append(
            [
                str(cid),
                f"{r['domain']}/{r['true_label']}→{r['pred_label_bert']}/{r['pred_label_textcnn']}",
                f"{r['confidence_bert']:.2f}/{r['confidence_textcnn']:.2f}",
                text,
                note,
            ]
        )
    add_table(doc, ["id", "领域/真实→BERT/TextCNN", "置信度 BERT/TC", "微博正文（截断）", "简要分析"], rows)
    add_caption(doc, "表8  两模型均误判的典型样例")

    # ---------------- 五 ----------------
    doc.add_heading("五、下游舆情敏感性分析", level=1)
    doc.add_heading("5.1 分析口径", level=2)
    para(doc, "12,000 条 Weibo-COV 样本没有人工情绪标签，因此不能计算准确率。本部分改为比较 BERT R-Drop 与 TextCNN 在这批微博上的预测一致性，以及由此聚合得到的周度舆情指标是否一致。分析使用 57 个自然周（W-SAT，周日起始），并沿用项目预警对小样本周的处理规则，以周样本量 ≥20 的 55 个周作为主要统计口径。")

    doc.add_heading("5.2 整体标签一致性与分布差异", level=2)
    add_table(
        doc,
        ["指标", "数值"],
        [
            ["微博总数", f"{sens['n_weibo']:,}"],
            ["两模型标签一致率", f"{sens['label_agreement']:.2%}"],
            ["BERT 预测为非中性情绪占比", f"{(sens['n_weibo'] - sens['label_distribution_bert']['neutral']) / sens['n_weibo']:.2%}"],
            ["TextCNN 预测为非中性情绪占比", f"{(sens['n_weibo'] - sens['label_distribution_textcnn']['neutral']) / sens['n_weibo']:.2%}"],
        ],
    )
    add_caption(doc, "表9  12,000 条微博两模型预测一致性概览")
    rows = []
    for label in LABELS:
        b = sens["label_distribution_bert"][label]
        t = sens["label_distribution_textcnn"][label]
        rows.append([f"{label}（{CN[label]}）", f"{b:,}", f"{t:,}", f"{t - b:+,}"])
    add_table(doc, ["类别", "BERT 预测条数", "TextCNN 预测条数", "差值（TextCNN − BERT）"], rows)
    add_caption(doc, "表10  12,000 条微博预测标签分布对比")
    add_figure(doc, FIG / "weibocov_label_transition_heatmap.png", "图5-1  两模型标签转移矩阵（行归一化，行=BERT 预测）", width=5.4)
    diag = {label: transition.loc[label, label] / transition.loc[label].sum() for label in LABELS}
    para(
        doc,
        f"整体标签一致率为 {sens['label_agreement']:.2%}。分布上，TextCNN 预测出更多 angry（+355 条）、happy（+144 条）与 fear（+33 条），更少 neutral（−308 条）、sad（−155 条）与 surprise（−69 条），因此 TextCNN 的负面情绪占比略高。转移矩阵显示，两模型在 happy、neutral 上的一致性较高（行内保留率分别为 {diag['happy']:.2%}、{diag['neutral']:.2%}），而在 sad（{diag['sad']:.2%}）、surprise（{diag['surprise']:.2%}）和 fear（{diag['fear']:.2%}）上分歧明显：例如 BERT 判为 neutral 的微博中约 {transition.loc['neutral', 'happy'] / transition.loc['neutral'].sum():.2%} 被 TextCNN 判为 happy，BERT 判为 happy 的微博中约 {transition.loc['happy', 'neutral'] / transition.loc['happy'].sum():.2%} 被 TextCNN 判为 neutral。",
    )

    doc.add_heading("5.3 周度情绪结构与负面占比对比", level=2)
    add_table(
        doc,
        ["指标", "数值", "说明"],
        [
            ["分析周数", f"{sens['weeks_total']}（主口径 {sens['weeks_min20']} 周）", "主口径为周样本量 ≥20"],
            ["周度六类情绪结构相关系数均值", f"{sens['structure_corr_mean']:.4f}", "每周 6 类占比向量的 Pearson 相关"],
            ["中位数 / 最小值 / P10", f"{sens['structure_corr_median']:.4f} / {sens['structure_corr_min']:.4f} / {sens['structure_corr_p10']:.4f}", "所有主口径周均在 0.94 以上"],
            ["主导情绪一致周数", f"{sens['dominant_agreement_weeks']}/{sens['weeks_min20']}（{sens['dominant_agreement_ratio']:.2%}）", "该周占比最高的情绪相同"],
            ["负面占比 Pearson / Spearman 相关", f"{sens['neg_ratio_pearson']:.3f} / {sens['neg_ratio_spearman']:.3f}", "angry+fear+sad 合计占比"],
            ["负面占比平均差（TextCNN − BERT）", f"{sens['neg_ratio_mean_diff']:+.4f}", "TextCNN 平均略高约 1.7 个百分点"],
            ["负面占比平均绝对误差 / 最大绝对差", f"{sens['neg_ratio_mae']:.4f} / {sens['neg_ratio_max_abs_diff']:.4f}", "最大差异出现在 2020-03-29 周"],
        ],
    )
    add_caption(doc, "表11  周度舆情指标一致性统计（周样本量 ≥20，55 周）")
    add_figure(doc, FIG / "weibocov_weekly_negative_ratio.png", "图5-2  周度负面情绪占比：BERT R-Drop 与 TextCNN", width=6.0)
    add_figure(doc, FIG / "weibocov_weekly_emotion_shares.png", "图5-3  六类情绪周度占比变化（周样本量 ≥20）", width=6.0)
    add_figure(doc, FIG / "weibocov_weekly_structure_corr.png", "图5-4  周度六类情绪结构相关系数", width=6.0)
    para(
        doc,
        f"从结果看，周度六类情绪结构高度一致：55 个周的占比向量相关系数均值 {sens['structure_corr_mean']:.3f}，中位数 {sens['structure_corr_median']:.3f}，最低也有 {sens['structure_corr_min']:.3f}；主导情绪在 {sens['dominant_agreement_weeks']}/{sens['weeks_min20']}（{sens['dominant_agreement_ratio']:.1%}）的周中一致。两模型识别的负面情绪最高周均为 2020-12-06 周（BERT 28.27%、TextCNN 27.00%），前三大负面周的集合也有部分重合。",
    )
    para(
        doc,
        f"但负面情绪占比的绝对值一致性为中等水平（Pearson {sens['neg_ratio_pearson']:.3f}，Spearman {sens['neg_ratio_spearman']:.3f}），平均差 {sens['neg_ratio_mean_diff'] * 100:.2f} 个百分点，最大周差异 {sens['neg_ratio_max_abs_diff'] * 100:.2f} 个百分点（2020-03-29 周：BERT 10.92% vs TextCNN 23.25%）。这说明：相对性的情绪结构、主导情绪与宏观走势结论对模型选择不敏感，但若直接比较负面占比的绝对水平或用固定阈值触发预警，模型选择会带来需要关注的偏差。",
    )

    doc.add_heading("5.4 分歧较大的周", level=2)
    rows = []
    for _, r in div_weeks.head(6).iterrows():
        rows.append(
            [
                str(r["week_start"]),
                str(int(r["n_posts"])),
                f"{r['neg_ratio_bert']:.2%}",
                f"{r['neg_ratio_textcnn']:.2%}",
                f"{r['neg_ratio_diff'] * 100:+.2f}",
                f"{r['dominant_bert']}/{r['dominant_textcnn']}",
                f"{r['label_agreement']:.1%}",
            ]
        )
    add_table(doc, ["周起始", "样本数", "BERT 负面占比", "TextCNN 负面占比", "差值（百分点）", "主导情绪 BERT/TC", "标签一致率"], rows)
    add_caption(doc, "表12  两模型负面情绪占比差异最大的周")
    para(
        doc,
        "差异最大的 2020-03-29 周标签一致率只有 64.15%，但两模型主导情绪均为 happy；2019-12-29、2019-12-01 等周也呈现“主导情绪一致但负面占比水平不同”的特点。另有 2020-07-05 与 2020-01-19 两周不仅负面占比有差异，主导情绪也在 happy 与 neutral 之间切换。对这些周，建议在报告中标注不确定性，或使用主模型 BERT 的预测结果进行正式统计。",
    )

    doc.add_heading("5.5 下游敏感性小结", level=2)
    for text in [
        "稳健的结论：周度六类情绪结构（均值相关 0.986）、主导情绪（85.5% 的周一致）、负面情绪最高周等宏观趋势对分类器选择不敏感，换用轻量 TextCNN 不会改变主要舆情叙事。",
        "敏感的结论：负面情绪占比的绝对水平（相关 0.755，最大单周差 12.3 个百分点）、稀有情绪（fear/surprise/sad）的预测、以及与之相关的固定阈值预警；正式系统应以 BERT R-Drop 预测为准，或为阈值判定留出模型不确定性区间。",
        "使用建议：BERT R-Drop 用于正式统计与预警；TextCNN 可用于快速趋势浏览、实时/低资源场景或对照校验，但同一指标序列中不要混用两种模型的预测。",
    ]:
        bullet(doc, text)

    # ---------------- 六 ----------------
    doc.add_heading("六、结论与建议", level=1)
    for text in [
        f"精度方面：BERT R-Drop 在整体与分领域上全面优于 TextCNN，整体 Macro-F1 高 {d_overall_f1:.2f} 个百分点，六类情绪全部领先，优势在 sad、surprise、neutral 上最明显。",
        f"成本方面：BERT 参数量约为 TextCNN 的 {param_ratio:.1f} 倍，单条推理耗时约为其 {speed_ratio:.0f} 倍；TextCNN 毫秒级推理适合实时与轻量场景，两者构成清晰的精度—成本梯度。",
        f"误差结构方面：{overlap['both_wrong']} 条（{overlap['both_wrong'] / n_test:.2%}）测试样本被两模型同时判错，其中 {overlap['both_wrong_same_pred_share']:.1%} 给出相同错误标签，属于模型无关的困难样本；BERT 相对于 TextCNN 净修正 {overlap['bert_only_correct'] - overlap['textcnn_only_correct']} 条错误。",
        f"下游舆情方面：12,000 条微博的周度情绪结构高度一致（均值相关 {sens['structure_corr_mean']:.3f}），主导情绪一致率 {sens['dominant_agreement_ratio']:.1%}，宏观舆情趋势结论稳健；但负面占比绝对值相关中等（{sens['neg_ratio_pearson']:.3f}），少数周差异可达 {sens['neg_ratio_max_abs_diff'] * 100:.1f} 个百分点，正式预警与绝对水平统计应以 BERT 为准。",
    ]:
        bullet(doc, text)
    para(
        doc,
        "建议将本对比报告作为模型对比与误差分析章节的补充：一方面用 TextCNN 的成本与误差特征论证 BERT 主模型的必要性，另一方面通过误差交集与下游敏感性分析说明哪些结论稳健、哪些需要谨慎解读。两模型全部对比数据、逐条预测与图表均已保存在 model_train/results_textcnn_d/ 与 model_train/results_textcnn_d/sensitivity/ 下，可复现。",
    )

    doc.add_heading("参考文献", level=1)
    for ref in [
        "[1] Kim Y. Convolutional Neural Networks for Sentence Classification[C]. EMNLP, 2014.",
        "[2] Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding[C]. NAACL, 2019.",
        "[3] Liang X, Wu L, Li J, et al. R-Drop: Regularized Dropout for Neural Networks[C]. NeurIPS, 2021.",
    ]:
        p = doc.add_paragraph()
        set_run_font(p.add_run(ref), size=9.5)

    # 最终统一：全部段落/表格文字使用黑体、不加粗；表格数据居中
    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            if run._element.rPr is None:
                run._element.get_or_add_rPr()
            run.font.name = "黑体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
            run._element.rPr.rFonts.set(qn("w:ascii"), "黑体")
            run._element.rPr.rFonts.set(qn("w:hAnsi"), "黑体")
            run.bold = False
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                for paragraph in cell.paragraphs:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in paragraph.runs:
                        if run._element.rPr is None:
                            run._element.get_or_add_rPr()
                        run.font.name = "黑体"
                        run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
                        run._element.rPr.rFonts.set(qn("w:ascii"), "黑体")
                        run._element.rPr.rFonts.set(qn("w:hAnsi"), "黑体")
                        run.bold = False
    doc.save(OUT)
    print(f"对比报告已生成：{OUT}")


if __name__ == "__main__":
    build()
