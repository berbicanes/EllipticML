"""Build slides/presentation.pptx, the 7-minute talk, and the speaker script.

    uv run --with python-pptx --with python-docx python slides/build_pptx.py

All text and tables are native PowerPoint objects, so the deck stays editable.
Results are read from results/*.json. The script is stored in the speaker notes
and in slides/speaker_script.docx.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Pt as DPt
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "slides"

NAVY, ORANGE, INK, MUTED = "14213D", "E8871E", "222B3A", "667085"
PAPER, CARD, LINE, WHITE, RED = "F7F8FA", "FFFFFF", "D9DEE7", "FFFFFF", "B03A2E"
HEAD, BODY = "Georgia", "Arial"


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


E2 = {r["Model"]: r for r in load("e02_models")["summary"]}
E9 = load("e09_feature_selection")
FS = {r["Model"]: r for r in E9["summary"]}
E7 = load("e07_drift")
NAMES = {
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "MLP": "MLP",
    "LogReg": "Logistic Regression",
}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
script: list[tuple[str, str, str]] = []


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def box(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid()
    b.fill.fore_color.rgb = rgb(fill)
    b.shadow.inherit = False
    if line:
        b.line.color.rgb = rgb(line)
        b.line.width = Pt(1)
    else:
        b.line.fill.background()
    return b


def text(s, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align=None, gap=6,
         anchor=MSO_ANCHOR.TOP):  # fmt: skip
    """``paras``: strings, or lists of (run text, is_bold) for mixed emphasis.
    A leading "- " makes a bullet."""
    t = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    t.word_wrap = True
    t.vertical_anchor = anchor
    t.margin_left = t.margin_right = t.margin_top = t.margin_bottom = 0
    for i, p in enumerate([paras] if isinstance(paras, str) else paras):
        para = t.paragraphs[0] if i == 0 else t.add_paragraph()
        para.space_after = Pt(gap)
        if align:
            para.alignment = align
        runs = [(p, bold)] if isinstance(p, str) else p
        if runs[0][0].startswith("- "):
            runs = [(runs[0][0][2:], runs[0][1]), *runs[1:]]
            ppr = para._p.get_or_add_pPr()
            ppr.set("marL", "228600")
            ppr.set("indent", "-228600")
            bu = ppr.makeelement(
                "{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {"char": "•"}
            )
            ppr.append(bu)
        for txt, b in runs:
            r = para.add_run()
            r.text = txt
            r.font.size, r.font.name, r.font.bold = Pt(size), font, b
            r.font.color.rgb = rgb(color)
    return t


def slide(title: str, speaker: str, notes: str, dark: bool = False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(NAVY if dark else PAPER)
    if not dark:
        box(s, 0, 0, 0.22, 7.5, NAVY)
        box(s, 0.7, 0.45, 0.6, 0.06, ORANGE)
        text(s, 0.7, 0.58, 11.9, 0.7, title, 30, NAVY, HEAD, True)
        text(s, 0.7, 7.08, 8, 0.3, "International University of Sarajevo  |  EE418", 10, MUTED)
        text(s, 11.6, 7.08, 1.05, 0.3, str(len(prs.slides)), 10, MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = f"[{speaker}]\n{notes}"
        script.append((title, speaker, notes))
    return s


def card(s, x, y, w, h, head, paras, size=15, gap=6):
    box(s, x, y, w, h, CARD, LINE)
    box(s, x, y, w, 0.07, ORANGE)
    text(s, x + 0.2, y + 0.22, w - 0.4, 0.35, head, 14, NAVY, BODY, True)
    text(s, x + 0.2, y + 0.66, w - 0.4, h - 0.8, paras, size, gap=gap)


def banner(s, y, label, txt, h=0.75, size=15):
    box(s, 0.7, y, 11.95, h, NAVY)
    text(s, 0.95, y, 2.3, h, label, 13, ORANGE, BODY, True, anchor=MSO_ANCHOR.MIDDLE, gap=0)
    text(s, 3.2, y, 9.25, h, txt, size, WHITE, anchor=MSO_ANCHOR.MIDDLE, gap=0)


def figure(s, name, x, y, w, h):
    """Fit a figure into a white card, keeping its proportions."""
    path = FIG / f"{name}.png"
    iw, ih = Image.open(path).size
    box(s, x, y, w, h, CARD, LINE)
    k = min((w - 0.2) / iw, (h - 0.2) / ih)
    pw, ph = iw * k, ih * k
    s.shapes.add_picture(
        str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph)
    )


def table(s, x, y, widths, rows, row_h=0.42, size=14, bold=(), left=1):
    shape = s.shapes.add_table(
        len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * len(rows))
    )
    t = shape.table
    t.horz_banding = False
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(NAVY if i == 0 else CARD if i % 2 else "EEF1F6")
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_top = c.margin_bottom = Inches(0.03)
            for k, line in enumerate(v.split("\n")):
                p = c.text_frame.paragraphs[0] if k == 0 else c.text_frame.add_paragraph()
                p.alignment = PP_ALIGN.LEFT if j < left else PP_ALIGN.CENTER
                r = p.add_run()
                r.text = line
                r.font.size, r.font.name = Pt(size), BODY
                r.font.bold = i == 0 or (i, j) in bold
                r.font.color.rgb = rgb(WHITE if i == 0 else INK)


# ------------------------------------------------------------------------ 1 title
s = slide(
    "Detecting Illicit Bitcoin Transactions", "Merjem",
    "Good morning. We are Merjem and Anes, and our project is about detecting illicit Bitcoin "
    "transactions with machine learning.", dark=True,
)  # fmt: skip
box(s, 0, 0, 0.35, 7.5, ORANGE)
text(s, 1.1, 0.8, 9, 0.4, "International University of Sarajevo  |  EE418", 15, "C9D1E0")
box(s, 1.1, 2.15, 0.9, 0.08, ORANGE)
text(s, 1.1, 2.4, 11.2, 1.9, "Detecting Illicit\nBitcoin Transactions", 50, WHITE, HEAD, True)
text(s, 1.1, 4.45, 11, 0.5, "A comparative study of supervised, graph and unsupervised methods", 20,
     "C9D1E0")  # fmt: skip
text(s, 1.1, 5.9, 11, 0.5, "Anes Berbić & Merjem Kadić", 20, ORANGE, BODY, True)

# -------------------------------------------------------------------- 2 objective
s = slide(
    "Project Objective", "Merjem",
    "Every Bitcoin transaction is public, but nobody can tell just by looking if it is connected "
    "to crime. Illicit transactions hide among normal ones and often look similar. So our question "
    "is: can we tell them apart, using the features of a transaction and its position in the "
    "transaction graph? Earlier work by Weber and colleagues found that Random Forest was the best "
    "model on this data. We compare more methods and also check how they behave over time.",
)  # fmt: skip
text(s, 0.7, 1.55, 11.9, 1.2,
     "Bitcoin transactions are publicly recorded on the blockchain, but identifying whether a "
     "transaction is associated with illegal activity is challenging. Illicit transactions may be "
     "hidden among legitimate financial activities and can have similar characteristics.", 17)  # fmt: skip
card(s, 0.7, 2.95, 7.3, 2.95, "PROJECT OBJECTIVES", [
    "- Develop machine learning approaches for detecting illicit Bitcoin transactions.",
    "- Compare supervised, graph-based and unsupervised learning methods.",
    "- Investigate the importance of transaction features and graph relationships.",
    "- Evaluate model performance and identify limitations.",
    "- Analyse how transaction behaviour changes over time.",
], 15)  # fmt: skip
card(s, 8.3, 2.95, 4.35, 2.95, "RELATED WORK", [
    "- Weber et al. (2019): Random Forest beats a graph network, F1 0.788",
    "- Alarab & Prakoonwit (2023): LSTM + graph network, F1 about 0.80",
    "- Elmougy & Liu (2023): Random Forest again the best model",
], 14)  # fmt: skip
banner(s, 6.1, "PROJECT QUESTION",
       "Can we distinguish illicit Bitcoin transactions from legitimate ones using transaction "
       "features and their position in the transaction graph?", 0.8)  # fmt: skip

# ---------------------------------------------------------------------- 3 dataset
s = slide(
    "The Elliptic Dataset", "Merjem",
    "We used the Elliptic dataset from Kaggle. It has about 204 thousand transactions, connected "
    "by 234 thousand payment flows, over 49 time steps of about two weeks. Most transactions have "
    "no label. Of the labelled ones, only about 10 percent are illicit, so the classes are "
    "imbalanced. The chart also shows that the share of illicit transactions changes a lot over "
    "time. The red line is step 43, when a dark market was shut down. That will be important later.",
)  # fmt: skip
card(s, 0.7, 1.55, 4.75, 2.6, "DATASET OVERVIEW", [
    "- 203,769 Bitcoin transactions",
    "- 234,355 transaction relationships (payment flows)",
    "- 49 time steps",
    "- 165 features plus the time step",
], 15)  # fmt: skip
card(s, 0.7, 4.35, 4.75, 2.5, "CLASS LABELS", [
    [("- Illicit: ", True), ("4,545", False)],
    [("- Licit: ", True), ("42,019", False)],
    [("- Unknown: ", True), ("157,205, without confirmed labels", False)],
    "Source: Elliptic Data Set, Kaggle (Weber et al., 2019)",
], 15)  # fmt: skip
figure(s, "eda_labels_over_time", 5.7, 1.55, 6.95, 5.3)

# --------------------------------------------------- 4 features and preprocessing
n = E9["n_selected"]
s = slide(
    "Features & Data Preprocessing", "Merjem",
    "There are two groups of features. Local features describe the transaction itself. Aggregated "
    "features summarise its neighbours. We split the data first, so nothing from the test set is "
    "used in training. There were no missing values. We standardised the features for Logistic "
    "Regression and the MLP. For feature selection we used Random Forest importance and kept every "
    f"feature above the average. That gave us {n} of 165 features, which carry 77 percent of the "
    "total importance.",
)  # fmt: skip
card(s, 0.7, 1.55, 5.85, 2.3, "TWO GROUPS OF FEATURES", [
    [("Local features (93): ", True), ("describe individual transactions.", False)],
    [("Aggregated features (72): ", True),
     ("summarise information from neighbouring transactions and give context about the "
      "transaction's network environment.", False)],
], 15)  # fmt: skip
card(s, 0.7, 4.05, 5.85, 2.8, "PREPROCESSING", [
    "- Data split first, by time, to prevent leakage",
    "- No missing values; outliers kept (0.4% of values)",
    "- Standardised for Logistic Regression and MLP, fitted on training data only",
    "- Time step not used as a feature",
], 15)  # fmt: skip
figure(s, "e09_importance", 6.8, 1.55, 5.85, 2.95)
card(s, 6.8, 4.7, 5.85, 2.15, "FEATURE SELECTION", [
    [("- ", False), (f"{n} of 165 features", True), (" kept: importance above the mean", False)],
    f"- {E9['n_selected_local']} local and {n - E9['n_selected_local']} aggregated, "
    "77% of total importance",
    "- Learned on training data only; full list in the report",
], 15)  # fmt: skip

# ----------------------------------------------------------------------- 5 models
s = slide(
    "ML Models", "Merjem",
    "We chose four models that work in different ways. Logistic Regression is our simple baseline. "
    "Random Forest combines many decision trees. XGBoost builds trees one after another, and each "
    "new tree corrects the previous errors. The MLP is a neural network. This way we compare a "
    "linear model, two tree ensembles and a neural network. The best hyperparameters are shown at "
    "the bottom of each card.",
)  # fmt: skip
for i, (head, body, hp) in enumerate([
    ("LOGISTIC REGRESSION",
     "A simple baseline model. Predicts the probability of a transaction being illicit based on "
     "its features. Easy to interpret but limited with complex, nonlinear relationships.",
     "L2 penalty, C = 10"),
    ("RANDOM FOREST",
     "Combines multiple decision trees to produce more reliable predictions. Performs well on "
     "structured datasets and can identify complex relationships.",
     "500 trees, √d features per split, min. leaf size 3"),
    ("XGBOOST",
     "Builds decision trees sequentially, with each tree correcting previous errors. Lets us "
     "compare another tree-based approach with Random Forest.",
     "600 trees, depth 8, learning rate 0.1"),
    ("MLP",
     "A neural network. Uses interconnected layers of neurons to learn complex patterns and "
     "nonlinear relationships in transaction data.",
     "Layers 128–64, weight decay 0.0001, 100 epochs"),
]):  # fmt: skip
    x, y = 0.7 + (i % 2) * 6.1, 1.55 + (i // 2) * 2.25
    card(s, x, y, 5.85, 2.05, head, [body, [("Hyperparameters: ", True), (hp, False)]], 14)
banner(s, 6.1, "WHY THESE FOUR",
       "To compare different approaches: a linear model, two ensemble methods and a neural network.",
       0.75)  # fmt: skip

# ------------------------------------------------------------------------ 6 setup
s = slide(
    "Experimental Setup & Evaluation", "Merjem",
    "We trained on the first 34 time steps and tested on the last 15, because in real life we "
    "always predict the future. Inside the training period we used expanding-window "
    "cross-validation to choose hyperparameters and the decision threshold. For the imbalance we "
    "tried class weights, SMOTE and threshold tuning. Because of the imbalance we do not rely on "
    "accuracy. We look at balanced accuracy, sensitivity, specificity, AUC and F1. Now Anes will "
    "show the results.",
)  # fmt: skip
card(s, 0.7, 1.55, 3.8, 4.3, "TEMPORAL TRAIN–TEST SPLIT", [
    "To simulate real-world prediction and prevent future-data leakage:",
    [("Training: ", True), ("time steps 1–34", False)],
    [("Testing: ", True), ("time steps 35–49", False)],
    "Expanding-window cross-validation (5 folds) was used within the training period for model "
    "selection and threshold tuning.",
], 15, 10)  # fmt: skip
card(s, 4.7, 1.55, 3.6, 4.3, "CLASS IMBALANCE", [
    [("Class weights: ", True), ("give greater importance to minority-class examples.", False)],
    [("SMOTE: ", True), ("generates synthetic minority-class examples.", False)],
    [("Threshold tuning: ", True),
     ("adjusts the probability threshold to balance precision and recall.", False)],
], 15, 10)  # fmt: skip
card(s, 8.5, 1.55, 4.15, 4.3, "EVALUATION METRICS", [
    [("Sensitivity ", True), ("= TP / (TP + FN)", False)],
    [("Specificity ", True), ("= TN / (TN + FP)", False)],
    [("Balanced accuracy ", True), ("= (sensitivity + specificity) / 2", False)],
    [("F1 ", True), ("= harmonic mean of precision and sensitivity", False)],
    [("AUC ", True), ("= area under the ROC curve", False)],
], 15, 10)  # fmt: skip
banner(s, 6.1, "CONSISTENCY CHECK",
       "Experiments were repeated using five random seeds to evaluate consistency.")  # fmt: skip

# ---------------------------------------------------------------------- 7 results
s = slide(
    "Main Results: Supervised Models", "Anes",
    "Thank you. This table compares all four models on the test period. Random Forest has the best "
    "F1, 0.80, and XGBoost is right behind. The difference between them is not statistically "
    "significant. Both have a balanced accuracy of about 0.86. They find about 73 percent of "
    "illicit transactions and wrongly flag less than 1 percent of the normal ones. Look at "
    "accuracy: a model that calls everything licit would get 93.5 percent, more than our Logistic "
    f"Regression, and find nothing. The last column shows F1 with only the {n} selected features. "
    "The tree models lose about 0.04 to 0.05, so we kept all features.",
)  # fmt: skip
text(s, 0.7, 1.3, 11.9, 0.35, "Mean performance on test time steps 35–49, averaged over five random "
     "seeds. All 165 features unless stated.", 14, MUTED)  # fmt: skip
keys = ["Balanced accuracy", "Recall", "Specificity", "ROC-AUC", "F1", "Accuracy"]
order = ["RandomForest", "XGBoost", "MLP", "LogReg"]
rows = [["Model", "Balanced acc.", "Sensitivity", "Specificity", "AUC", "F1", "Accuracy",
         f"F1, {n} features"]]  # fmt: skip
rows += [
    [NAMES[m], *(f"{E2[m][k]:.3f}" for k in keys), f"{FS[m]['F1']:.3f}"] for m in order
]
best = {(1 + max(range(4), key=lambda i: E2[order[i]][k]), j + 1) for j, k in enumerate(keys)}
best.add((1 + max(range(4), key=lambda i: FS[order[i]]["F1"]), 7))
table(s, 0.7, 1.75, [2.35, 1.7, 1.35, 1.35, 1.0, 1.0, 1.25, 1.95], rows, 0.48, 14, best)
card(s, 0.7, 4.3, 11.95, 1.65, "KEY FINDINGS", [
    "- Random Forest and XGBoost showed no statistically significant F1 difference (p = 0.50); "
    "both outperformed MLP and Logistic Regression.",
    "- Accuracy is misleading: labelling everything licit already gives 0.935.",
], 15)  # fmt: skip
banner(s, 6.1, "OVERALL RESULT",
       "Tree-based ensemble methods provided the strongest overall performance on our dataset.")  # fmt: skip

# -------------------------------------------------------------------------- 8 ROC
s = slide(
    "ROC Curves", "Anes",
    "Here are the ROC curves of all four models. On the right we use all features, on the left "
    "only the selected ones. The total areas look similar, around 0.9. The important part is the "
    "left edge, where there are few false alarms. There the two tree models rise straight to "
    "about 0.7, and Logistic Regression is clearly worse.",
)  # fmt: skip
figure(s, "e09_roc", 0.7, 1.5, 8.6, 4.4)
card(s, 9.5, 1.5, 3.15, 4.4, "HOW TO READ IT", [
    "- All models: AUC around 0.9",
    "- The left edge matters most: few false alarms",
    "- Tree models find about 70% of illicit transactions there",
    "- More complex models did not automatically perform better",
], 15, 9)  # fmt: skip
banner(s, 6.1, "FEATURE SELECTION",
       f"{n} features keep the same model ranking, but Random Forest and XGBoost lose 0.04–0.05 F1.")  # fmt: skip

# --------------------------------------------------------- 9 graph + unsupervised
s = slide(
    "Graph & Unsupervised Experiments", "Anes",
    "We also tested if the graph helps. Yes: features of the neighbours improve F1 by about 0.06. "
    "But graph neural networks alone did not beat the tree models. When we combined our best graph "
    "network with the trees, the result got worse, because the network had memorised the training "
    "labels. Without labels, Isolation Forest was worse than random. So illicit transactions "
    "are not outliers here. They look very ordinary.",
)  # fmt: skip
card(s, 0.7, 1.55, 3.85, 4.3, "GRAPH-BASED FINDINGS", [
    "- Aggregated neighbour features improved F1 by approximately 0.06.",
    "- DirSAGE outperformed standard GCN by approximately 0.15 F1.",
    "- GNNs remained below the strongest tree-based models.",
], 16, 12)  # fmt: skip
card(s, 4.75, 1.55, 3.85, 4.3, "HYBRID MODEL EXPERIMENT", [
    "- Combined DirSAGE embeddings with tree-based classifiers.",
    "- The hybrid approach reduced tree-model F1 by approximately 0.12.",
    "- The GNN memorised training labels and did not generalise to unseen transactions.",
], 16, 12)  # fmt: skip
card(s, 8.8, 1.55, 3.85, 4.3, "ISOLATION FOREST", [
    "- Standard anomaly detection performed worse than random ranking (AUC 0.17).",
    "- Ranking the most typical transactions as suspicious achieved PR-AUC 0.475.",
    "- Illicit transactions are not necessarily statistical anomalies.",
], 16, 12)  # fmt: skip
banner(s, 6.1, "KEY INSIGHT",
       "Graph information is useful, but more complex graph architectures do not automatically "
       "improve classification performance.")  # fmt: skip

# ---------------------------------------------------------------------- 10 drift
pre, post = E7["mean_f1_steps_35_42"]["RandomForest"], E7["mean_f1_steps_43_49"]["RandomForest"]
s = slide(
    "Temporal Analysis & Concept Drift", "Anes",
    "This is the most important result. Before step 43 the models work very well: Random Forest "
    f"has an average F1 of {pre:.2f}. After the dark market shutdown it drops to {post:.2f}. This "
    "is concept drift: the behaviour changed, and the model only knows the old behaviour. After "
    "the shutdown, 90 percent of illicit transactions look more like licit ones than like known "
    "illicit ones. Before, it was 31 percent. Even retraining before every step only brings F1 "
    "back to 0.19.",
)  # fmt: skip
text(s, 0.7, 1.35, 11.9, 0.7, [[("Concept drift: ", True), (
    "the relationship between transaction features and their classification changes over time. "
    "Performance collapsed after time step 43, when a dark market was shut down.", False)]], 15)  # fmt: skip
figure(s, "e07_f1_per_step", 0.7, 2.1, 6.9, 3.8)
for i, (num, cap, col) in enumerate([
    ("90%", "of post-shutdown illicit transactions were closer to licit ones", RED),
    ("31%", "of illicit transactions showed this pattern before", NAVY),
    ("72%", "of features shifted for illicit transactions", RED),
    ("7%", "of features shifted for licit transactions", NAVY),
]):  # fmt: skip
    x, y = 7.8 + (i % 2) * 2.48, 2.1 + (i // 2) * 1.95
    box(s, x, y, 2.37, 1.85, CARD, LINE)
    text(s, x + 0.12, y + 0.15, 2.13, 0.7, num, 34, col, HEAD, True, PP_ALIGN.CENTER)
    text(s, x + 0.12, y + 0.88, 2.13, 0.9, cap, 12, align=PP_ALIGN.CENTER)
banner(s, 6.1, "ADAPTATION",
       "Retraining before every time step improved post-shutdown F1 from approximately 0.04 to "
       "0.19, but performance remained low.")  # fmt: skip

# ----------------------------------------------------------------- 11 conclusion
s = slide(
    "Conclusion & Future Work", "Anes",
    "To conclude: machine learning can detect illicit Bitcoin transactions, and Random Forest and "
    "XGBoost are the best choice. Information about neighbours helps, but more complex graph "
    "models do not. The biggest problem is change over time. For future work, we would build "
    "models that adapt to new behaviour and use the unlabelled transactions. The next slide shows "
    "how we divided the work. Thank you, and we are happy to answer your questions.",
)  # fmt: skip
card(s, 0.7, 1.55, 6.3, 4.3, "CONCLUSION", [
    "Machine learning can identify patterns associated with illicit Bitcoin transactions, but "
    "detection remains challenging.",
    "- Random Forest and XGBoost achieved the strongest supervised results.",
    "- Aggregated transaction features provided valuable information.",
    "- GNNs did not outperform the strongest traditional models.",
    "- Unusual transactions were not necessarily illicit.",
    "- Concept drift significantly affected performance over time.",
], 15, 8)  # fmt: skip
card(s, 7.2, 1.55, 5.45, 4.3, "FUTURE WORK", [
    "- Develop models that adapt to changing transaction behaviour.",
    "- Improve generalisation of graph neural network embeddings.",
    "- Explore hybrid supervised and unsupervised approaches that use the unlabelled transactions.",
    "- Improve detection of emerging illicit transaction patterns.",
], 15, 10)  # fmt: skip
banner(s, 6.05, "FINAL TAKEAWAY",
       "Illicit-transaction detection is not only a classification problem: it also requires "
       "understanding transaction relationships, handling imbalanced data and adapting to changing "
       "behaviour.", 0.9, 14)  # fmt: skip

# --------------------------------------------------------------- 12 contribution
s = slide("Project Contribution", "", "")
text(s, 0.7, 1.4, 11.9, 0.4, "Project name: Detecting Illicit Bitcoin Transactions", 15, MUTED)
table(s, 0.7, 2.0, [2.3, 8.35, 1.3], [
    ["Team member", "Specific tasks completed", "Share"],
    ["Anes Berbić",
     "• Code: data loading, preprocessing, feature selection, model training and tuning\n"
     "• Graph, unsupervised and concept drift experiments; figures and result tables\n"
     "• Presents the results, graph and drift experiments, and conclusion (slides 7–11)", "50%"],
    ["Merjem Kadić",
     "• Presentation content: project objective, dataset and feature description, methodology overview\n"
     "• Explanation of the models and why they were chosen; summary of results, conclusion and future work\n"
     "• Presents the objective, dataset, preprocessing, models and evaluation setup (slides 1–6)", "50%"],
], 1.35, 14, left=2)  # fmt: skip

# ----------------------------------------------------------------- 13 references
s = slide("References", "", "")
text(s, 0.7, 1.5, 11.9, 4.3, [
    "- Weber, M. et al. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph "
    "Convolutional Networks for Financial Forensics. KDD Workshop.",
    "- Vassallo, D., Vella, V. & Ellul, J. (2021). Application of Gradient Boosting Algorithms for "
    "Anti-money Laundering in Cryptocurrencies. SN Computer Science.",
    "- Alarab, I. & Prakoonwit, S. (2023). Graph-Based LSTM for Anti-money Laundering. Neural "
    "Processing Letters.",
    "- Elmougy, Y. & Liu, L. (2023). Demystifying Fraudulent Transactions and Illicit Nodes in the "
    "Bitcoin Network for Financial Forensics. KDD.",
    "- Breiman, L. (2001). Random Forests. Machine Learning.",
    "- Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD.",
], 15, gap=10)  # fmt: skip
banner(s, 5.85, "DATA & CODE", "kaggle.com/datasets/ellipticco/elliptic-data-set   |   "
       "github.com/berbicanes/EllipticML", 0.8)  # fmt: skip

prs.save(OUT / "presentation.pptx")

doc = Document()
doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = BODY, DPt(12)
doc.add_heading("Speaker script", 0)
doc.add_paragraph("Time limit: 7 minutes. The same text is in the speaker notes of each slide.")
total: dict[str, int] = {}
for i, (title, who, notes) in enumerate(script, 1):
    words = len(notes.split())
    total[who] = total.get(who, 0) + words
    doc.add_heading(f"Slide {i}: {title} ({who}, about {round(words / 135 * 60 / 5) * 5} s)", 2)
    doc.add_paragraph(notes)
doc.save(OUT / "speaker_script.docx")
print(total, f"{sum(total.values()) / 135:.1f} min at 135 words per minute")
