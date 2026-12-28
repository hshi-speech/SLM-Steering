"""Generate LaTeX tables from the markdown result documents and TFO-05 JSON scores."""
import json, re, os
ROOT = "/home/zixiongsu/steering"
OUT = os.path.join(ROOT, "paper", "sections")
REP = [("−", "$-$"), ("±", "$\\pm$"), ("→", "$\\to$"), ("≥", "$\\ge$"), ("≤", "$\\le$"), ("≈", "$\\approx$"),
       ("≠", "$\\ne$"), ("×", "$\\times$"), ("Δ", "$\\Delta$"), ("δ", "$\\delta$"), ("β", "$\\beta$"), ("α", "$\\alpha$"),
       ("ρ", "$\\rho$"), ("ℓ", "$\\ell$"), ("Σ", "$\\sum$"), ("≫", "$\\gg$"), ("✓", "$\\checkmark$"), ("✗", "$\\times$"), ("·", "$\\cdot$"),
       ("—", "---"), ("–", "--"), ("’", "'"), ("“", "``"), ("”", "''"), ("…", "\\ldots{}"), ("τ", "$\\tau$"),
       ("λ", "$\\lambda$"), ("μ", "$\\mu$"), ("σ", "$\\sigma$"), ("½", "1/2"), ("²", "$^2$"), ("°", "$^\\circ$"),
       ("≍", "$\\asymp$"), ("∪", "$\\cup$"), ("∧", "$\\wedge$")]

def esc(s):
    s = s.strip()
    s = s.replace("\\", "\\textbackslash{}")
    for k, v in [("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\^{}")]:
        s = s.replace(k, v)
    for k, v in REP:
        s = s.replace(k, v)
    s = s.replace("<", "$<$").replace(">", "$>$")
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"`(.+?)`", r"\\texttt{\1}", s)
    return s

def md_tables(path):
    """Return list of (preceding heading, header, rows) for every markdown table in the file."""
    out, heading, cur = [], "", None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.startswith("|"):
            cells = [c for c in line.strip().strip("|").split("|")]
            if cur is None:
                cur = {"heading": heading, "header": cells, "rows": []}
            elif all(re.fullmatch(r"\s*:?-+:?\s*", c) for c in cells):
                continue
            else:
                cur["rows"].append(cells)
        else:
            if cur is not None:
                out.append(cur); cur = None
    if cur is not None:
        out.append(cur)
    return out

def tabular(header, rows, align=None, font="\\scriptsize", width=None, landscape=False, caption="", label="", longtab=False, colw=None):
    n = len(header)
    if align is None:
        align = "l" + "r" * (n - 1)
    if colw:
        align = colw
    hdr = " & ".join("\\textbf{%s}" % esc(h) for h in header) + " \\\\"
    body = "\n".join(" & ".join(esc(c) for c in r[:n]) + " \\\\" for r in rows)
    if longtab:
        s = "{%s\n\\begin{longtable}{%s}\n\\caption{%s}\\label{%s}\\\\\n\\toprule\n%s\n\\midrule\n\\endfirsthead\n\\toprule\n%s\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n%s\n\\end{longtable}}\n" % (font, align, caption, label, hdr, hdr, body)
        return s
    tab = "\\begin{tabular}{%s}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}" % (align, hdr, body)
    if width:
        tab = "\\adjustbox{max width=%s}{%s}" % (width, tab)
    s = "\\begin{table}[H]\n\\centering\n%s\n%s\n\\caption{%s}\\label{%s}\n\\end{table}\n" % (font, tab, caption, label)
    if landscape:
        s = "\\begin{landscape}\n" + s.replace("[htbp]", "[p]") + "\\end{landscape}\n"
    return s

def W(name, text):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(text)
    print("wrote", name, len(text))

# ---------- AUDIT.md ----------
aud = md_tables(os.path.join(ROOT, "results/AUDIT.md"))
by = {t["heading"]: t for t in aud}
# Delta composition (A)
t = [x for x in aud if x["heading"].startswith("A. Delta composition")][0]
W("gen_delta_composition.tex", tabular(t["header"], t["rows"], font="\\scriptsize", width="\\linewidth",
    caption="Fraction of the audio$-$silence delta variance explained by nuisance and decision variables, by layer (five models, original option order). Dataset id = source dataset identity; task = task domain; log-dur = log clip duration; cos = mean cosine between individual deltas and the mean delta; PC1 share = variance share of the first principal component.",
    label="tab:delta_full"))
# Sub-category table (C6)
t = [x for x in aud if x["heading"].startswith("6. Per sub-category")][0]
W("gen_subcat.tex", tabular(t["header"], t["rows"], font="\\tiny", width="\\linewidth",
    caption="Per sub-category audit (means over the five models; $n$ per sub-category is 10--56, so differences under $\\sim$10 points are noise). majority-letter = accuracy of always answering the most frequent gold letter of the sub-category; model$-$sil = audio minus silence accuracy of the model; calib = letter-calibrated model; probe aud/sil = gold-letter probe on the final-position representation; probe$-$calib = information at the final position beyond the calibrated readout; tokens$-$text = question-free audio-token content probe minus the learned text-prior control; wrong-all = share wrong in all five models; hurt/ignored/misheard = shares among errors.",
    label="tab:subcat"))
# Readout-gap decomposition (C7)
t = [x for x in aud if x["heading"].startswith("7. Readout-gap decomposition")][0]
W("gen_gap_decomp.tex", tabular(t["header"], t["rows"], font="\\scriptsize", width="\\linewidth",
    caption="Decomposition of the probe's fixes (nested audio probe vs.\\ model): most items the probe fixes are also fixed by a text-only (silence) probe, i.e.\\ by the letter prior.",
    label="tab:gap_decomp"))
# Content probes (C3)
t = [x for x in aud if x["heading"].startswith("3. Content probes")][0]
W("gen_content_probes.tex", tabular(t["header"], t["rows"], font="\\tiny", width="\\linewidth",
    caption="Question-free content probes (\\%): option ranking by cosine between a probe output and the e5 embedding of the gold option text; chance $=$ mean $1/K$ $= 25.5$. The learned text-prior control reaches 36.1. The last two columns are task-domain and source-dataset decodability from the mean audio-token state (majority class 21.5).",
    label="tab:content_probes"))
# Per task model vs probe (C2)
t = [x for x in aud if x["heading"].startswith("2. Per task")][0]
W("gen_pertask_probe.tex", tabular(t["header"], t["rows"], font="\\scriptsize", width="\\linewidth",
    caption="Per task: model accuracy vs.\\ gold-letter probes (nested CV, \\%).", label="tab:pertask_probe"))

# ---------- DESIGNS.md ----------
des = md_tables(os.path.join(ROOT, "results/DESIGNS.md"))
tA = [x for x in des if x["heading"].startswith("Design A")][0]
tB = [x for x in des if x["heading"].startswith("Design B")][0]
W("gen_designA.tex", tabular(tA["header"], tA["rows"], font="\\tiny", width="\\linewidth",
    caption="Design A, attention amplification toward the audio span (Qwen2-Audio-7B-Instruct, rotated options; baseline 66.1, calibrated 67.7). Strength curve = accuracy at attention bias $b$; CV = strength chosen by 5-fold CV; gated = intervene only when the correctness probe is below a CV threshold; flips = predictions changed (fixed ignored-audio / fixed other / broken).",
    label="tab:designA"))
W("gen_designB.tex", tabular(tB["header"], tB["rows"], font="\\tiny", width="\\linewidth",
    caption="Design B, in-span token-level steering at a middle layer with domain-mean, nuisance-projected or silence-token references (Qwen2-Audio-7B-Instruct, rotated options). Columns as in Table~\\ref{tab:designA}; strength = $\\beta$.",
    label="tab:designB"))

# ---------- TFO-05 JSON ----------
LAB = {
 "B_eager": "B with eager attention (numerical control)",
 "mata_main": "MATA main: $\\alpha$=0.1, proportional mid layers",
 "mata_a005": "MATA $\\alpha$=0.05", "mata_a02": "MATA $\\alpha$=0.2", "mata_lit": "MATA literal layers 10--20",
 "mata_sil": "MATA main on silence input ($\\Delta$ vs.\\ $B_S$)",
 "aad_a05": "AAD $\\alpha$=0.5 (offline)", "aad_a10": "AAD $\\alpha$=1.0 ($=2z_B-z_{B_S}$)",
 "tcd_main": "TCD paper default ($S$-adaptive $W,\\lambda$; gate; positive diff.)",
 "tcd_W8": "TCD $W$=8 ms", "tcd_W30": "TCD $W$=30 ms", "tcd_nogate": "TCD without gate ($g$=1)", "tcd_signed": "TCD signed difference",
 "blur_only": "Slow path alone (Hann-blurred audio)",
 "vti_enc_a05_p075": "VTI encoder, all layers, $\\alpha$=0.5, mask 0.75 (main)",
 "vti_enc_a02_p075": "VTI encoder $\\alpha$=0.2", "vti_enc_a01_p075": "VTI encoder $\\alpha$=0.1 (post hoc)",
 "vti_enc_a10_p075": "VTI encoder $\\alpha$=1.0", "vti_enc_a05_p050": "VTI encoder $\\alpha$=0.5, mask 0.50",
 "vti_proj_a05_p075": "VTI projector $\\alpha$=0.5", "vti_proj_a02_p075": "VTI projector $\\alpha$=0.2",
 "crop_XC_rel": "Crop XC: X Q X$_{\\rm crop}$ Q O (relative attention, main)",
 "crop_C_rel": "Crop C: crop only", "crop_C_rand": "Random window C (control)",
 "sink_neutralize": "Sink neutralisation at LLM input (pre-registered)",
 "sink_enc_last": "Sink neutralisation, encoder last layer (post hoc)",
 "sink_enc_all": "Sink neutralisation, every encoder layer (post hoc)",
 "prompt_vote5": "5-prompt-program majority vote (main)", "prompt_mean5": "5-prompt mean log-softmax",
 "prompt_elim": "Prompt: elimination", "prompt_acoustic": "Prompt: acoustic expert",
 "prompt_counterfactual": "Prompt: counterfactual", "prompt_P3": "Prompt: letter only (P3)",
}
ORDER = list(LAB.keys())
NAMES = {"omni3b": "Qwen2.5-Omni-3B", "q2a_instruct": "Qwen2-Audio-7B-Instruct", "voxtral": "Voxtral-Mini-3B"}
def f(x): return ("$%+.2f$" % x).replace("+", "+")
def ci(c): return "[%+.2f, %+.2f]" % (c[0], c[1])
parts = []
for tag in ["omni3b", "q2a_instruct", "voxtral"]:
    s = json.load(open(os.path.join(ROOT, "TFO-05/results/score_%s.json" % tag)))
    v = s["variants"]; B = s["B"]["acc_item"]; BS = s["B_S_acc_item"]; bars = s["bars_TFO04"]
    rows = []
    for k in ORDER:
        r = v.get(k)
        if not r: continue
        rows.append("%s & %.2f & %s & %s & %.3f & %s & %s & %s & %s & %d & %d/%d \\\\" % (
            LAB[k], r["acc_item"], f(r["delta_vs_B"]), ci(r["ci95"]), r["p_signflip"],
            f(r["delta_debiased"]), ci(r["ci95_debiased"]), f(r["delta_sw_r0"]), ci(r["ci95_sw_r0"]),
            r["changed_rows"], r["wrong_to_right"], r["right_to_wrong"]))
    barrows = " ".join("%s %s %s;" % (bk.replace("_", "\\_"), f(bv["delta_vs_B"]), ci(bv["ci95"])) for bk, bv in bars.items())
    parts.append("""\\begin{landscape}
{\\tiny
\\begin{longtable}{p{6.2cm}rrlrrlrlrr}
\\caption{TFO-05, all variants on %s. $B$ = %.2f (item-level mean over all rotations), $B_S$ = %.2f. $\\Delta$ vs.\\ $B$ with 10{,}000-sample cluster bootstrap 95\\%% CI and cluster sign-flip $p$; deb.\\ = after the fixed label-free silence-prior debias applied to both; sw = silence-wrong subset at $r=0$; changed = rows whose argmax changed vs.\\ the variant's own baseline; w2r/r2w = wrong$\\to$right / right$\\to$wrong. Equal-budget bars from TFO-04: %s}\\label{tab:tfo5_all_%s}\\\\
\\toprule
\\textbf{variant} & \\textbf{acc} & \\textbf{$\\Delta$} & \\textbf{95\\%% CI} & \\textbf{$p$} & \\textbf{deb.\\ $\\Delta$} & \\textbf{CI} & \\textbf{sw $\\Delta$} & \\textbf{CI} & \\textbf{changed} & \\textbf{w2r/r2w} \\\\
\\midrule
\\endfirsthead
\\toprule
\\textbf{variant} & \\textbf{acc} & \\textbf{$\\Delta$} & \\textbf{95\\%% CI} & \\textbf{$p$} & \\textbf{deb.\\ $\\Delta$} & \\textbf{CI} & \\textbf{sw $\\Delta$} & \\textbf{CI} & \\textbf{changed} & \\textbf{w2r/r2w} \\\\
\\midrule
\\endhead
\\bottomrule
\\endfoot
%s
\\end{longtable}}
\\end{landscape}
""" % (NAMES[tag], B, BS, barrows, tag, "\n".join(rows)))
W("gen_tfo5_all.tex", "\n".join(parts).replace("\\begin{landscape}\n","").replace("\\end{landscape}\n",""))

# Holm table
h = json.load(open(os.path.join(ROOT, "TFO-05/results/holm.json")))
rows = []
for k, vv in h.items():
    tag, var = k.split("/")
    rows.append("%s & %s & %.4f & %.4f \\\\" % (NAMES[tag], var.replace("_", "\\_"), vv["p"], vv["p_holm"]))
W("gen_tfo5_holm.tex", "\\begin{table}[htbp]\\centering\\small\n\\begin{tabular}{llrr}\n\\toprule\n\\textbf{model} & \\textbf{main comparison} & \\textbf{sign-flip $p$} & \\textbf{Holm $p$ (21)} \\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\caption{TFO-05: cluster sign-flip $p$ and Holm-adjusted $p$ over the 21 pre-registered main comparisons.}\\label{tab:tfo5_holm}\n\\end{table}\n" % "\n".join(rows))

# Encoder sink diagnostic table
rows = []
for tag in ["omni3b", "q2a_instruct", "voxtral"]:
    s = json.load(open(os.path.join(ROOT, "TFO-05/results/score_%s.json" % tag)))
    d = s["enc_sink_diag"]
    rows.append("%s & %d & %d & %.1f & %.1f & %.1f & %.2f / %.2f / %.2f & %s & %d \\\\" % (
        NAMES[tag], d["enc_layers"], d["emergence_layer"] + 1, d["last_layer_max_over_median_mean"], d["last_layer_rows_with_outliers_pct"],
        d["last_layer_mean_n_out5"], *d["argmax_rel_pct_10_50_90"], ", ".join(str(x[0]) for x in d["argmax_mod100_top"][:2]), int(d["T_median"])))
W("gen_enc_sink.tex", "\\begin{table}[htbp]\\centering\\scriptsize\n\\adjustbox{max width=\\textwidth}{\\begin{tabular}{lrrrrrlll}\n\\toprule\n\\textbf{model} & \\textbf{enc.\\ layers} & \\textbf{emergence layer} & \\textbf{last-layer max/median} & \\textbf{clips with outliers (\\%%)} & \\textbf{outlier frames} & \\textbf{rel.\\ position 10/50/90\\%%} & \\textbf{top positions mod 100} & \\textbf{$T$ (frames)} \\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}}\n\\caption{Encoder massive-activation (``sink'') frames, measured on the eager-attention $B$ run over all 3{,}974 rows per model. A frame is an outlier if its norm exceeds $5\\times$ the per-clip median; emergence layer = first layer (1-indexed) at which more than half the rows contain one. Omni-3B pools 100-frame attention chunks ($T=500$ after pooling); Qwen2-Audio and Voxtral pad to 30 s ($T=1500$).}\\label{tab:enc_sink}\n\\end{table}\n" % "\n".join(rows))
print("done")
