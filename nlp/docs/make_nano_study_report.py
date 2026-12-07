"""Build bw_nanogpt_study.html: the post-fix nanoGPT study (causal BW, renorm).

Usage: python make_nano_study_report.py <repo_root>
Reads <repo_root>/nlp/study/logs/*.out (written by nlp/sbatch_nanogpt_pack.sh).
"""
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nano_study import mean_train, parse, steps_to  # noqa: E402

OUT = os.path.join(HERE, "bw_nanogpt_study.html")
STYLE = re.search(r"<style>.*?</style>", open(os.path.join(HERE, "bw_paper_vs_code.html")).read(), re.S).group(0)
LOGS = os.path.join(sys.argv[1], "nlp", "study", "logs")
R = {f[:-4]: parse(os.path.join(LOGS, f)) for f in os.listdir(LOGS) if f.endswith(".out")}

BASE = "s1-ln"
LN_SEEDS = ["s1-ln", "s3-ln-s1", "s3-ln-s2"]
BEST_SEEDS = ["s3-best-lr1.5e-3", "s4-best-lr1.5e-3-s1", "s4-best-lr1.5e-3-s2"]
LR2_SEEDS = ["s2-rm-nw-lr2e-3-ff0.8", "s3-best-s1", "s3-best-s2"]
D_LN_SEEDS = ["s3-d-ln", "s5-d-ln-s1", "s5-d-ln-s2"]
D_BEST_SEEDS = ["s4-d-ff0.4-m0.3", "s5-d-m0.3-s1", "s5-d-m0.3-s2"]
LN_MS, BW_MS = 13.94, 15.72  # ms / iter on one H100, alone, synchronized (nlp/study/logs/timing-*.out)
D10_LN = ["s6-d10k-ln-s1", "s6-d10k-ln-s2"]
D10_BW = ["s6-d10k-bw-s1", "s6-d10k-bw-s2"]


def rel(name, base=BASE):
    r = R.get(name)
    if r is None or not r["ev"]:
        return None
    upto = max(r["ev"])
    return 100 * (mean_train(r["ev"], upto) / mean_train(R[base]["ev"], upto) - 1)


def cell(v, status=""):
    if v is None:
        return '<td class="num">&mdash;</td>'
    txt = f"{v:+.1f}%".replace("-", "&minus;")
    cls = " better" if v < 0 and not status else ""
    note = f' <span class="rng">({status})</span>' if status else ""
    return f'<td class="num{cls}">{txt}{note}</td>'


def status(name):
    r = R[name]
    if r["abort"]:
        return f"diverged, stopped at {r['abort']}"
    if max(r["ev"]) < 5000:
        return f"stopped at {max(r['ev'])}"
    return ""


# question, rows (label, run name, marker of the chosen value), conclusion
STUDY = [
    ("Mode (statistics in the stored buffers)", [
        ("<code>running_mean</code>, momentum 0.7", "s1-rm-m0.7", True),
        ("<code>leave_one_out</code> (= momentum 1)", "s1-loo", False),
        ("<code>calibrated</code>, 2 calibration batches, gradient weight 0.7", "s2-cal-m0.7-nb2", False),
        ("<code>calibrated</code>, default (10 batches, boost 10)", "s1-cal-nb10", False),
     ], "<code>running_mean</code>. With renorm the modes differ only in what the buffers hold; "
        "<code>leave_one_out</code> is <code>running_mean</code> with momentum 1. "
        "<code>calibrated</code> at best ties the baseline at 2.5&ndash;7&times; the cost: drop it."),
    ("Momentum (no warmup)", [
        ("0.5", "s2-rm-nw-m0.5", False), ("0.7", "s1-rm-nowarm", True),
        ("0.85", "s2-rm-nw-m0.85", False), ("1.0 (<code>leave_one_out</code>)", "s1-loo", False),
     ], "0.7: the buffer is 70% the last batch. Less history is worse, but some history helps."),
    ("Warmup (diagonal whitening for the first 250 steps)", [
        ("on (<code>diag</code>)", "s1-rm-m0.7", False), ("off", "s1-rm-nowarm", True),
        ("on, best recipe", "s3-best-warm", False), ("off, best recipe", "s2-rm-nw-lr2e-3-ff0.8", True),
     ], "Off. With renorm the forward pass already uses stored statistics, so the diagonal start only delays the whitening."),
    ("Gradient boost (<code>bw_grad_scale</code>)", [
        ("<code>running_mean</code>: 0.5", "s1-rm-gb0.5", False), ("1", "s1-rm-m0.7", True),
        ("1.43 (= 1/momentum)", "s1-rm-gb1.43", False), ("3", "s1-rm-gb3", False),
        ("<code>leave_one_out</code>: 0.5", "s1-loo-gb0.5", False), ("1", "s1-loo", True),
        ("2", "s1-loo-gb2", False),
        ("<code>calibrated</code>: 1 (weight 0.1)", "s1-cal-nb10-gb1", False),
        ("10 (default)", "s1-cal-nb10", False),
     ], "No boost. The current batch's natural gradient weight (momentum for <code>running_mean</code>, 1 for "
        "<code>leave_one_out</code>) is best; scaling it up diverges in every mode, scaling it down is worse."),
    ("Depth (which blocks get BW)", [
        ("all 6", "s1-rm-m0.7", True), ("first 1", "s1-rm-L1", False), ("first 2", "s1-rm-L2", False),
        ("first 3", "s1-rm-L3", False), ("last 3", "s1-rm-last3", False),
        ("first 2, best recipe", "s2-rm-nw-lr2e-3-L2", False),
     ], "All blocks. Unlike GPT-2, nanoGPT gains from BW at every depth."),
    ("Site", [
        ("MLP input, BW &rarr; LayerNorm (current)", "s1-rm-m0.7", True),
        ("MLP and attention inputs", "s1-rm-both", False),
        ("attention input only", "s1-rm-attn", False),
        ("MLP input, no LayerNorm after BW", "s1-rm-noln", False),
     ], "MLP input with the LayerNorm kept. BW on the attention input hurts."),
    ("Group size and <code>fix_factor</code>", [
        ("group 384, ff 0.9", "s1-rm-m0.7", False), ("group 384, ff 0.8", "s1-rm-ff0.8", False),
        ("group 384, ff 0.6", "s1-rm-ff0.6", False), ("group 128, ff 0.9", "s1-rm-gs128", False),
        ("best recipe, ff 0.8", "s2-rm-nw-lr2e-3-ff0.8", True), ("best recipe, ff 0.7", "s3-best-ff0.7", False),
        ("best recipe, group 192", "s2-rm-nw-lr2e-3-gs192", False),
     ], "Full width (384), ff 0.8."),
    ("Learning rate", [
        ("LayerNorm 5e-4", "s2-ln-lr5e-4", False), ("LayerNorm 1e-3 (baseline)", "s1-ln", True),
        ("LayerNorm 1.5e-3", "s2-ln-lr1.5e-3", False), ("LayerNorm 2e-3", "s1-ln-lr2e-3", False),
        ("BW 1e-3 (ff 0.9)", "s1-rm-nowarm", False), ("BW 1.5e-3 (ff 0.8)", "s3-best-lr1.5e-3", True),
        ("BW 2e-3 (ff 0.8)", "s2-rm-nw-lr2e-3-ff0.8", False), ("BW 2.5e-3 (ff 0.8)", "s3-best-lr2.5e-3", False),
        ("BW 3e-3", "s2-rm-nw-lr3e-3", False),
     ], "BW trains well at 1.5&ndash;2&times; the baseline's learning rate, where LayerNorm gets worse; "
        "the baseline is at its own best (1e-3). 2.5e-3 is already past BW's edge, so 1.5e-3 is the safe choice."),
]


def study_table():
    out = []
    for q, rows, concl in STUDY:
        rows = [r for r in rows if r[1] in R]
        for i, (label, name, chosen) in enumerate(rows):
            lab = f"<b>{label}</b>" if chosen else label
            first = (f'<td rowspan="{len(rows)}">{q}</td>' if i == 0 else "")
            last = (f'<td rowspan="{len(rows)}">{concl}</td>' if i == 0 else "")
            out.append(f"<tr>{first}<td>{lab}</td>{cell(rel(name), status(name))}{last}</tr>")
    return "\n".join(out)


def seed_metrics(names, low=0.1, last=5000, high=1.0):
    names = [n for n in names if n in R and last in R[n]["ev"]]
    a = np.array([[mean_train(R[n]["ev"], last), R[n]["ev"][last][0], steps_to(R[n]["ev"], high),
                   steps_to(R[n]["ev"], low), min(v for _, v in R[n]["ev"].values())] for n in names])
    return names, a


def seeds_table(groups, base_names, low=0.1, last=5000, high=1.0):
    rows = []
    _, base = seed_metrics(base_names, low, last, high)
    for label, names, ms in groups:
        n, a = seed_metrics(names, low, last, high)
        if not n:
            continue
        m, lo, hi = a.mean(0), a.min(0), a.max(0)
        cells = []
        for j, f in enumerate((".3f", ".4f", ".0f", ".0f", ".3f")):
            d = 100 * (m[j] / base.mean(0)[j] - 1)
            is_base = names is base_names
            dtxt = "" if is_base else f" ({d:+.0f}%)".replace("-", "&minus;")
            better = not is_base and d < 0 and j < 4
            cells.append(f'<td class="num{" better" if better else ""}">{m[j]:{f}}{dtxt} '
                         f'<span class="rng">{lo[j]:{f}}&ndash;{hi[j]:{f}}</span></td>')
        rows.append(f"<tr><td>{label}</td><td class=num>{len(n)}</td><td class=num>{ms}</td>{''.join(cells)}</tr>")
    return "\n".join(rows)


def final_table():
    return seeds_table([
        ("LayerNorm, lr 1e-3 (baseline)", LN_SEEDS, f"{LN_MS:.1f}"),
        ("<b>BW, lr 1.5e-3 (recommended)</b>", BEST_SEEDS, f"{BW_MS:.1f}"),
        ("BW, lr 2e-3", LR2_SEEDS, f"{BW_MS:.1f}"),
    ], LN_SEEDS)


def dropout_table():
    return seeds_table([
        ("LayerNorm, lr 1e-3 (vanilla nanoGPT)", D_LN_SEEDS, f"{LN_MS:.1f}"),
        ("<b>BW, momentum 0.3, ff 0.4, lr 2e-3</b>", D_BEST_SEEDS, f"{BW_MS:.1f}"),
    ], D_LN_SEEDS, low=0.7)


def dropout_10k_table():
    return seeds_table([
        ("LayerNorm, lr 1e-3", D10_LN, f"{LN_MS:.1f}"),
        ("LayerNorm, lr 2e-3", ["s6-d10k-ln-lr2e-3"], f"{LN_MS:.1f}"),
        ("<b>BW, momentum 0.3, ff 0.4, lr 2e-3</b>", D10_BW, f"{BW_MS:.1f}"),
    ], D10_LN, low=0.3, last=10000, high=0.5)


def catch_up(ln, bw, last):
    """Step at which BW's seed-mean train loss first reaches LayerNorm's seed-mean final train loss."""
    target = np.mean([R[n]["ev"][last][0] for n in ln])
    steps = sorted(set.intersection(*(set(R[n]["ev"]) for n in bw)))
    st = steps_to({s: (np.mean([R[n]["ev"][s][0] for n in bw]), 0) for s in steps}, target)
    return (f"BW (best) reaches LayerNorm's final train loss ({target:.3f}) at step {st:.0f}, "
            f"{100 * (1 - st / last):.0f}% fewer steps ({last / st:.2f}&times; faster per step; "
            f"at {BW_MS / LN_MS:.2f}&times; the cost per step, about {BW_MS / LN_MS * st / last:.2f}&times; LayerNorm's wall-clock time).")


def wall_table():
    """Wall-clock time to LayerNorm's final train loss, both runs with the same hyperparameters."""
    rows = []
    for label, ln, bw in (("1e-3 (nanoGPT default)", "s1-ln", "h-lr1e-3"),
                          ("1.5e-3", "s2-ln-lr1.5e-3", "f-ln0-fused")):
        a, b = R[ln]["ev"], R[bw]["ev"]
        t = a[5000][0]
        st = steps_to(b, t)
        lt, bt = 5000 * LN_MS / 1e3, st * BW_MS / 1e3
        rows.append(f"<tr><td>{label}</td><td class=num>{t:.4f}</td><td class=num>{b[5000][0]:.4f}</td>"
                    f"<td class=num>{rel(bw, ln):+.1f}%</td><td class=num>{st:.0f}</td>"
                    f"<td class=num>{lt:.1f} s</td><td class=num>{bt:.1f} s ({100 * (bt / lt - 1):+.1f}%)</td></tr>")
    return "\n".join(rows)


def gap_table(ln, bw, steps):
    out = []
    for st in steps:
        a = np.mean([R[n]["ev"][st][0] for n in ln])
        b = np.mean([R[n]["ev"][st][0] for n in bw])
        out.append(f"<tr><td class=num>{st}</td><td class=num>{a:.3f}</td><td class=num>{b:.3f}</td>"
                   f"{cell(100 * (b / a - 1))}</tr>")
    return "\n".join(out)


def dropout_variants():
    rows = []
    for label, name in (("LayerNorm, lr 2e-3", "s3-d-ln-lr2e-3"),
                        ("BW dropout-0 recipe (momentum 0.7, ff 0.8, lr 2e-3)", "s3-d-best"),
                        ("momentum 0.7, ff 0.4", "s3-d-best-ff0.4"),
                        ("momentum 0.7, ff 0.2", "s4-d-ff0.2"),
                        ("momentum 0.3, ff 0.8", "s4-d-ff0.8-m0.3"),
                        ("<b>momentum 0.3, ff 0.4</b>", "s4-d-ff0.4-m0.3"),
                        ("momentum 0.1, ff 0.4", "s5-d-m0.1"),
                        ("momentum 0.3, ff 0.4, lr 1.5e-3", "s5-d-m0.3-lr1.5e-3"),
                        ("momentum 0.7, ff 0.4, lr 1e-3", "s4-d-ff0.4-lr1e-3")):
        if name in R and R[name]["ev"]:
            rows.append(f"<tr><td>{label}</td>{cell(rel(name, 's3-d-ln'), status(name))}</tr>")
    return "\n".join(rows)


def ablation_table():
    rows = []
    for label, name in (("LayerNorm", "s1-ln"),
                        ("<b>best recipe</b> (full whitening gradient, ff 0.8; whitening-matrix cache on)", "a1-cache"),
                        ("gradient through the batch mean only", "a1-sg-mean"),
                        ("no gradient through batch statistics (fixed linear map)", "a1-sg-none"),
                        ("no decorrelation: per-channel standardization (ff 0)", "a1-ff0"),
                        ("per-channel standardization, no statistics gradient", "a1-ff0-sg-none"),
                        ("no shrinkage: exact whitening (ff 1)", "a1-ff1")):
        if name not in R:
            continue
        c = R[name]["cond"].get("mlp_in", {})
        ctxt = "".join(f"<td class=num>{c[s]:.0f}</td>" if s in c else "<td class=num>&mdash;</td>" for s in (250, 1000))
        rows.append(f"<tr><td>{label}</td>{cell(rel(name), status(name))}{ctxt}</tr>")
    return "\n".join(rows)


def token_cv(name, step):
    m = re.search(rf"^step {step}: bw .*token_norm_cv in ([\d.]+) out ([\d.]+)",
                  open(os.path.join(LOGS, name + ".out")).read(), re.M)
    return float(m.group(2)) if m else None


def postnorm_table():
    rows = []
    for label, name, mlp_in in (("LayerNorm only (baseline)", "s1-ln", "LN(x)"),
                                ("<b>BW &rarr; LayerNorm</b> (current; two runs)", "c-ln", "LN(BW(x))"),
                                ("BW &rarr; LayerNorm without gain and bias", "c-ln0", "LN<sub>0</sub>(BW(x))"),
                                ("BW &rarr; RMSNorm (per-token scale only)", "c-rms", "RMS(BW(x))"),
                                ("LayerNorm &rarr; BW", "c-lnbefore", "BW(LN(x))"),
                                ("BW only", "c-none", "BW(x)"),
                                ("BW only, lr 1e-3", "c-none-lr1e-3", "BW(x)")):
        if name not in R:
            continue
        v = rel(name)
        txt = cell(v, status(name))
        if name == "c-ln":
            txt = (f'<td class="num better">{v:+.1f}% / {rel("a1-cache"):+.1f}%</td>').replace("-", "&minus;")
        cv = token_cv(name, 250) if name != "s1-ln" else None
        cvtxt = f"<td class=num>{cv:.2f}</td>" if cv is not None else "<td class=num>&mdash;</td>"
        rows.append(f"<tr><td>{label}</td><td><code>{mlp_in}</code></td>{txt}{cvtxt}</tr>")
    return "\n".join(rows)


def push_table():
    rows = []
    for label, name in (("<b>best recipe</b> (ff 0.8, diagonal target, lr 1.5e-3, warmup 100)", "a1-cache"),
                        ("covariance gradient &times;1.15", "b-gb1.15"),
                        ("ff 0.85", "b-ff0.85"), ("ff 0.9", "b-ff0.9"),
                        ("shrink toward the identity, ff 0.8", "b-id0.8"),
                        ("shrink toward the identity, ff 0.9", "b-id0.9"),
                        ("lr 2e-3, learning-rate warmup 300", "b-lr2e-3-wu300")):
        if name in R:
            rows.append(f"<tr><td>{label}</td>{cell(rel(name), status(name))}</tr>")
    return "\n".join(rows)


def cond_table():
    rows = []
    for label, name in (("LayerNorm", "s1-ln"), ("BW, warmup on", "s1-rm-m0.7"),
                        ("BW, warmup off", "s1-rm-nowarm"), ("BW <code>leave_one_out</code>", "s1-loo"),
                        ("BW group 128 (worse)", "s1-rm-gs128"), ("BW best recipe", "s3-best-lr1.5e-3")):
        s = open(os.path.join(LOGS, name + ".out")).read()
        cells = []
        for st in (250, 1000, 5000):
            m = re.search(rf"^step {st}: cond mlp_in [\d.e+]+ \[(.*)\]", s, re.M)
            v = [float(x) for x in m.group(1).split(",")]
            cells.append(f"<td class=num>{v[0]:.0e}</td><td class=num>{math.exp(np.mean(np.log(v[1:]))):.0f}</td>")
        rows.append(f"<tr><td>{label}</td>{''.join(cells)}{cell(rel(name))}</tr>")
    return "\n".join(rows)


COV_ERR = json.load(open(os.path.join(sys.argv[1], "nlp", "study", "cov_error.json")))
BLOCK_LN = "s2-ln-lr1.5e-3"
BLOCK_FULL = ["i-nschol10", "i-nschol10-s1", "i-nschol10-s2"]


def block_sweep_table():
    """Train loss of the small-block runs (ns_chol, lr 1.5e-3, momentum 0.7) against LayerNorm and one group."""
    steps = (500, 1000, 1750, 5000)
    ln = R[BLOCK_LN]["ev"]
    rows = [(f"LayerNorm", [ln[s][0] for s in steps], "")]
    rows.append(("<b>One group of 384, ff 0.8 (recipe, 3 seeds)</b>",
                 [np.mean([R[n]["ev"][s][0] for n in BLOCK_FULL]) for s in steps], ""))
    for gs, ffs in ((64, ("0.9", "1.0")), (32, ("0.8", "0.9", "0.95", "1.0")), (16, ("0.9", "1.0"))):
        for ff in ffs:
            ev = R[f"k-gs{gs}-ff{ff}"]["ev"]
            last = max(ev)
            rows.append((f"Blocks of {gs}, ff {ff}", [ev[s][0] if s in ev else None for s in steps],
                         "" if last == 5000 else f"stopped at {last}"))
    out = []
    for label, vals, note in rows:
        cells = "".join(f"<td class=num>{v:.3f}</td>" if v is not None else "<td class=num>&ndash;</td>" for v in vals)
        out.append(f"<tr><td>{label}</td>{cells}<td>{note}</td></tr>")
    return "\n".join(out)


def cov_error_table(step="1000", est="ema"):
    rows = []
    for c in (8, 16, 32, 64, 128, 192, 384):
        v = COV_ERR[step][f"{est}/{c}"]
        rows.append(f"<tr{' class=baseline' if c == 384 else ''}><td class=num>{c}</td>"
                    f"<td class=num>{v['frob_pred']:.2f}</td><td class=num>{v['frob']:.2f}</td>"
                    f"<td class=num>{v['spec']:.3f}</td><td class=num>{v['spec_pred']:.3f}</td>"
                    f"<td class=num>{v['white']:.2f}</td><td class=num>{v['white_blk']:.2f}</td>"
                    f"<td class=num>{max(0.0, v['white'] - v['white_blk']):.3f}</td>"
                    f"<td class=num>{v['cond']:.3g}</td><td class=num>{v['snd']:.3f}</td></tr>")
    return "\n".join(rows)


def chart():
    W, H, L, Rm, T, B = 760, 280, 56, 16, 16, 40
    ylim = 30
    xs = lambda i: L + (W - L - Rm) * i / 5000
    ys = lambda v: T + (H - T - B) * (ylim - max(-ylim, min(ylim, v))) / (2 * ylim)
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Train loss relative to LayerNorm">']
    for v in range(-ylim, ylim + 1, 10):
        g.append(f'<line x1="{L}" x2="{W - Rm}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" stroke="#d1d9e0"/>')
        g.append(f'<text x="{L - 6}" y="{ys(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#59636e">{v:+d}%</text>')
    g.append(f'<line x1="{xs(0)}" x2="{xs(5000)}" y1="{ys(0):.1f}" y2="{ys(0):.1f}" stroke="#000" stroke-width="2.5"/>')
    for i in range(0, 5001, 1000):
        g.append(f'<text x="{xs(i):.1f}" y="{H - B + 16}" text-anchor="middle" font-size="11" fill="#59636e">{i}</text>')
    g.append(f'<text x="{(L + W - Rm) / 2}" y="{H - 6}" text-anchor="middle" font-size="12">Iteration</text>')
    ln = {st: np.mean([R[n]["ev"][st][0] for n in LN_SEEDS if n in R and st in R[n]["ev"]]) for st in range(250, 5001, 250)}
    legend = ['<span><i style="background:#000"></i>LayerNorm (0%)</span>']
    for label, names, color in (("BW, renorm default (warmup on, lr 1e-3)", ["s1-rm-m0.7"], "#afb8c1"),
                                ("BW, warmup off", ["s1-rm-nowarm"], "#0969da"),
                                ("BW best recipe (3 seeds)", BEST_SEEDS, "#1a7f37")):
        names = [n for n in names if n in R]
        pts = []
        for st in range(250, 5001, 250):
            v = [R[n]["ev"][st][0] for n in names if st in R[n]["ev"]]
            if v:
                pts.append(f"{xs(st):.1f},{ys(100 * (np.mean(v) / ln[st] - 1)):.1f}")
        g.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>')
        legend.append(f'<span><i style="background:{color}"></i>{label}</span>')
    g.append("</svg>")
    return '<div class="legend-line">' + "".join(legend) + "</div>\n" + "\n".join(g)


def curves(lines, ymin, ymax, ticks, label, xmax=5000, kinds=(0, 1), W=760, title="", legend_html=True, xmin=0):
    """Learning curves on a log y axis: train loss solid, val loss dashed, mean over each run group.
    kinds: 0 = train, 1 = val; with one kind every line is solid."""
    H, L, Rm, T, B = 320, 56, 16, 16 + (18 if title else 0), 40
    xs = lambda i: L + (W - L - Rm) * (i - xmin) / (xmax - xmin)
    ys = lambda v: T + (H - T - B) * (math.log(ymax) - math.log(min(ymax, max(ymin, v)))) / (math.log(ymax) - math.log(ymin))
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{label}">']
    if title:
        g.append(f'<text x="{(L + W - Rm) / 2}" y="16" text-anchor="middle" font-size="13" font-weight="600">{title}</text>')
    for v in ticks:
        g.append(f'<line x1="{L}" x2="{W - Rm}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" stroke="#d1d9e0"/>')
        g.append(f'<text x="{L - 6}" y="{ys(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#59636e">{v:g}</text>')
    for i in range(xmin, xmax + 1, (xmax - xmin) // (3 if xmin else 5)):
        g.append(f'<text x="{xs(i):.1f}" y="{H - B + 16}" text-anchor="middle" font-size="11" fill="#59636e">{i}</text>')
    g.append(f'<text x="{(L + W - Rm) / 2}" y="{H - 6}" text-anchor="middle" font-size="12">Iteration</text>')
    g.append(f'<text x="14" y="{(T + H - B) / 2}" text-anchor="middle" font-size="12" '
             f'transform="rotate(-90 14 {(T + H - B) / 2})">Loss (log scale)</text>')
    legend = []
    for name, names, color in lines:
        names = [n for n in names if n in R]
        steps = sorted(st for st in set.intersection(*(set(R[n]["ev"]) for n in names)) if st >= xmin)
        for k, dash in ((0, ""), (1, ' stroke-dasharray="6 4"')):
            if k not in kinds:
                continue
            dash = dash if len(kinds) > 1 else ""
            pts = " ".join(f"{xs(st):.1f},{ys(np.mean([R[n]['ev'][st][k] for n in names])):.1f}" for st in steps)
            g.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash} points="{pts}"/>')
        legend.append(f'<span><i style="background:{color}"></i>{name}</span>')
    if len(kinds) > 1:
        legend.append('<span>solid = train, dashed = val</span>')
    g.append("</svg>")
    return ('<div class="legend-line">' + "".join(legend) + "</div>\n" if legend_html else "") + "\n".join(g)


def curves_nodrop():
    return curves([("LayerNorm, lr 1e-3 (3 seeds)", LN_SEEDS, "#000"),
                   ("BW, same lr 1e-3, ff 0.9 (1 seed)", ["s1-rm-nowarm"], "#0969da"),
                   ("BW best recipe, lr 1.5e-3 (3 seeds)", BEST_SEEDS, "#1a7f37")],
                  0.05, 5, (0.05, 0.1, 0.2, 0.5, 1, 2, 4), "Learning curves, dropout 0")


def curves_drop10k():
    return curves([("LayerNorm, lr 1e-3 (2 seeds)", D10_LN, "#000"),
                   ("LayerNorm, lr 2e-3 (1 seed)", ["s6-d10k-ln-lr2e-3"], "#afb8c1"),
                   ("BW, momentum 0.3, ff 0.4, lr 2e-3 (2 seeds)", D10_BW, "#1a7f37")],
                  0.15, 5, (0.2, 0.3, 0.5, 1, 1.5, 2, 4), "Learning curves, dropout 0.2, 10k steps", xmax=10000)


def cond_corr(step):
    """Spearman rank correlation, over completed dropout-0 runs, between the
    MLP-input condition number (geometric mean over layers) and mean train loss."""
    names = [n for n, r in R.items() if "-d-" not in n and not n.startswith(("timing", "mps"))
             and 5000 in r["ev"] and step in r["cond"].get("mlp_in", {})]
    c = np.log([R[n]["cond"]["mlp_in"][step] for n in names])
    m = [mean_train(R[n]["ev"]) for n in names]
    rk = lambda a: np.argsort(np.argsort(a))
    return np.corrcoef(rk(c), rk(m))[0, 1], len(names)


def pct(names, base_names, j=0, low=0.1):
    return 100 * (seed_metrics(names, low)[1].mean(0)[j] / seed_metrics(base_names, low)[1].mean(0)[j] - 1)


TLDR = f"""<b>Summary.</b> Causal BW gives a clear, seed-robust gain over LayerNorm on nanoGPT, larger than before the leak fix.
<ul>
  <li><b>No dropout:</b> {-pct(BEST_SEEDS, LN_SEEDS):.0f}% lower mean train loss and {-pct(BEST_SEEDS, LN_SEEDS, 1):.0f}% lower final train loss
  on every seed; loss 0.1 is reached {-pct(BEST_SEEDS, LN_SEEDS, 3):.0f}% sooner. Validation is unchanged. Before this study the causal version gave 8%; the leaky one 13%.</li>
  <li><b>Vanilla nanoGPT (dropout 0.2):</b> {-pct(D_BEST_SEEDS, D_LN_SEEDS, low=0.7):.0f}% lower mean and {-pct(D_BEST_SEEDS, D_LN_SEEDS, 1, 0.7):.0f}% lower final train loss on every seed, validation tied. Over 10k steps the final gain grows to &minus;18% (2 seeds). Before the fix the best BW setting was 2% ahead, with the leak.</li>
  <li><b>Recipe:</b> renorm with shared statistics, <code>running_mean</code>, full width (group 384), no warmup, no gradient boost, BW on every MLP input followed by a LayerNorm without gain or bias (applied inside BW), and a higher learning rate (BW 1.5e-3; LayerNorm's best is 1e-3).
  No dropout: momentum 0.7, <code>fix_factor</code> 0.8. Dropout 0.2: more history and shrinkage, momentum 0.3, <code>fix_factor</code> 0.4, lr 2e-3.</li>
  <li><b>Cost:</b> 1.13&times; per iteration (15.7 against 13.9 ms, down from 27.7 with exact speedups). With the same hyperparameters for both, BW reaches LayerNorm's final loss in 10&ndash;13% fewer steps, so in wall-clock time it is about even (&minus;2% to +1%).
  Whitening with <b>ns_chol</b> (Newton&ndash;Schulz forward, Cholesky backward) needs fewer steps at the same cost: &minus;4.7% wall-clock time against +0.1% for Cholesky (3 seeds each), see <a href="bw_ns_chol.html">bw_ns_chol.html</a>.</li>
  <li><b>GPT-2 (124M, 5000 steps):</b> BW is ahead at every step but only by 0.03&ndash;0.04 train loss (about 7% fewer steps), at both lr 6e-4 and 1.2e-3; at 1.14&times; per iteration it does not yet win in wall-clock time.</li>
  <li><b>OpenWebText, 12&times;768 (no overfitting):</b> with fix factor 0.95, BW lowers final train and validation loss by about 0.035 at LayerNorm's best learning rate (3 seeds each), needs about 13% fewer steps, and wins about 7% in wall-clock time (1.07&times; per iteration). It also keeps training at lr 2e-3, where LayerNorm breaks. <a href="#owt">Section below</a>.</li>
  <li><b>Dropped:</b> <code>calibrated</code> (ties LayerNorm at 2.5&ndash;7&times; the cost), warmup, gradient boost (diverges above 1), BW on the attention input, BW without the following LayerNorm.</li>
</ul>
<p>Commands: <code>--normalization_type=full_bw --bw_renorm=True --bw_renorm_stats=batch --batch_center_mode=running_mean --bw_group_size=384 --bw_warmup=none --bw_momentum=0.7 --bw_fix_factor=0.8 --learning_rate=1.5e-3</code>
(dropout 0.2: <code>--bw_momentum=0.3 --bw_fix_factor=0.4 --learning_rate=2e-3</code>). About 2.9 GPU-hours for 61 runs, using CUDA MPS to run 4&ndash;6 per GPU.</p>"""

r250, n250 = cond_corr(250)
r5k, _ = cond_corr(5000)
COND_TEXT = f"""<ul class="summary">
  <li><b>BW conditions the MLP input much better early on:</b> 10&ndash;30&times; better than LayerNorm at step 250 and 4&ndash;14&times; at step 1000 (layers 1&ndash;5). By step 5000 LayerNorm has caught up, and the best recipe, with its higher learning rate, ends <i>worse</i> conditioned than LayerNorm while training best.</li>
  <li><b>Layer 0 stays very ill-conditioned</b> (10<sup>3</sup>&ndash;10<sup>6</sup>) in every model: its input is the token plus position embedding of a 65-symbol vocabulary, and the whitening shrinkage (<code>fix_factor</code>) caps how much BW can lift its smallest directions.</li>
  <li><b>As a predictor it works early and within one knob.</b> Across {n250} runs, the rank correlation between MLP-input condition number and mean train loss is {r250:+.2f} at step 250 and {r5k:+.2f} at step 5000, matching a gain that comes from early training. Within group size and <code>fix_factor</code>, worse conditioning means worse loss (group 128: about 10<sup>5</sup> at step 250, the worst completed BW run). Across modes and learning rates it misleads: <code>leave_one_out</code> conditions best and trains worse than <code>running_mean</code>.</li>
</ul>"""

DROPOUT_TEXT = """<ul class="summary">
  <li><b>Dropout needs more history and more shrinkage.</b> The dropout-0 recipe is 6.5% worse here. Dropout makes each batch's covariance noisy, so the buffer has to average more batches (momentum 0.3 instead of 0.7) and the off-diagonals need stronger shrinkage (<code>fix_factor</code> 0.4 instead of 0.8). Either change alone is not enough.</li>
  <li><b>The higher learning rate still matters</b> (lr 1e-3: +2.7%), and LayerNorm does not gain from it (&minus;1.2%, within noise).</li>
</ul>"""

DROPOUT10K_TEXT = """<ul class="summary">
  <li><b>The longer run doubles the final gain:</b> &minus;18% final train loss on both seeds (0.175 against 0.213), against &minus;10% at 5k. Loss 0.3 is reached about 600 steps sooner.</li>
  <li><b>Most of the gain comes while the learning rate decays.</b> The gap is &minus;1 to &minus;2% for the first 4000 steps, then grows to &minus;17% by step 8000 and holds. The absolute gap peaks around step 7000&ndash;8000 (0.047) and shrinks slightly by 10k (0.038), so an even longer run is unlikely to widen the relative gain much.</li>
  <li><b>It is not the learning rate:</b> LayerNorm at 2e-3 ends level with LayerNorm at 1e-3 (0.213).</li>
  <li><b>Validation:</b> the best validation loss is tied (about 1.46 for all). After that, every model overfits; BW overfits more (final val 2.38 against 2.27).</li>
</ul>"""

_b, _r = COV_ERR["1000"]["batch/384"], COV_ERR["1000"]["ema/384"]
V_EFF = COV_ERR["1000"]["tokens_per_batch"] * (_b["frob_pred"] / _b["frob"]) ** 2
PER_CH = V_EFF / 0.7 / 384  # effective samples per channel in one running-average window
BLOCK_TEXT = f"""<ul class="summary">
  <li><b>The paper's error formula has the right shape, but the threshold rule it implies does not fit.</b> The measured absolute error grows linearly in the block size, as
  $\\sqrt{{c^2/2V}}$ predicts, and is about {_b["frob"] / _b["frob_pred"]:.1f}&times; the prediction: tokens of one sequence are correlated, so a batch of
  {COV_ERR["1000"]["tokens_per_batch"]:,} tokens is worth about {V_EFF:,.0f} independent ones. By that error, a full 384-channel block ({_r["frob"]:.1f} for the running average) is far above any $e_{{\\max}} &lt; 1$,
  and the rule would forbid it. Yet it is the best block size for training.</li>
  <li><b>Measured relative to the covariance, the error is small and flat in the block size</b>: {COV_ERR["1000"]["ema/16"]["spec"]:.3f} for blocks of 16 and {_r["spec"]:.3f} for 384.
  The absolute error grows with $c$ because it sums more entries, but the error per entry is the same for every block size, and the covariance itself grows at least as fast.
  The isotropic bound $2\\sqrt{{c/V}}$ overestimates it, because these covariances are dominated by a few strong directions.</li>
  <li><b>What a block size really trades off: correlations dropped against estimation noise.</b> After whitening with blocks of 32, the output covariance is
  {COV_ERR["1000"]["ema/32"]["white"]:.1f} (RMS, per channel) away from white, and {COV_ERR["1000"]["ema/32"]["white_blk"]:.1f} of that remains with the <i>exact</i> covariance blocks: almost all of it is the
  cross-block correlation a block-diagonal estimate ignores. With one block of 384 there is no such term, and estimation noise leaves {_r["white"]:.2f}; condition number
  {_r["cond"]:.1f} against {COV_ERR["1000"]["ema/32"]["cond"]:.3g}. Below 384 the dropped correlations dominate (at 192: {COV_ERR["1000"]["ema/192"]["white_blk"]:.2f} from dropped correlations, {COV_ERR["1000"]["ema/192"]["white"] - COV_ERR["1000"]["ema/192"]["white_blk"]:.2f} from noise),
  and the noisiest choice, one block of 384, still ends closest to white. Steps 250, 1000 and 5000 give the same ordering.</li>
  <li><b>Stochasticity grows with the block size, as the literature reports, but stays small:</b> SND rises from {COV_ERR["1000"]["ema/16"]["snd"]:.3f} (16) to {_r["snd"]:.3f} (384) per
  unit-variance output channel. This is the effect behind the advice to use groups. Here it is the smaller of the two terms.</li>
  <li><b>Consequence for the paper:</b> choose the block size from the trade-off (whiteness of the output, or SND against conditioning), not from an absolute error threshold.
  Small blocks remain a compute saving for large $C$, and may still win where the correlations are mostly local to channel groups; that is a property of the
  activations, and has to be measured per model, not assumed.</li>
</ul>"""

O12_LN = ["o12-ln-lr6e-4", "o12-ln-lr6e-4-s1", "o12-ln-lr6e-4-s2"]
O12_BEST = ["p12-ff0.95", "p12-ff0.95-s1", "p12-ff0.95-s2"]
O12_STEPS = (500, 1000, 2000, 3000, 5000)


def o12_ref(k, st=5000):
    return np.mean([R[n]["ev"][st][k] for n in O12_LN])


def o12_cells(names):
    """Train-loss gap to LayerNorm (mean of 3 seeds) at O12_STEPS, then final val gap; mean over names."""
    out = []
    for st, k in [(s, 0) for s in O12_STEPS] + [(5000, 1)]:
        v = [R[n]["ev"][st][k] - o12_ref(k, st) for n in names if st in R[n]["ev"]]
        if len(v) < len(names) or any(math.isnan(x) for x in v):
            out.append("<td class=num>&ndash;</td>")
            continue
        rng = f' <span class="rng">({min(v):+.3f} to {max(v):+.3f})</span>'.replace("-", "&minus;") if len(v) > 1 else ""
        cls = " better" if np.mean(v) < -0.005 else ""
        out.append(f'<td class="num{cls}">{np.mean(v):+.3f}{rng}</td>'.replace("-", "&minus;", 1))
    return "".join(out)


def o12_table(rows):
    out = []
    for label, names in rows:
        names = [n for n in names if n in R]
        r = R[names[0]]
        note = f' <span class="rng">(diverged: NaN, stopped at {r["abort"]})</span>' if r["abort"] else ""
        out.append(f"<tr><td>{label}{note}</td><td class=num>{len(names)}</td>{o12_cells(names)}</tr>")
    return "\n".join(out)


def o12_ff_table():
    rows = [(f"fix factor {ff}" + (" (recipe B)" if ff == "0.4" else ""), names) for ff, names in (
        ("0.2", ["p12-ff0.2"]), ("0.4", ["o12-bwB-lr6e-4", "p12-B-s1"]), ("0.7", ["p12-ff0.7", "p12-ff0.7-s1"]),
        ("0.8", ["p12-ff0.8"]), ("0.9", ["p12-ff0.9"]), ("0.95", O12_BEST), ("0.98", ["p12-ff0.98"]), ("1.0", ["p12-ff1.0"]))]
    rows[5] = ("<b>fix factor 0.95</b>", O12_BEST)
    return o12_table(rows)


def o12_knob_table():
    return o12_table([
        ("<b>fix factor 0.95, first 6 blocks, momentum 0.3, one group of 768</b>", O12_BEST),
        ("&nbsp;&nbsp;BW in the first 3 blocks", ["p12-ff0.95-L3"]),
        ("&nbsp;&nbsp;BW in the first 4 blocks", ["p12-ff0.95-L4"]),
        ("&nbsp;&nbsp;BW in the first 9 blocks", ["p12-ff0.95-L9"]),
        ("&nbsp;&nbsp;momentum 0.15", ["p12-ff0.95-mom0.15"]),
        ("&nbsp;&nbsp;momentum 0.6", ["p12-ff0.95-mom0.6"]),
        ("&nbsp;&nbsp;groups of 384", ["p12-ff0.95-g384"]),
        ("&nbsp;&nbsp;groups of 192", ["p12-ff0.95-g192"]),
        ("fix factor 0.7, BW also on the attention input", ["p12-ff0.7-both"]),
        ("fix factor 0.85, BW also on the attention input", ["p12-ff0.85-both"]),
        ("fix factor 0.7, BW in the first 3 blocks", ["p12-ff0.7-L3"]),
        ("fix factor 0.7, BW in the first 9 blocks", ["p12-ff0.7-L9"]),
        ("fix factor 0.4, BW in all 12 blocks", ["p12-L12"]),
        ("fix factor 0.4, BW in the first 3 blocks", ["p12-L3"]),
        ("fix factor 0.4, BW also on the attention input", ["p12-both"]),
        ("fix factor 0.4, momentum 0.1", ["p12-mom0.1"]),
        ("fix factor 0.4, momentum 0.6", ["p12-mom0.6"]),
        ("fix factor 0.4, RMSNorm after BW", ["p12-rms"]),
        ("fix factor 0.4, shrink toward the identity", ["p12-shrinkI"]),
    ])


def o12_datasets_table():
    rows = (("OpenWebText, 6&times;384", "o-ln-lr2e-3", "lr 2e-3", "o-bw-g2r-l3", "lr 1.5e-3, mom 0.3, ff 0.4, first 3 blocks, group 384"),
            ("enwik8, 6&times;384", "w8-ln-lr1.5e-3", "lr 1.5e-3", "w8-bw", "lr 1.5e-3, mom 0.7, ff 0.8, all blocks, group 384"),
            ("enwik8, 12&times;768", "w12-ln-lr6e-4", "lr 6e-4", "w12-bwB-lr6e-4", "recipe B, lr 6e-4"),
            ("OpenWebText, 12&times;768", "o12-ln-lr6e-4", "lr 6e-4", "o12-bwB-lr6e-4", "recipe B, lr 6e-4"))
    out = []
    for label, ln, lnlr, bw, bwcfg in rows:
        a, b = R[ln]["ev"][5000], R[bw]["ev"][5000]
        out.append(f"<tr><td>{label}</td><td class=num>{a[0]:.3f} / {a[1]:.3f} <span class=rng>({lnlr})</span></td>"
                   f"<td class=num>{b[0]:.3f} / {b[1]:.3f}</td><td>{bwcfg}</td></tr>")
    return "\n".join(out)


def o12_curves():
    """Train (left) and validation (right) learning curves side by side, same y axis."""
    lines = [("LayerNorm, lr 6e-4 (3 seeds)", O12_LN, "#000"),
             ("BW, fix factor 0.4 (recipe B, 2 seeds)", ["o12-bwB-lr6e-4", "p12-B-s1"], "#afb8c1"),
             ("BW, fix factor 0.95 (3 seeds)", O12_BEST, "#1a7f37")]
    legend = "".join(f'<span><i style="background:{c}"></i>{name}</span>' for name, _, c in lines)
    ticks = (4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7)
    panels = [curves(lines, 4.0, 4.7, ticks, f"{t} loss, 12x768 OpenWebText", kinds=(k,), W=460, title=f"{t} loss",
                     legend_html=False, xmin=2000) for k, t in ((0, "Train"), (1, "Validation"))]
    return (f'<div class="legend-line">{legend}</div>\n<div style="display:flex; gap:12px">'
            + "".join(f'<div style="flex:1; min-width:0">{p}</div>' for p in panels) + "</div>")


def o12_gap_chart():
    """Train and val loss of the best BW setting minus LayerNorm (3 seeds each), every 250 steps."""
    W, H, L, Rm, T, B = 760, 260, 56, 16, 16, 40
    lo, hi = -0.25, 0.05
    xs = lambda i: L + (W - L - Rm) * i / 5000
    ys = lambda v: T + (H - T - B) * (hi - max(lo, min(hi, v))) / (hi - lo)
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="BW minus LayerNorm loss">']
    for v in (-0.25, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05):
        g.append(f'<line x1="{L}" x2="{W - Rm}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" stroke="{"#000" if v == 0 else "#d1d9e0"}"'
                 f'{" stroke-width=2.5" if v == 0 else ""}/>')
        g.append(f'<text x="{L - 6}" y="{ys(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#59636e">{v:+.2f}</text>')
    for i in range(0, 5001, 1000):
        g.append(f'<text x="{xs(i):.1f}" y="{H - B + 16}" text-anchor="middle" font-size="11" fill="#59636e">{i}</text>')
    g.append(f'<text x="{(L + W - Rm) / 2}" y="{H - 6}" text-anchor="middle" font-size="12">Iteration</text>')
    legend = ['<span><i style="background:#000"></i>LayerNorm (0)</span>']
    for label, names, color in (("BW, fix factor 0.4 (recipe B, 2 seeds)", ["o12-bwB-lr6e-4", "p12-B-s1"], "#afb8c1"),
                                ("BW, fix factor 0.95 (3 seeds)", O12_BEST, "#1a7f37")):
        for k, dash in ((0, ""), (1, ' stroke-dasharray="6 4"')):
            pts = " ".join(f"{xs(st):.1f},{ys(np.mean([R[n]['ev'][st][k] for n in names]) - o12_ref(k, st)):.1f}"
                           for st in range(250, 5001, 250))
            g.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{dash} points="{pts}"/>')
        legend.append(f'<span><i style="background:{color}"></i>{label}</span>')
    legend.append("<span>solid = train, dashed = val</span>")
    g.append("</svg>")
    return '<div class="legend-line">' + "".join(legend) + "</div>\n" + "\n".join(g)


def o12_timing():
    p = os.path.join(LOGS, "timing-o12.out")
    t = {}
    if os.path.exists(p):
        for m in re.finditer(r"^(ln|bw)-\d\s+median ([\d.]+)", open(p).read(), re.M):
            t.setdefault(m[1], []).append(float(m[2]))
    return {k: float(np.median(v)) for k, v in t.items()}, t


O12_MS, O12_MS_ALL = o12_timing()
O12_REACH = [steps_to(R[n]["ev"], o12_ref(0)) for n in O12_BEST]
O12_GAP = [R[n]["ev"][5000][k] - o12_ref(k) for n in O12_BEST for k in (0, 1)]
O12_WALL = 100 * (np.mean(O12_REACH) * O12_MS["bw"] / (5000 * O12_MS["ln"]) - 1)
O12_TEXT = f"""<ul class="summary">
  <li><b>BW beats LayerNorm on a dataset that does not overfit, at LayerNorm's best learning rate, on train and validation alike.</b>
  Fix factor 0.95 lowers the final train loss by {-max(O12_GAP[0::2]):.3f}&ndash;{-min(O12_GAP[0::2]):.3f} and the final validation loss by
  {-max(O12_GAP[1::2]):.3f}&ndash;{-min(O12_GAP[1::2]):.3f} (3 seeds each), against a LayerNorm seed spread of 0.0006 in validation loss.
  BW is ahead at every evaluation and reaches LayerNorm's final train loss at step {min(O12_REACH):.0f}&ndash;{max(O12_REACH):.0f} of 5000
  ({100 * (1 - np.mean(O12_REACH) / 5000):.0f}% fewer steps).</li>
  <li><b>The fix factor is what mattered.</b> The previous recipe (0.4, from the GPT-2 runs) only tied LayerNorm. The gain grows steadily with the
  fix factor up to 0.95&ndash;0.98, as the paper intends (keep the covariance almost intact). At 1.0 (no shrinkage) training diverges, so some shrinkage is required.</li>
  <li><b>The other knobs were near their best already:</b> BW in the first 3&ndash;6 blocks (9 blocks: less than half the gain; all 12: much worse than LayerNorm),
  momentum 0.15&ndash;0.3, one group of 768. BW on the attention input, RMSNorm after BW and shrinking toward the identity add nothing.</li>
  <li><b>Small blocks hurt here too:</b> at fix factor 0.95, groups of 384 lose a third of the gain and groups of 192 almost all of it, as in the block-size section above.</li>
  <li><b>It also wins in wall-clock time:</b> alone on one H100, BW costs {O12_MS["bw"]:.1f} against {O12_MS["ln"]:.1f} ms per iteration
  ({O12_MS["bw"] / O12_MS["ln"]:.3f}&times;), so reaching LayerNorm's final loss takes {-O12_WALL:.0f}% less training time. The relative overhead is half that of the 6&times;384 model (1.13&times;): BW's extra time grew {(O12_MS["bw"] - O12_MS["ln"]) / (BW_MS - LN_MS):.1f}&times;
  ({BW_MS - LN_MS:.1f} to {O12_MS["bw"] - O12_MS["ln"]:.1f} ms), the whole step {O12_MS["ln"] / LN_MS:.1f}&times;.</li>
  <li><b>BW tolerates a higher learning rate.</b> LayerNorm is best at 6e-4: worse below it (3e-4, 4e-4) and above it (1e-3, 1.5e-3), and at 2e-3 its loss jumps back up early and never recovers.
  BW is flat from 6e-4 to 1.5e-3 and still trains normally at 2e-3; both fail at 3e-3. Its best single run (lr 1e-3, one seed) is 0.054 below LayerNorm's best in final train loss.</li>
  <li><b>Caveats:</b> about 25 settings were scored on the same validation set, so the chosen one is slightly favored; the three seeds and the matching train-loss gain make selection noise an unlikely explanation.
  The step saving is measured inside a schedule that decays to step 5000, so a 13% shorter BW schedule would not necessarily match LayerNorm exactly.
  One model size, 5000 steps (82M tokens).</li>
</ul>"""


def o12_lr_table():
    out = []
    for lr in ("3e-4", "4e-4", "6e-4", "1e-3", "1.5e-3", "2e-3", "3e-3"):
        ln = O12_LN if lr == "6e-4" else [f"o12-ln-lr{lr}" if lr in ("1e-3", "1.5e-3") else f"q12-ln-lr{lr}"]
        bw = O12_BEST if lr == "6e-4" else [f"q12-bw-lr{lr}"]
        cells = []
        for names in (ln, bw):
            names = [n for n in names if n in R]
            if not names:
                cells.append("<td class=num>&ndash;</td><td class=num>&ndash;</td>")
                continue
            r = R[names[0]]
            if r["abort"] or any(math.isnan(v) for v in r["ev"][max(r["ev"])]):
                cells.append(f'<td class=num colspan=2>diverged (NaN by step {r["abort"] or max(r["ev"])})</td>')
            elif max(r["ev"]) < 5000:
                cells.append(f"<td class=num colspan=2>running (step {max(r['ev'])})</td>")
            else:
                f = [np.mean([R[n]["ev"][5000][k] for n in names]) for k in (0, 1)]
                ev = r["ev"]
                rise = max((ev[s][0] - min(ev[x][0] for x in ev if x <= s), s) for s in ev)
                note = (f' <span class="rng">(unstable: loss rose by {rise[0]:.1f} by step {rise[1]})</span>'
                        if rise[0] > 0.2 else "")
                cls = " better" if f[0] < o12_ref(0) - 0.005 else ""
                cells.append(f'<td class="num{cls}">{f[0]:.3f}{note}</td><td class="num{cls}">{f[1]:.3f}</td>')
        out.append(f"<tr><td>{lr}</td>{''.join(cells)}</tr>")
    return "\n".join(out)


html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Causal BW on nanoGPT: what works</title>
{STYLE}
<script>window.MathJax = {{ tex: {{ inlineMath: [["$", "$"]] }} }};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<style>.figcap {{ color: var(--muted); font-style: italic; font-size: 12.5px; margin: 6px 0 18px 28px; }}</style>
</head>
<body>
<h1>Causal BW on nanoGPT: what works</h1>
<p class="sub">shakespeare_char, B&nbsp;=&nbsp;64, T&nbsp;=&nbsp;256, 6 layers, C&nbsp;=&nbsp;384, dropout 0, 5000 steps, 1 GPU.
All BW runs use the causal fix (<code>bw_renorm=True</code>, shared statistics). Feature list and pre-fix work:
<a href="bw_paper_vs_code.html">bw_paper_vs_code.html</a>; the fix and GPT-2: <a href="bw_causal_report.html">bw_causal_report.html</a>.</p>

<div class="todo">{TLDR}</div>

<h2>Result: best recipe against LayerNorm (3 seeds each)</h2>
<table>
<tr><th>Configuration</th><th class="num">Seeds</th><th class="num">ms / iter</th><th class="num">Mean train loss</th><th class="num">Final train loss</th>
<th class="num">Steps to loss 1.0</th><th class="num">Steps to loss 0.1</th><th class="num">Best val</th></tr>
{final_table()}
</table>
<p class="cap">Mean over seeds (range in grey). Mean train loss = average eval-mode train loss over steps 250&ndash;5000 (area under the curve). Bold green = better than LayerNorm.</p>
{chart()}
<p class="figcap"><b>Figure 1:</b> Eval-mode train loss relative to LayerNorm (mean of 3 LayerNorm seeds), every 250 steps. Below 0 = better.
{catch_up(LN_SEEDS, BEST_SEEDS, 5000)}</p>
{curves_nodrop()}
<p class="figcap"><b>Figure 2:</b> Learning curves, dropout 0. Eval-mode train loss (solid) and validation loss (dashed), every 250 steps, averaged over the seeds of each configuration.
The blue run keeps LayerNorm's learning rate and differs from the BW defaults only by warmup off.
Without dropout every model overfits after about step 1000 (validation rises); BW fits faster, so its validation loss rises sooner and ends higher (4.46 against 4.26 at step 5000), while the best validation loss is tied.
{catch_up(LN_SEEDS, BEST_SEEDS, 5000)}</p>

<h2>What each knob does</h2>
<table>
<tr><th>Question</th><th>Setting</th><th class="num">Mean train loss vs. LayerNorm</th><th>Conclusion</th></tr>
{study_table()}
</table>
<p class="cap">One seed (1337) per row; seed-to-seed spread is about &plusmn;1%. Each row changes one knob from the row in bold, starting from renorm <code>running_mean</code>, group 384, momentum 0.7, ff 0.9, warmup on, lr 1e-3. Runs stop automatically once they are 50% worse than LayerNorm at the same step.</p>

<h2>What makes BW work: ablations of the best recipe</h2>
<table>
<tr><th>Variant (seed 1337, lr 1.5e-3, momentum 0.7)</th><th class="num">Mean train loss vs. LayerNorm</th><th class="num">MLP-input cond, step 250</th><th class="num">step 1000</th></tr>
{ablation_table()}
</table>
<p class="cap">Each row removes one ingredient from the best recipe; the gradient variants change only the backward pass, the forward rule is the same. Condition number: geometric mean over the 6 layers.</p>
<ul class="summary">
  <li><b>All three ingredients are needed:</b> decorrelation (ff &gt; 0), shrinkage (ff &lt; 1) and the gradient through the batch <i>covariance</i>. Remove any one and BW is worse than LayerNorm.</li>
  <li><b>The covariance gradient is the core.</b> Forward whitening alone (no statistics gradient) is unstable and diverges; the mean gradient alone is +17%. The covariance gradient removes from the backward pass the directions the whitening normalizes away, keeping the layer invariant to how the residual stream scales and mixes its channels.</li>
  <li><b>Better conditioning is not the goal.</b> Exact whitening (ff 1) gives the best-conditioned MLP input (300 at step 1000, against 908 for the best recipe and 2,616 for LayerNorm) and trains worst of the completed runs. Shrinkage compresses the spectrum without flattening it, so the relative strength of the directions survives.</li>
</ul>

<h2>Do we need the LayerNorm after BW?</h2>
<table>
<tr><th>Normalization around the MLP (seed 1337, best recipe, lr 1.5e-3)</th><th>MLP input</th><th class="num">Mean train loss vs. LayerNorm</th><th class="num">Token-norm spread at BW output, step 250</th></tr>
{postnorm_table()}
</table>
<p class="cap">Token-norm spread: standard deviation / mean of the per-token norms at the BW layer's output. The current setting was run twice (identical configuration, GPU nondeterminism): &minus;13.3% and &minus;14.4%, so differences near 1% are noise.</p>
<ul class="summary">
  <li><b>Yes, a per-token normalization is needed:</b> BW alone only matches LayerNorm (+1.9%; +6.1% at lr 1e-3). With one after it, BW gains 14%.</li>
  <li><b>Only its per-token scaling matters.</b> RMSNorm (no centering) and LayerNorm without gain and bias do as well as the full LayerNorm. Centering is redundant (BW already centers) and so are the gains (BW has its own &gamma;).</li>
  <li><b>Why: the two normalize along different axes.</b> BW applies one linear map to every token, from statistics over the batch: it decorrelates channels but cannot equalize token sizes, since a linear map keeps large tokens large. The MLP (GELU) is not scale-invariant, so tokens of different size see different effective gains. Without the per-token normalization the MLP input is BW's output, whose token norms spread by 23% at step 250, and training is slowest exactly there (loss 1.0 at step 1242 against 983); with it, every MLP input token has the same norm by construction. The per-token normalization also makes the sublayer exactly invariant to its input's scale at the current step, which BW's buffer statistics, one step stale, cannot.</li>
  <li><b>Order matters:</b> LayerNorm &rarr; BW (&minus;9.8%) is worse than BW &rarr; LayerNorm, because BW after the LayerNorm brings the token-size spread back (27% at step 250).</li>
  <li><b>Simplification:</b> BW &rarr; RMSNorm or BW &rarr; LayerNorm without affine trains as well with fewer parameters.</li>
</ul>

<h2>Pushing the recipe further</h2>
<table>
<tr><th>Variant (seed 1337)</th><th class="num">Mean train loss vs. LayerNorm</th></tr>
{push_table()}
</table>
<p class="cap">Nothing beats the recipe beyond seed noise (&plusmn;1%): ff 0.8 is the optimum (0.7: &minus;12.5% at lr 2e-3; 0.85: &minus;13.0%; 0.9: &minus;10.5%), shrinking toward the identity is slightly worse, and a longer learning-rate warmup hurts.</p>

<h2>Cost and wall-clock time (one H100, alone)</h2>
<table>
<tr><th>Configuration</th><th class="num">Training (ms / iter)</th></tr>
<tr><td>LayerNorm</td><td class=num>{LN_MS:.1f}</td></tr>
<tr><td>BW, original</td><td class=num>27.7</td></tr>
<tr><td>BW, whitening-matrix cache + hand-written backward</td><td class=num>23.1</td></tr>
<tr><td>BW, single fused pass per layer, Cholesky on a side CUDA stream, compiled glue</td><td class=num>16.8</td></tr>
<tr><td>BW, + LayerNorm after BW without gain or bias, applied inside BW; faster matrix layouts</td><td class=num>16.1</td></tr>
<tr><td><b>BW, + batch statistics on the side stream, shorter backward (now the default)</b></td><td class=num>{BW_MS:.1f}</td></tr>
<tr><td>BW with ns_chol whitening (<a href="bw_ns_chol.html">bw_ns_chol.html</a>)</td><td class=num>15.8</td></tr>
</table>
<p class="cap">All speedups are exact (the fast path matches the reference to 10<sup>&minus;6</sup>). Synchronized timing over 100-step blocks (<code>nlp/nano_gpt/profile_step.py</code>). Dropping the gain and bias of the LayerNorm after BW does not change the loss (&minus;15.4% for the new default, seed 1337, against &minus;14.7% before).</p>
<table>
<tr><th>Learning rate (same for both; everything else identical, 5000-step schedule)</th><th class="num">LayerNorm final</th><th class="num">BW final</th><th class="num">Mean train loss</th>
<th class="num">BW steps to LayerNorm's final</th><th class="num">LayerNorm time</th><th class="num">BW time to that loss</th></tr>
{wall_table()}
</table>
<p class="cap">One seed (1337). Time = steps &times; ms / iter, training steps only.</p>
<ul class="summary">
  <li><b>Per step BW wins clearly, with no hyperparameter changed:</b> 11&ndash;16% lower mean train loss at either learning rate.</li>
  <li><b>In wall-clock time it is about even:</b> BW needs 10&ndash;13% fewer steps but costs 13% more per step.</li>
  <li><b>ns_chol whitening wins in wall-clock time:</b> it reaches LayerNorm's final loss in about 4200 steps at the same step time: &minus;4.7% against +0.1% for Cholesky (mean of 3 seeds; <a href="bw_ns_chol.html">bw_ns_chol.html</a>).</li>
  <li><b>The remaining 1.8 ms is mostly fixed per-step overhead</b> (CPU launches and the Cholesky chain), not GPU throughput: at 1.5&times; the batch BW's extra time grows only from 2.1 to 2.3 ms.</li>
</ul>

<h2>Conditioning: does BW help the MLP input, and does it predict the gain?</h2>
<table>
<tr><th rowspan="2">Model</th><th colspan="2" class="num">Step 250</th><th colspan="2" class="num">Step 1000</th><th colspan="2" class="num">Step 5000</th><th rowspan="2" class="num">Mean train loss vs. LayerNorm</th></tr>
<tr><th class="num">layer 0</th><th class="num">layers 1&ndash;5</th><th class="num">layer 0</th><th class="num">layers 1&ndash;5</th><th class="num">layer 0</th><th class="num">layers 1&ndash;5</th></tr>
{cond_table()}
</table>
<p class="cap">Condition number (largest / second-smallest eigenvalue; LayerNorm output always has one null direction) of the MLP input covariance, one training batch, eval mode. Layers 1&ndash;5: geometric mean.</p>
{{COND_TEXT}}

<h2>Block size and covariance estimation error: does the paper's rule hold?</h2>
<p>The paper chooses the block size from an error budget: the absolute Frobenius error of a block's covariance estimate, $e_c \\sim \\sqrt{{c^2/(2V_{{\\text{{eff}}}})}}$,
must stay below $e_{{\\max}}$, giving $c = e_{{\\max}}\\sqrt{{2V/\\alpha}}$, with off-diagonal shrinkage ff close to 1. For nanoGPT ($V = 64 \\times 256$ tokens, $\\alpha = 0.7$)
that is $c \\approx 22$ for $e_{{\\max}} = 0.1$ and $c \\approx 43$ for $e_{{\\max}} = 0.2$. The best recipe uses the opposite: one block of 384 and ff 0.8 (0.4 with dropout).</p>
<h3>Training with small blocks and ff near 1</h3>
<table>
<tr><th>BW whitening blocks (ns_chol, lr 1.5e-3, momentum 0.7, seed 1337)</th><th class="num">Train loss, step 500</th><th class="num">step 1000</th><th class="num">step 1750</th><th class="num">step 5000</th><th></th></tr>
{block_sweep_table()}
</table>
<p class="cap">Runs stop once they are 50% worse than LayerNorm at the same step. Every block size the rule allows is worse than one block of 384 and, from step 1000, worse than LayerNorm; ff 1.0 is worse than 0.9.
Earlier runs with Cholesky agree (groups of 128 and 192 worse than 384), so this is not specific to ns_chol.</p>
<h3>Measuring the estimation error</h3>
<p>Inputs of the 6 BW layers of the best recipe, frozen at steps 250, 1000, 2500 and 5000 (<code>train.py --cov_dump_dir</code>, analysis <code>nlp/study/cov_error.py</code>):
64 training batches per step; 32 give the estimates and 32 others (524k tokens) the reference covariance $\\Sigma$. The estimate is the running average the layer uses
(newest batch weight $\\alpha = 0.7$, model frozen, so this is if anything optimistic); the block size is varied at analysis time.</p>
<table>
<tr><th class="num">Block size $c$</th><th class="num">Paper's error, predicted</th><th class="num">measured</th><th class="num">Relative spectral error</th><th class="num">isotropic bound</th>
<th class="num">Output distance from white</th><th class="num">with exact blocks</th><th class="num">excess from estimation</th><th class="num">Output cond</th><th class="num">SND</th></tr>
{cov_error_table()}
</table>
<p class="cap">Step 1000, mean over layers (cond: geometric mean). Paper's error: $\\lVert \\hat\\Sigma_b - \\Sigma_b \\rVert_F$ on the correlation scale, mean over blocks, prediction $\\sqrt{{c^2\\alpha/2V}}$.
Relative spectral error: $\\lVert \\hat\\Sigma_b - \\Sigma_b \\rVert_2 / \\lVert \\Sigma_b \\rVert_2$, bound $2\\sqrt{{c\\alpha/V}} + c\\alpha/V$.
Output distance from white: $\\lVert W\\Sigma W^\\top - I \\rVert_F / \\sqrt{{C}}$ with $W$ the block-diagonal ZCA of the estimate, on held-out batches; "with exact blocks" uses $W$ from $\\Sigma$'s own blocks (no noise).
SND: RMS stochastic normalization disturbance per output channel (below). Steps 250, 2500 and 5000 give the same picture; single-batch estimates are about 30% noisier.</p>
<p><b>Literature.</b> The relative operator-norm error is the standard measure of covariance estimation: for $n$ samples in $p$ dimensions,
$\\lVert\\hat\\Sigma - \\Sigma\\rVert \\le (2\\sqrt{{p/n}} + p/n)\\lVert\\Sigma\\rVert$, so the samples needed grow linearly in $p$, not quadratically
(Bai&ndash;Yin law; <a href="https://arxiv.org/abs/1008.1716">Levina &amp; Vershynin 2012</a>, Vershynin's random-matrix notes). For batch whitening,
<a href="https://arxiv.org/abs/1904.03441">IterNorm (Huang et al., CVPR 2019)</a> defines the <i>stochastic normalization disturbance</i> (SND): how much a sample's whitened output varies with the mini-batch used to estimate the statistics,
and <a href="https://arxiv.org/abs/2003.12327">Huang et al., CVPR 2020</a> measure it against group size: smaller groups reduce SND but leave the output partly correlated (worse conditioning), so group size is a trade-off.
The sample counts are not very different: their 1024 samples for $d = 128$ are 8 per dimension, and one running-average window here holds
{{PER_CH_NOM:.0f}} tokens per channel, about {{PER_CH:.0f}} effective ones. What differs is the structure of the covariance: these language-model activations have a few strong
directions spanning all channels (input condition numbers $10^4$&ndash;$10^5$), so the relative error stays small and the correlations that blocks drop are large.
In their setting the noise side dominated, and in ours the conditioning side does.</p>
{{BLOCK_TEXT}}

<h2>Vanilla nanoGPT (dropout 0.2 everywhere)</h2>
<table>
<tr><th>Configuration</th><th class="num">Seeds</th><th class="num">ms / iter</th><th class="num">Mean train loss</th><th class="num">Final train loss</th>
<th class="num">Steps to loss 1.0</th><th class="num">Steps to loss 0.7</th><th class="num">Best val</th></tr>
{dropout_table()}
</table>
<table>
<tr><th>Variant (seed 1337, renorm, warmup off, lr 2e-3 unless stated)</th><th class="num">Mean train loss vs. LayerNorm</th></tr>
{dropout_variants()}
</table>
{{DROPOUT_TEXT}}

<h3>Dropout 0.2, 10k steps (cosine schedule stretched to 10k for every run)</h3>
<table>
<tr><th>Configuration</th><th class="num">Seeds</th><th class="num">ms / iter</th><th class="num">Mean train loss</th><th class="num">Final train loss</th>
<th class="num">Steps to loss 0.5</th><th class="num">Steps to loss 0.3</th><th class="num">Best val</th></tr>
{dropout_10k_table()}
</table>
<table>
<tr><th class="num">Step</th><th class="num">LayerNorm train loss</th><th class="num">BW train loss</th><th class="num">BW vs. LayerNorm</th></tr>
{gap_table(D10_LN, D10_BW, range(1000, 10001, 1000))}
</table>
{curves_drop10k()}
<p class="figcap"><b>Figure 3:</b> Learning curves, dropout 0.2, 10k steps. Eval-mode train loss (solid; dropout off during eval) and validation loss (dashed), mean over seeds.
The gap opens in the second half, as the learning rate decays, and settles at about &minus;18%; LayerNorm at lr 2e-3 tracks LayerNorm at 1e-3.
{catch_up(D10_LN, D10_BW, 10000)}</p>
{{DROPOUT10K_TEXT}}

<h2 id="owt">Beyond Shakespeare: 12&times;768 on OpenWebText</h2>
<p>shakespeare_char is small enough that every model overfits after about 1000 steps, so validation cannot show a gain there. OpenWebText and enwik8 are
seen less than once in 5000 steps (64&nbsp;&times;&nbsp;256 tokens per step, 82M tokens), so validation tracks training. All runs below: 5000 steps, cosine schedule to 5000, warmup 100, dropout 0.</p>
<h3>First results: the Shakespeare and GPT-2 recipes tie LayerNorm</h3>
<table>
<tr><th>Dataset, model</th><th class="num">LayerNorm, final train / val</th><th class="num">BW, final train / val</th><th>BW setting</th></tr>
{o12_datasets_table()}
</table>
<p class="cap">One seed each, LayerNorm at its best learning rate. Recipe B: momentum 0.3, fix factor 0.4, BW in the first 6 blocks, one group of 768 (the GPT-2 setting).</p>
<h3>Search at LayerNorm's learning rate (12&times;768 OpenWebText, lr 6e-4)</h3>
<table>
<tr><th>BW setting (first 6 blocks, momentum 0.3, one group of 768)</th><th class="num">Seeds</th><th class="num">Train loss vs. LayerNorm, step 500</th><th class="num">1000</th><th class="num">2000</th><th class="num">3000</th><th class="num">5000 (final)</th><th class="num">Final val loss vs. LayerNorm</th></tr>
{o12_ff_table()}
</table>
<table>
<tr><th>Other changes</th><th class="num">Seeds</th><th class="num">Train loss vs. LayerNorm, step 500</th><th class="num">1000</th><th class="num">2000</th><th class="num">3000</th><th class="num">5000 (final)</th><th class="num">Final val loss vs. LayerNorm</th></tr>
{o12_knob_table()}
</table>
<p class="cap">Loss difference from LayerNorm (mean of 3 seeds: final train {o12_ref(0):.4f}, val {o12_ref(1):.4f}), same learning rate and schedule; negative = better, range over seeds in grey.
Seed-to-seed spread: about &plusmn;0.003 for BW, and LayerNorm's three seeds end within 0.005 (train) and 0.0006 (val).</p>
{o12_curves()}
<p class="figcap"><b>Figure 4:</b> Learning curves, 12&times;768 OpenWebText, lr 6e-4 for every run. Eval-mode train loss (left) and validation loss (right), every 250 steps from step 2000 (earlier steps are off the scale), averaged over the seeds of each configuration.
The two panels are almost identical: validation tracks training throughout (no overfitting). With fix factor 0.4, BW has merged with LayerNorm by step 2000; with 0.95 it stays below to the end. Figure 5 shows the differences over the whole run.</p>
{o12_gap_chart()}
<p class="figcap"><b>Figure 5:</b> BW minus LayerNorm, 12&times;768 OpenWebText, lr 6e-4, mean over seeds. Train loss solid, validation dashed (they overlap: no overfitting).
With fix factor 0.4 the early lead is gone by step 2000; with 0.95 BW stays ahead to the end.</p>
<h3>Wall-clock time and learning-rate tolerance</h3>
<table>
<tr><th>Learning rate</th><th class="num">LayerNorm final train</th><th class="num">val</th><th class="num">BW (fix factor 0.95) final train</th><th class="num">val</th></tr>
{o12_lr_table()}
</table>
<p class="cap">lr 6e-4: mean of 3 seeds each; other rates one seed; BW was not run below 6e-4. Same schedule (warmup 100, cosine to 5000, minimum lr 1e-4) for every run. Step time, alone on one H100 (<code>nlp/study/timing13.sh</code>, LayerNorm and BW alternated 6 times, median of each run's iterations 50&ndash;400):
LayerNorm {" / ".join(f"{v:.1f}" for v in O12_MS_ALL["ln"])} ms, BW {" / ".join(f"{v:.1f}" for v in O12_MS_ALL["bw"])} ms; the first LayerNorm run is a warm-up outlier and the medians are used.</p>
{{O12_TEXT}}

<h2>Does it carry over to GPT-2?</h2>
<table>
<tr><th>GPT-2 124M, OpenWebText, 1 GPU, 5000 steps (cosine to 5000)</th><th class="num">LayerNorm train loss</th><th class="num">BW train loss</th><th class="num">Gap</th><th class="num">Steps for BW to reach LayerNorm's final loss</th></tr>
<tr><td>lr 6e-4 (GPT-2 default), warmup 300</td><td class=num>3.512</td><td class=num>3.482</td><td class=num>&minus;0.030</td><td class=num>&asymp;4690</td></tr>
<tr><td>lr 1.2e-3, warmup 500</td><td class=num>3.450</td><td class=num>3.414</td><td class=num>&minus;0.036</td><td class=num>&asymp;4640</td></tr>
</table>
<p class="cap">One seed each. BW: renorm, shared statistics, <code>running_mean</code>, group 768, momentum 0.3, ff 0.4, BW in the first 6 blocks, fused backward. 0.96 against 0.84 s / iter (1.14&times;). Logs: <code>nlp/study/gpt2_logs</code>.</p>
<ul class="summary">
  <li><b>BW is ahead at every step, but by little:</b> &minus;0.24 at step 500, a steady &minus;0.03 from step 2000. Unlike nanoGPT with dropout, the gap does not grow while the learning rate decays.</li>
  <li><b>Both tolerate twice the learning rate</b> and gain about 0.06 from it; BW gains slightly more (gap 0.036 against 0.030).</li>
  <li><b>Per step BW wins (about 7% fewer steps); per GPU-hour it still loses</b>, because it costs 1.14&times; per iteration. Cutting that cost is the next lever.</li>
</ul>
</body>
</html>
"""
html = (html.replace("{COND_TEXT}", COND_TEXT).replace("{BLOCK_TEXT}", BLOCK_TEXT)
        .replace("{PER_CH_NOM:.0f}", f"{64 * 256 / 0.7 / 384:.0f}").replace("{PER_CH:.0f}", f"{PER_CH:.0f}").replace("{DROPOUT_TEXT}", DROPOUT_TEXT)
        .replace("{DROPOUT10K_TEXT}", DROPOUT10K_TEXT).replace("{O12_TEXT}", O12_TEXT))
open(OUT, "w").write(html)
print("wrote", OUT)
