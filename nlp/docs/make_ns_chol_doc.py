"""Build bw_ns_chol.html: the ns_chol whitening (Newton-Schulz forward, Cholesky backward).

Usage: python make_ns_chol_doc.py <repo_root>
Reads <repo_root>/nlp/study/logs/*.out (written by nlp/sbatch_nanogpt_pack.sh).
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nano_study import mean_train, parse, steps_to  # noqa: E402

OUT = os.path.join(HERE, "bw_ns_chol.html")
STYLE = re.search(r"<style>.*?</style>", open(os.path.join(HERE, "bw_paper_vs_code.html")).read(), re.S).group(0)
LOGS = os.path.join(sys.argv[1], "nlp", "study", "logs")

def timing(log, n):
    """The n synchronized ms / step values of a timing log (profile_step.py output), in run order."""
    path = os.path.join(LOGS, log)
    v = [float(x) for x in re.findall(r"wall ([\d.]+) ms/step", open(path).read())] if os.path.exists(path) else []
    return v if len(v) == n else [float("nan")] * n


D_MS = timing("timing-nschol-dropout.out", 3)  # LayerNorm, Cholesky, ns_chol, dropout 0.2
# LayerNorm runs, LayerNorm ms / step, [(label, runs (seeds 1337, 1, 2), ms / step)]
SETTINGS = {
    "nodrop": (["s2-ln-lr1.5e-3"], 13.94,
               [("Cholesky (previous default)", ["f-ln0-fused", "f-ln0-fused-s1", "f-ln0-fused-s2"], 15.72),
                ("Newton&ndash;Schulz, 10 iterations", ["e-ns10", "e-ns10-s1", "e-ns10-s2"], 21.55),
                ("<b>ns_chol</b>, 10 iterations", ["i-nschol10", "i-nschol10-s1", "i-nschol10-s2"], 15.77)]),
    "drop": (["s3-d-ln-lr2e-3", "j-d-ln-lr2e-3-s1", "j-d-ln-lr2e-3-s2"], D_MS[0],
             [("Cholesky", ["j-d-chol", "j-d-chol-s1", "j-d-chol-s2"], D_MS[1]),
              ("<b>ns_chol</b>, 10 iterations", ["j-d-nschol", "j-d-nschol-s1", "j-d-nschol-s2"], D_MS[2])]),
}
LN_MS = SETTINGS["nodrop"][1]
R = {n: parse(os.path.join(LOGS, n + ".out")) for ln, _, ms in SETTINGS.values() for n in ln + [m for _, ns, _ in ms for m in ns]
     if os.path.exists(os.path.join(LOGS, n + ".out"))}
R = {n: r for n, r in R.items() if 5000 in r["ev"]}
COLORS = {"Cholesky": "#0969da", "Newton": "#bf8700", "ns_chol": "#1a7f37"}


def pct(v):
    return f"{v:+.1f}%".replace("-", "&minus;")


def seeds(vals, fmt):
    return '<span class="rng">(' + ", ".join(fmt(v) for v in vals) + ")</span>"


def mean_curve(names, k=0):
    names = [n for n in names if n in R]
    steps = sorted(set.intersection(*(set(R[n]["ev"]) for n in names)))
    return {st: np.mean([R[n]["ev"][st][k] for n in names]) for st in steps}


def svg(series, xr, yr, xticks, yticks, xlabel, ylabel, fmt_y, extra=(), log=False):
    """Line chart; series = (color, [(x, y)]) or (color, [(x, y)], dasharray), extra = raw SVG elements built with the same scale."""
    W, H, L, Rm, T, B = 760, 300, 64, 16, 16, 40
    f = np.log if log else (lambda v: v)
    xs = lambda x: L + (W - L - Rm) * (x - xr[0]) / (xr[1] - xr[0])
    ys = lambda y: T + (H - T - B) * (f(yr[1]) - f(min(yr[1], max(yr[0], y)))) / (f(yr[1]) - f(yr[0]))
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{ylabel}">']
    for v in yticks:
        g.append(f'<line x1="{L}" x2="{W - Rm}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" stroke="#d1d9e0"/>')
        g.append(f'<text x="{L - 6}" y="{ys(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#59636e">{fmt_y(v)}</text>')
    for v in xticks:
        g.append(f'<text x="{xs(v):.1f}" y="{H - B + 16}" text-anchor="middle" font-size="11" fill="#59636e">{v:g}</text>')
    g.append(f'<text x="{(L + W - Rm) / 2}" y="{H - 6}" text-anchor="middle" font-size="12">{xlabel}</text>')
    g.append(f'<text x="14" y="{(T + H - B) / 2}" text-anchor="middle" font-size="12" '
             f'transform="rotate(-90 14 {(T + H - B) / 2})">{ylabel}</text>')
    g += [e(xs, ys) for e in extra]
    for color, pts, *dash in series:
        pts = [(x, y) for x, y in pts if xr[0] <= x <= xr[1] and yr[0] <= y <= yr[1]]
        dash = f' stroke-dasharray="{dash[0]}"' if dash else ""
        g.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash} '
                 f'points="{" ".join(f"{xs(x):.1f},{ys(y):.1f}" for x, y in pts)}"/>')
    g.append("</svg>")
    return "\n".join(g)


def nice_ticks(lo, hi, n=7):
    step = min((s for s in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if (hi - lo) / s <= n), default=1.0)
    return np.round(np.arange(np.ceil(lo / step) * step, hi + 1e-9, step), 3)


def section(key, fig0):
    """Table rows, summary numbers and figures for one setting; figures numbered from fig0."""
    ln_names, ln_ms, methods = SETTINGS[key]
    ln_names = [n for n in ln_names if n in R]
    if not ln_names or not all(any(n in R for n in ns) for _, ns, _ in methods):
        return None
    ln_ev = mean_curve(ln_names)
    target, ln_time = ln_ev[5000], 5000 * ln_ms / 1e3
    best_val = lambda names: [min(v for _, v in R[n]["ev"].values()) for n in names]
    lnv = best_val(ln_names)
    rows = [f'<tr class="baseline"><td>LayerNorm</td><td class=num>{ln_ms:.2f}</td><td class=num>0%</td><td class=num>5000</td>'
            f'<td class=num>{ln_time:.1f} s</td><td class=num>{np.mean(lnv):.3f}</td><td class=num>{len(ln_names)}</td></tr>']
    res = {}
    for label, names, ms in methods:
        names = [n for n in names if n in R]
        mean = [100 * (mean_train(R[n]["ev"]) / mean_train({s: (v, 0) for s, v in ln_ev.items()}) - 1) for n in names]
        steps = [steps_to(R[n]["ev"], target) for n in names]
        wall = [100 * (s * ms / 1e3 / ln_time - 1) for s in steps]
        res[label] = np.mean(steps), np.mean(wall)
        td = '<td class="num better">' if label.startswith("<b>") else "<td class=num>"
        rows.append(f"<tr><td>{label}</td><td class=num>{ms:.2f}</td>"
                    f"<td class=num>{pct(np.mean(mean))} {seeds(mean, pct)}</td>"
                    f"<td class=num>{np.mean(steps):.0f} {seeds(steps, lambda v: f'{v:.0f}')}</td>"
                    f"{td}{np.mean(steps) * ms / 1e3:.1f} s ({pct(np.mean(wall))})</td>"
                    f"<td class=num>{np.mean(best_val(names)):.3f}</td><td class=num>{len(names)}</td></tr>")
    table = f"""<table>
<tr><th>Normalization</th><th class="num">ms / step</th><th class="num">Mean train loss vs LayerNorm</th>
<th class="num">Steps to LayerNorm's final train loss ({target:.4f})</th><th class="num">Time to that loss</th>
<th class="num">Best val loss</th><th class="num">Seeds</th></tr>
{chr(10).join(rows)}
</table>"""

    lines = [("LayerNorm", ln_names, ln_ms, "#000")] + [
        (re.sub(r"<[^>]+>", "", label).replace("&ndash;", "–"), names, ms, color)
        for label, names, ms in methods
        for color in [next(c for k, c in COLORS.items() if k in label)]]
    legend = '<div class="legend-line">' + "".join(
        f'<span><i style="background:{c}"></i>{label} ({len([n for n in ns if n in R])} seed{"s" if len([n for n in ns if n in R]) > 1 else ""})</span>'
        for label, ns, _, c in lines) + "</div>"

    def target_line(x0, x1):
        return lambda xs, ys: (f'<line x1="{xs(x0)}" x2="{xs(x1)}" y1="{ys(target):.1f}" y2="{ys(target):.1f}" '
                               f'stroke="#cf222e" stroke-dasharray="5 4"/>'
                               f'<text x="{xs(x1) - 4:.1f}" y="{ys(target) - 5:.1f}" text-anchor="end" font-size="11" '
                               f'fill="#cf222e">LayerNorm final ({target:.4f})</text>')

    curves = [(c, mean_curve(n), ms) for _, n, ms, c in lines]
    rel = [(c, [(st, 100 * (v / ln_ev[st] - 1)) for st, v in cv.items() if st >= 250 and st in ln_ev]) for c, cv, _ in curves]
    lo = 5 * np.floor(min(y for _, p in rel for _, y in p) / 5)
    hi = max(5, 5 * np.ceil(max(y for _, p in rel for _, y in p) / 5))
    finals = [cv[5000] for _, cv, _ in curves]
    y0 = np.floor(min(finals) * 0.97 * 100) / 100
    y1 = np.ceil(target * 1.6 * 100) / 100
    full_lo = np.floor(min(finals) * 0.9 * 100) / 100
    log_ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 4) if full_lo <= t <= 5]
    tmax = max(5000 * ms / 1e3 for _, _, ms in curves)
    tx1 = 10 * np.ceil(tmax / 10)
    tx0 = 10 * np.floor(0.7 * ln_time / 10)
    by_step = [(c, list(cv.items())) for c, cv, _ in curves]
    by_time = [(c, [(st * ms / 1e3, v) for st, v in cv.items()]) for c, cv, ms in curves]
    val_curves = [(c, mean_curve(n, 1), ms) for _, n, ms, c in lines]
    val_by_step = [(c, list(cv.items()), "6 4") for c, cv, _ in val_curves]
    val_by_time = [(c, [(st * ms / 1e3, v) for st, v in cv.items()], "6 4") for c, cv, ms in val_curves]
    figs = [
        (svg(rel, (250, 5000), (lo, hi), range(1000, 5001, 1000), np.arange(lo, hi + 0.1, 5),
             "Iteration", "Train loss vs LayerNorm", lambda v: f"{v:+.0f}%".replace("-", "&minus;")),
         "eval-mode train loss relative to LayerNorm, every 250 steps (mean over seeds). Below 0 = better than LayerNorm."),
        (svg(by_step + val_by_step, (0, 5000), (full_lo, 5), range(0, 5001, 1000), log_ticks, "Iteration", "Loss (log scale)",
             lambda v: f"{v:g}", extra=[target_line(0, 5000)], log=True),
         "train loss (solid) and val loss (dashed) against iterations, whole run, log scale."),
        (svg(by_step, (3000, 5000), (y0, y1), range(3000, 5001, 500), nice_ticks(y0, y1), "Iteration", "Train loss",
             lambda v: f"{v:g}", extra=[target_line(3000, 5000)]),
         f"Figure {fig0 + 1} zoomed in, from iteration 3000 on. Where a curve crosses the dashed line is its number of steps to LayerNorm's final train loss."),
        (svg(by_time + val_by_time, (0, tx1), (full_lo, 5), range(0, int(tx1) + 1, 10), log_ticks, "Wall-clock time (s, training steps only)",
             "Loss (log scale)", lambda v: f"{v:g}", extra=[target_line(0, tx1)], log=True),
         "train loss (solid) and val loss (dashed) against wall-clock time (steps &times; ms / step), whole run, log scale."),
        (svg(by_time, (tx0, tx1), (y0, y1), range(int(tx0), int(tx1) + 1, 10), nice_ticks(y0, y1),
             "Wall-clock time (s, training steps only)", "Train loss", lambda v: f"{v:g}", extra=[target_line(tx0, tx1)]),
         f"Figure {fig0 + 3} zoomed in, from {tx0:.0f} s on. Where a curve crosses the dashed line is its time to LayerNorm's final train loss."),
    ]
    figures = "\n".join(f'{legend}\n{svg_}\n<p class="cap"><b>Figure {fig0 + i}:</b> {cap[0].upper() + cap[1:]}</p>'
                        for i, (svg_, cap) in enumerate(figs))
    return dict(table=table, figures=figures, res=res, target=target, ln_time=ln_time, ln_seeds=len(ln_names))


ND = section("nodrop", 1)
chol_steps, chol_wall = ND["res"][SETTINGS["nodrop"][2][0][0]]
ns_steps, _ = ND["res"][SETTINGS["nodrop"][2][1][0]]
nc_steps, nc_wall = ND["res"][SETTINGS["nodrop"][2][2][0]]
TARGET = ND["target"]
DR = section("drop", 6)
if DR:
    d_chol_steps, d_chol_wall = DR["res"][SETTINGS["drop"][2][0][0]]
    d_nc_steps, d_nc_wall = DR["res"][SETTINGS["drop"][2][1][0]]
    DROP_HTML = f"""<h2>Result: dropout 0.2 (vanilla nanoGPT), same hyperparameters</h2>
<p>The dropout recipe of <a href="bw_nanogpt_study.html">bw_nanogpt_study.html</a>: dropout 0.2 everywhere, BW momentum 0.3, shrinkage 0.4, lr 2e-3, for all three.
2e-3 is not a weak lr for LayerNorm: at the nanoGPT default of 1e-3 (3 seeds) its final train loss is the same (0.623 against 0.624) and its best val loss is worse (1.466 against 1.454).</p>
{DR["table"]}
<p class="cap">Mean over seeds, per-seed values in parentheses. Train loss is eval mode (no dropout). Step times with dropout on, synchronized.</p>
<ul class="summary">
  <li><b>Steps:</b> ns_chol reaches LayerNorm's final train loss in {d_nc_steps:.0f} steps, against {d_chol_steps:.0f} for Cholesky.</li>
  <li><b>Wall-clock time:</b> {pct(d_nc_wall)} for ns_chol, {pct(d_chol_wall)} for Cholesky, against LayerNorm.
  Step time relative to LayerNorm is the same as without dropout (17.00 against 15.06 ms, 1.13&times;); the gain is larger because fewer steps are needed.</li>
  <li><b>Val loss does not improve:</b> with dropout, the best val loss of BW is slightly worse than LayerNorm's at the same lr (ns_chol 1.464, Cholesky 1.470, LayerNorm 1.454;
  the seed ranges overlap only at the edges), and its final val loss is higher (BW fits the training set faster and overfits more by step 5000).
  The gain here is in training loss only.</li>
</ul>
{DR["figures"]}
"""
else:
    DROP_HTML = "<h2>Result: dropout 0.2</h2>\n<p>Runs pending.</p>\n"

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ns_chol: Newton&ndash;Schulz forward, Cholesky backward</title>
{STYLE}
</head>
<body>
<h1>ns_chol: Newton&ndash;Schulz forward, Cholesky backward</h1>
<p class="sub">Causal BW (renorm, shared statistics) on nanoGPT shakespeare_char, the best recipe of
<a href="bw_nanogpt_study.html">bw_nanogpt_study.html</a>: B&nbsp;=&nbsp;64, T&nbsp;=&nbsp;256, 6 layers, C&nbsp;=&nbsp;384,
5000 steps, one H100. Two settings: dropout 0 (lr 1.5e-3) and dropout 0.2 (lr 2e-3).</p>

<div class="todo"><b>Summary.</b>
<ul>
  <li>BW can whiten with <b>Cholesky</b> (cheap) or with <b>Newton&ndash;Schulz</b> (symmetric, ZCA whitening: lower loss, but 21.6 instead of 15.7 ms / step).
  <b>ns_chol uses each where it is cheap</b>, and gets Newton&ndash;Schulz's loss at Cholesky's step time.</li>
  <li><b>The gain is in steps, not step time:</b> an ns_chol step costs the same as a Cholesky step (15.77 against 15.72 ms; both slower than LayerNorm's {LN_MS:.2f}),
  but reaches a given loss in fewer steps ({nc_steps:.0f} against {chol_steps:.0f} to LayerNorm's final loss).</li>
  <li>With the same hyperparameters for both, BW with ns_chol reaches LayerNorm's final train loss in {nc_steps:.0f} instead of 5000 steps:
  <b>{pct(nc_wall)} wall-clock time</b> against LayerNorm, compared with {pct(chol_wall)} for Cholesky (mean of 3 seeds).</li>
  <li>ns_chol is now the default (<code>bw_whiten="ns_chol"</code>, <code>bw_ns_iters=10</code> in <code>train.py</code>);
  <code>--bw_whiten=cholesky</code> or <code>--bw_whiten=ns</code> switch back. It needs renorm with batch statistics; without them BW uses Cholesky.</li>
</ul></div>

<h2>How it works</h2>
<p><b>The layer.</b> Each MLP input is normalized by one BW layer that now also does the needed part of LayerNorm. Before, it was BW followed by
a separate LayerNorm with its own gain and bias. Now BW is followed by a LayerNorm without gain or bias, applied inside the same fused BW
function (native LayerNorm kernels, forward and backward), with no separate LayerNorm module. The per-token normalization is what is needed after BW;
its gain and bias are redundant with BW's own &gamma; and &beta;, and dropping them does not change the loss
(<a href="bw_nanogpt_study.html">bw_nanogpt_study.html</a>, &ldquo;Do we need the LayerNorm after BW?&rdquo;). All BW runs below use this layer.</p>
<ul class="summary">
  <li><b>Forward: Newton&ndash;Schulz.</b> The whitening matrix applied to the activations is the symmetric one,
  A<sup>&minus;1/2</sup> of the running covariance, from 10 Newton&ndash;Schulz iterations. With renorm the forward only needs the matrix
  from the previous step, so Newton&ndash;Schulz is never computed inside the forward pass: it computes next step's matrix,
  in parallel with the backward pass (below), and costs almost no time.</li>
  <li><b>Backward: Cholesky.</b> The gradient is the closed-form Cholesky backward, with this batch's Cholesky factor L.
  This avoids backpropagating through the 10 Newton&ndash;Schulz iterations, which is what makes plain Newton&ndash;Schulz slow.</li>
  <li><b>Why the two fit together:</b> a symmetric whitening matrix and the Cholesky one differ only by a rotation,
  A<sup>&minus;1/2</sup> = Q L<sup>&minus;1</sup> with Q orthogonal. With Q held constant, the gradient through the symmetric matrix
  is exactly the Cholesky gradient. The only approximation is that the gradient ignores how Q changes with the covariance.</li>
</ul>

<h3>What runs when (one BW layer, training step t)</h3>
<ol>
  <li><b>Forward, main stream:</b> Y = &gamma; W<sub>R</sub>(x &minus; &mu;<sub>R</sub>) + &beta;, one matrix product. W<sub>R</sub> was computed during step t&minus;1;
  no covariance, Cholesky or Newton&ndash;Schulz here, so the next layer starts right away.</li>
  <li><b>Side CUDA stream, overlapping the later layers' forward:</b> this batch's statistics (X<sup>T</sup>X and the mean),
  the running-covariance update and its Cholesky factor. Only the backward and the next step need them.</li>
  <li><b>Backward:</b> the main stream computes the gradient with the Cholesky formula. At the same time the side stream runs the
  10 Newton&ndash;Schulz iterations on the updated covariance, producing next step's W<sub>R</sub>, overlapped with the backward of this layer and the layers below.</li>
  <li><b>Step t+1:</b> the forward uses that W<sub>R</sub>, long finished by then.</li>
</ol>
<p class="cap">"In parallel" means concurrently on the GPU, on a second CUDA stream, not across layers: the forward is still layer after layer,
but each layer's extra work is not needed by anything later in the same forward. The placement matters: running Newton&ndash;Schulz on
the side stream during the forward made the side stream fall behind, so the backward waited for the last layers' Cholesky factors (16.98 ms / step instead of 15.77).</p>

<h2>Result: against LayerNorm, same hyperparameters</h2>
{ND["table"]}
<p class="cap">Mean over seeds, per-seed values in parentheses. Time = steps &times; ms / step, training steps only;
step times are synchronized 100-step blocks (<code>nlp/nano_gpt/profile_step.py</code>). Everything except the whitening is identical.
Without dropout every model overfits after about step 1000, so the best val loss is reached early and is not where BW helps.</p>
<ul class="summary">
  <li><b>Loss:</b> ns_chol matches Newton&ndash;Schulz ({nc_steps:.0f} against {ns_steps:.0f} steps) and beats Cholesky ({chol_steps:.0f} steps).</li>
  <li><b>Step time:</b> ns_chol costs the same as Cholesky (15.77 against 15.72 ms).</li>
</ul>
{ND["figures"]}

{DROP_HTML}
<h2>Tried, did not help</h2>
<ul class="summary">
  <li><b>Fewer iterations:</b> 7 Newton&ndash;Schulz iterations lose most of the gain, 3 or 5 diverge. 10 are needed.</li>
  <li><b>BW in layers 0, 2, 4 only</b> (14.8 ms / step): fewer BW layers lose quality, so about the same wall-clock time as all 6 layers.</li>
  <li><b>Newton&ndash;Schulz replayed from a CUDA graph:</b> same values, but much slower (26&ndash;38 ms / step) next to the side stream.</li>
</ul>

<p class="foot">Code: <code>bw_whiten="ns_chol"</code> in <code>renorm_fast_whiten</code>, <code>nlp/nano_gpt/model.py</code>.
Check: <code>nlp/nano_gpt/check_ns_chol.py</code> (given the same previous matrix, output and gradients are identical to Cholesky;
the deferred side-stream path matches the eager one exactly). Runs: <code>nlp/study/pack27.txt</code>&ndash;<code>pack30.txt</code>.
Generated by <code>nlp/docs/make_ns_chol_doc.py</code>.</p>
</body>
</html>
"""

open(OUT, "w").write(HTML)
print("wrote", OUT)
