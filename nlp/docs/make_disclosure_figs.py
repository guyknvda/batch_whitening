"""Figures for ns_chol_invention_disclosure.md. Run with a Python that has matplotlib:
    /usr/bin/python3 nlp/docs/make_disclosure_figs.py
Writes nlp/docs/disclosure_figs/fig*.png.
"""
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disclosure_figs")
os.makedirs(OUT, exist_ok=True)
TEXT_SCALE = 1.35


def fs(points):
    return points * TEXT_SCALE


plt.rcParams.update({"font.size": fs(11), "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

VALUE = "#1f4e9c"  # forward value path
GRAD = "#c0392b"  # gradient path
SIDE = "#2e8b57"  # side stream / statistics update
GREY = "#555555"
FILL = {"value": "#e8eef9", "grad": "#fbeaea", "side": "#e6f4ec", "hist": "#f3f0e6", "plain": "#f5f5f5"}


def box(ax, x, y, w, h, text, kind="plain", edge=GREY, size=fs(11), bold=False, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=FILL[kind],
                                ec=edge, lw=1.4, linestyle="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, color=GREY, dashed=False, lw=1.6, rad=0.0, text=None, toff=(0, 0.12), tsize=fs(10), ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw,
                                 linestyle=(0, (5, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, ha=ha, va="bottom",
                fontsize=tsize, color=color)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_whitening():
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([2.0, 1.0], [[3.0, 1.9], [1.9, 1.6]], 600)
    Xc = X - X.mean(0)
    A = Xc.T @ Xc / len(Xc)
    ev, U = np.linalg.eigh(A)
    W_chol = np.linalg.inv(np.linalg.cholesky(A))
    W_zca = U @ np.diag(ev ** -0.5) @ U.T
    panels = [
        (X, "(a) Input: correlated channels", "covariance $\\Sigma$ has off-diagonal terms"),
        (Xc @ W_chol.T, "(b) Cholesky whitening", "$W = L^{-1}$, with $\\Sigma = L L^T$"),
        (Xc @ W_zca.T, "(c) Symmetric (ZCA) whitening", "$W = \\Sigma^{-1/2}$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    marked = [np.argmax(X[:, 0] - X[:, 1]), np.argsort(X[:, 1])[-25]]
    for ax, (P, title, sub) in zip(axes, panels):
        ax.scatter(P[:, 0], P[:, 1], s=6, c="#7f9cc9", alpha=0.6)
        ax.scatter(P[marked, 0], P[marked, 1], s=70, c=["#c0392b", "#e67e22"], edgecolor="k", zorder=3)
        ax.axhline(0, color="#bbb", lw=0.8)
        ax.axvline(0, color="#bbb", lw=0.8)
        ax.set_aspect("equal")
        ax.set_xlim(-6, 8)
        ax.set_ylim(-5, 6)
        ax.set_title(title + "\n" + sub, fontsize=fs(11.5))
        ax.set_xlabel("channel 1")
        ax.set_ylabel("channel 2")
    fig.tight_layout()
    t = np.linspace(0, 2 * np.pi, 200)
    for ax in axes[1:]:
        ax.plot(np.cos(t), np.sin(t), color="k", lw=1.2)
    save(fig, "fig1_whitening.png")


def fig_leak():
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    n_seq, n_pos, x0, y0, s, t = 3, 8, 0.3, 0.9, 0.6, 3
    for ax, causal in zip(axes, (False, True)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5)
        ax.axis("off")
        for i in range(n_seq):
            for j in range(n_pos):
                fc = VALUE if (i == 1 and j == t) else ("#f4c7c3" if not causal and j > t else "#f5f5f5")
                ax.add_patch(plt.Rectangle((x0 + j * s, y0 + i * s), s * 0.9, s * 0.9, fc=fc, ec=GREY))
        ax.text(x0, y0 + n_seq * s + 0.15, "current batch: 3 sequences, 8 positions each", fontsize=fs(10))
        ax.text(x0 + t * s + s * 0.45, y0 - 0.35, "t", ha="center", fontsize=fs(12), color=VALUE, fontweight="bold")
        ax.annotate("", (x0 + n_pos * s, y0 - 0.6), (x0, y0 - 0.6), arrowprops=dict(arrowstyle="-|>", color=GREY))
        ax.text(x0 + n_pos * s / 2, y0 - 0.95, "position in the sequence (time)", ha="center", fontsize=fs(10),
                color=GREY)
        target = (x0 + t * s + s * 0.9, y0 + s + 0.27)
        if causal:
            box(ax, 6.2, 0.7, 3.7, 1.8, "statistics of\nprevious batches\nonly: $\\mu_R,\\ W_R$", "hist", size=fs(10.5))
            box(ax, 6.2, 3.5, 3.7, 0.9, "previous batches", "hist", size=fs(10))
            arrow(ax, (8.05, 3.5), (8.05, 2.55), SIDE)
            arrow(ax, (6.2, 1.6), target, VALUE)
            ax.set_title("(b) This invention: the output at t uses\n"
                         "only past statistics, so it cannot\ndepend on any later token", fontsize=fs(12))
        else:
            box(ax, 6.2, 0.7, 3.7, 1.8, "statistics of the\ncurrent batch:\n$\\mu_B,\\ \\Sigma_B$", "grad", edge=GRAD, size=fs(10.5))
            arrow(ax, (x0 + 6.0 * s, y0 + 3 * s), (7.6, 2.55), GRAD, rad=-0.35)
            ax.text(5.6, 3.45, "include future tokens", fontsize=fs(10), color=GRAD)
            arrow(ax, (6.2, 1.6), target, GRAD)
            ax.set_title("(a) Standard batch whitening: future\ntokens (red) influence the output at t\n"
                         "through the batch statistics", fontsize=fs(12))
    save(fig, "fig2_causality.png")


def fig_step():
    fig, ax = canvas(15, 9.6)
    box(ax, 0.3, 6.3, 2.8, 2.0, "History buffers\n(from steps < t)\n$\\mu_R,\\ \\Sigma_R$\n$W_R$: whitening of $\\Sigma_R$",
        "hist", bold=False)
    box(ax, 0.3, 2.5, 2.8, 1.6, "Current batch\ninput $X$", "plain", bold=True)

    ax.text(3.9, 8.75, "FORWARD VALUE: what the next layer sees", color=VALUE, fontsize=fs(12), fontweight="bold")
    box(ax, 3.9, 6.5, 3.5, 1.8, "$y_R = W_R\\,(x-\\mu_R)$\nfor each token $x$\n\nfixed past statistics:\ncausal",
        "value", edge=VALUE)
    box(ax, 8.1, 6.5, 3.2, 1.8, "$y = y_R + z - \\mathrm{sg}(z)$\n\nvalue: $y_R$\ngradient: through $z$", "value",
        edge=VALUE)
    box(ax, 12.0, 6.5, 2.8, 1.8, "per-token\nnormalization\n(fused), to the\nnext sublayer", "value", edge=VALUE)

    ax.text(3.9, 4.75, "GRADIENT PATH (backward pass)", color=GRAD, fontsize=fs(12), fontweight="bold")
    box(ax, 3.9, 2.3, 3.5, 2.1, "current batch: $\\mu_B,\\ \\Sigma_B$\n"
                                "$A_B$ = shrink of\n$(1-m)\\Sigma_R + m\\Sigma_B$\n"
                                "$L_B = \\mathrm{chol}(A_B)$\n$R = W_R L_B$, held constant", "grad", edge=GRAD,
        size=fs(10.5))
    box(ax, 8.1, 2.3, 3.2, 2.1, "$z = R\\,L_B^{-1}(x-\\mu_B) + c$\n\nsame value as $y_R$,\n"
                                "but a function of $\\mu_B, \\Sigma_B$", "grad", edge=GRAD, size=fs(10.5))
    box(ax, 12.0, 2.3, 2.8, 2.1, "Backward\nclosed-form Cholesky\ngradient through\n$\\mu_B, \\Sigma_B$ to $X$",
        "grad", edge=GRAD, size=fs(10.5), dashed=True)

    arrow(ax, (3.1, 7.4), (3.9, 7.4), VALUE)
    arrow(ax, (2.6, 4.1), (3.9, 6.7), VALUE)
    arrow(ax, (3.1, 3.0), (3.9, 3.0), GRAD)
    arrow(ax, (2.6, 6.3), (3.9, 4.1), GREY, text="$\\Sigma_R,\\ W_R$", toff=(0.25, 0.25), tsize=fs(10), ha="left")
    arrow(ax, (7.4, 7.4), (8.1, 7.4), VALUE)
    arrow(ax, (11.3, 7.4), (12.0, 7.4), VALUE)
    arrow(ax, (7.4, 3.35), (8.1, 3.35), GRAD)
    arrow(ax, (9.7, 4.4), (9.7, 6.5), GRAD, text="$+z-\\mathrm{sg}(z)$", toff=(0.12, -0.1), ha="left")
    arrow(ax, (13.4, 6.5), (13.4, 4.4), GRAD, dashed=True, text="loss gradient", toff=(0.12, -0.1), ha="left")

    box(ax, 3.9, 0.2, 10.9, 1.4, "Update for step t+1, on a side stream, off the critical path:\n"
                                 "$\\mu_R \\leftarrow (1-m)\\mu_R + m\\mu_B$,   "
                                 "$\\Sigma_R \\leftarrow (1-m)\\Sigma_R + m\\Sigma_B$\n"
                                 "next $W_R$ = a whitening matrix of $A_B$ (e.g. $L_B^{-1}$ or $A_B^{-1/2}$)",
        "side", edge=SIDE, size=fs(10.5))
    arrow(ax, (13.4, 2.3), (13.4, 1.6), SIDE)
    ax.plot([3.9, 0.1, 0.1], [0.9, 0.9, 7.3], color=SIDE, lw=1.6)
    arrow(ax, (0.1, 7.3), (0.3, 7.3), SIDE)
    ax.text(0.2, 1.1, "becomes the\nhistory of step t+1", fontsize=fs(10), color=SIDE)
    save(fig, "fig3_training_step.png")


def fig_streams():
    fig, ax = canvas(17, 7.6)
    x0 = 2.3

    def lane(y, label):
        ax.text(0.1, y + 0.28, label, fontsize=fs(11), fontweight="bold", va="center")
        ax.plot([x0 - 0.1, 16.9], [y - 0.1, y - 0.1], color="#ccc", lw=0.8)

    def blk(x, y, w, text="", kind="plain", edge=GREY, size=fs(9.5)):
        ax.add_patch(FancyBboxPatch((x, y), w, 0.56, boxstyle="round,pad=0.005,rounding_size=0.05", fc=FILL[kind],
                                    ec=edge, lw=1.1))
        if text:
            ax.text(x + w / 2, y + 0.28, text, ha="center", va="center", fontsize=size)
        return x + w + 0.03

    def bracket(xa, xb, y, text):
        ax.annotate("", (xb, y), (xa, y), arrowprops=dict(arrowstyle="|-|,widthA=0.5,widthB=0.5", color=GREY))
        ax.text((xa + xb) / 2, y - 0.32, text, ha="center", fontsize=fs(10), color=GREY)
        ax.annotate("", (1.7, y), (0.1, y), arrowprops=dict(arrowstyle="-|>", color=GREY))
        ax.text(0.1, y - 0.32, "time", fontsize=fs(10), color=GREY)

    def phases(y, xb, y_bottom):
        ax.text(x0, y + 0.65, "forward", fontsize=fs(9), color=GREY)
        ax.text(xb + 0.05, y + 0.65, "backward", fontsize=fs(9), color=GREY)
        ax.plot([xb - 0.015, xb - 0.015], [y_bottom, y + 0.85], color=GREY, ls=":", lw=1)

    layers = (1, 2, 3)
    ax.text(0.1, 7.1, "(a) Conventional batch whitening: in every layer the whitening math runs in series", fontsize=fs(12))
    lane(6.1, "GPU")
    x = x0
    for k in layers:
        x = blk(x, 6.1, 0.5, "", "grad", GRAD)
        x = blk(x, 6.1, 0.3, "", "value", VALUE)
        x = blk(x, 6.1, 1.0, f"layer {k}")
    x = blk(x, 6.1, 0.9, "head")
    phases(6.1, x, 6.0)
    x = blk(x, 6.1, 0.9, "head")
    for k in reversed(layers):
        x = blk(x, 6.1, 1.1, f"layer {k}")
        x = blk(x, 6.1, 0.55, "", "grad", GRAD)
    bracket(x0, x, 5.65, "step time")

    ax.text(0.1, 4.75, "(b) This invention: each layer's statistics run on a side stream until that layer's "
                       "backward needs them", fontsize=fs(12))
    lane(3.75, "Main stream")
    lane(2.55, "Side stream")
    x, fwd, bwd = x0, {}, {}
    for k in layers:
        x = blk(x, 3.75, 0.3, "", "value", VALUE)
        fwd[k] = x
        x = blk(x, 3.75, 1.0, f"layer {k}")
    x = blk(x, 3.75, 0.9, "head")
    phases(3.75, x, 2.45)
    x = blk(x, 3.75, 0.9, "head")
    for k in reversed(layers):
        bwd[k] = x
        x = blk(x, 3.75, 1.1, f"layer {k}")
        x = blk(x, 3.75, 0.15, "", "grad", GRAD)
    end = x
    for k in layers:
        s_end = blk(fwd[k] + 0.05, 2.55, 0.9, f"stats {k}", "side", SIDE, size=fs(9.5))
        ax.annotate("", (bwd[k] + 1.1, 3.72), (s_end - 0.05, 3.1),
                    arrowprops=dict(arrowstyle="-|>", color=SIDE, ls="--", lw=1, connectionstyle="arc3,rad=-0.12"))
        blk(bwd[k] + 0.1, 2.55, 0.9, f"W {k}", "side", SIDE, size=fs(9.5))
    ax.text(bwd[3] + 1.45, 3.2, "E1: shortest window\n(last layer)", fontsize=fs(9), color=SIDE, ha="left")
    bracket(x0, end, 2.1, "step time")

    ax.add_patch(plt.Rectangle((x0, 0.75), 0.35, 0.3, fc=FILL["grad"], ec=GRAD))
    ax.text(x0 + 0.45, 0.9, "whitening math on the critical path: (a) statistics, factorization and their gradient; "
                            "(b) only the small Cholesky gradient", fontsize=fs(9.5), va="center")
    ax.add_patch(plt.Rectangle((x0, 0.3), 0.35, 0.3, fc=FILL["value"], ec=VALUE))
    ax.text(x0 + 0.45, 0.45, "whitening product", fontsize=fs(9.5), va="center")
    ax.add_patch(plt.Rectangle((x0 + 3.4, 0.3), 0.35, 0.3, fc=FILL["side"], ec=SIDE))
    ax.text(x0 + 3.85, 0.45, "side stream: statistics, Cholesky factor, R (stats k); next step's whitening "
                             "matrix (W k)", fontsize=fs(9.5), va="center")
    ax.text(16.9, -0.1, "schematic, not to scale; dashed arrows: event E1, statistics ready before the layer's backward",
            ha="right", fontsize=fs(9), color=GREY, style="italic")
    save(fig, "fig4_streams.png")


def fig_block():
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), gridspec_kw={"width_ratios": [1, 1.75]})
    ax = axes[0]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("(a) Placement in a transformer block", fontsize=fs(12))
    box(ax, 0.4, 0.2, 3.6, 0.8, "residual stream", "plain")
    box(ax, 0.4, 1.7, 3.6, 0.9, "attention sublayer", "plain")
    box(ax, 0.4, 3.3, 3.6, 1.5, "causal BW layer:\nwhitening + fused\nper-token norm", "value", edge=VALUE, bold=True)
    box(ax, 0.4, 5.5, 3.6, 0.9, "MLP", "plain")
    box(ax, 0.4, 7.0, 3.6, 0.8, "residual stream", "plain")
    for a, b in [(1.0, 1.7), (2.6, 3.3), (4.8, 5.5), (6.4, 7.0)]:
        arrow(ax, (2.2, a), (2.2, b))
    ax.text(4.15, 3.55, "in place of\nthe MLP's\nLayerNorm", fontsize=fs(10), color=VALUE)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("(b) At inference the whitening is a fixed affine map", fontsize=fs(12))

    def row(y, title, chain, result):
        ax.text(0.1, y + 1.55, title, fontsize=fs(11), fontweight="bold")
        x = 0.1
        for i, (t, k, e) in enumerate(chain):
            box(ax, x, y, 1.75, 1.0, t, k, edge=e, size=fs(10.5))
            if i:
                arrow(ax, (x - 0.35, y + 0.5), (x, y + 0.5))
            x += 2.1
        arrow(ax, (x - 0.3, y + 0.5), (x + 0.2, y + 0.5), SIDE, lw=2.2)
        box(ax, x + 0.25, y - 0.25, 9.9 - x - 0.25, 1.5, result, "side", edge=SIDE, size=fs(10.5))

    row(4.9, "Per-token norm before the whitening, or none: exact fold",
        [("$x$", "plain", GREY), ("$W_R(x-\\mu_R)$", "value", VALUE), ("next linear\nlayer $W_{\\mathrm{lin}}$", "plain", GREY)],
        "one matrix:\n$W' = W_{\\mathrm{lin}} W_R$,\nbias folded")
    row(1.3, "Per-token norm after the whitening (as tested here)",
        [("$W_R(x-\\mu_R)$", "value", VALUE), ("per-token\nnorm", "value", VALUE),
         ("next linear\nlayer $W_{\\mathrm{lin}}$", "plain", GREY)],
        "one matrix product\n(stacked weights),\nthen a per-token scale")
    save(fig, "fig5_placement_inference.png")


LOGS = os.path.join(os.path.dirname(OUT), "..", "study", "logs")


def evals(run):
    """{step: (train, val)} from a nanoGPT log."""
    pat = re.compile(r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)", re.M)
    return {int(m[1]): (float(m[2]), float(m[3])) for m in pat.finditer(open(os.path.join(LOGS, run + ".out")).read())}


def fig_owt():
    ln = [evals(r) for r in ("o12-ln-lr6e-4", "o12-ln-lr6e-4-s1", "o12-ln-lr6e-4-s2")]
    bw = [evals(r) for r in ("p12-ff0.95", "p12-ff0.95-s1", "p12-ff0.95-s2")]
    steps = [s for s in sorted(ln[0]) if s >= 250 and all(s in r for r in ln + bw)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    for k, (name, ls) in enumerate((("train", "-"), ("validation", "--"))):
        base = np.array([np.mean([r[s][k] for r in ln]) for s in steps])
        d = np.array([[r[s][k] for s in steps] for r in bw]) - base
        ax.plot(steps, d.mean(0), ls, color=VALUE, lw=2, label=f"BW minus LayerNorm, {name}")
        if k == 0:
            ax.fill_between(steps, d.min(0), d.max(0), color=VALUE, alpha=0.15, lw=0, label="range over BW seeds (train)")
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xlabel("training step")
    ax.set_ylabel("loss difference (negative = BW better)")
    ax.set_title("(a) Loss difference from LayerNorm, both at learning rate 6e-4", fontsize=fs(11.5))
    ax.legend(fontsize=fs(10), loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    rates = ["3e-4", "4e-4", "6e-4", "1e-3", "1.5e-3", "2e-3", "3e-3"]
    runs = {"ln": {"6e-4": "o12-ln-lr6e-4", "1e-3": "o12-ln-lr1e-3", "1.5e-3": "o12-ln-lr1.5e-3"},
            "bw": {"6e-4": "p12-ff0.95"}}
    for r in rates:
        runs["ln"].setdefault(r, f"q12-ln-lr{r}")
        runs["bw"].setdefault(r, f"q12-bw-lr{r}")
    clipped = []
    for key, label, color in (("ln", "LayerNorm", "#999999"), ("bw", "this invention", VALUE)):
        xs, ys = [], []
        for i, r in enumerate(rates):
            path = os.path.join(LOGS, runs[key][r] + ".out")
            e = evals(runs[key][r]) if os.path.exists(path) else {}
            if 5000 in e:
                xs.append(i)
                ys.append(e[5000][1])
        top = 4.38
        ax.plot(xs, [min(y, top) for y in ys], "o-", color=color, lw=2, label=label)
        clipped += [f"{label} {y:.2f} at {rates[x]}" for x, y in zip(xs, ys) if y > top]
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels(rates)
    ax.set_ylim(4.0, 4.4)
    ax.text(0.02, 0.03, "unstable, drawn at the top edge:\n" + "\n".join(clipped), transform=ax.transAxes,
            fontsize=fs(9), color=GREY, va="bottom")
    ax.set_xlabel("peak learning rate")
    ax.set_ylabel("final validation loss")
    ax.set_title("(b) Final validation loss against peak learning rate", fontsize=fs(11.5))
    ax.legend(fontsize=fs(10))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig6_owt.png")


def fig_results():
    names = ["LayerNorm", "BW, symmetric forward,\ngradient through the\nNewton-Schulz iterations",
             "BW, this invention,\nCholesky forward", "BW, this invention,\nsymmetric forward"]
    ms = [13.94, 21.55, 15.72, 15.77]
    steps = [5000, 4232, 4438, 4214]
    wall = [69.7, 91.2, 69.8, 66.5]
    colors = ["#999999", "#d98880", "#7fa7d9", "#1f4e9c"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    for ax, vals, title, fmt in zip(axes, (ms, steps, wall),
                                    ("ms per training step", "steps to reach\nLayerNorm's final loss",
                                     "wall time (s) to reach\nLayerNorm's final loss"),
                                    ("{:.2f}", "{:d}", "{:.1f}")):
        bars = ax.barh(range(4), vals, color=colors)
        ax.set_yticks(range(4))
        ax.set_yticklabels(names if ax is axes[0] else [""] * 4, fontsize=fs(9.5))
        ax.invert_yaxis()
        ax.set_title(title + "\n(lower is better)", fontsize=fs(11))
        for b, v in zip(bars, vals):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=fs(10))
        ax.set_xlim(0, max(vals) * 1.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("nanoGPT (6 layers, width 384), identical hyperparameters; BW rows are means of 3 seeds",
                 fontsize=fs(11.5), y=1.08)
    save(fig, "fig7_shakespeare.png")


if __name__ == "__main__":
    for f in (fig_whitening, fig_leak, fig_step, fig_streams, fig_block, fig_owt, fig_results):
        f()
    print("wrote", sorted(os.listdir(OUT)))
