"""Figures for ns_chol_invention_disclosure.md. Run with a Python that has matplotlib:
    /usr/bin/python3 nlp/docs/make_disclosure_figs.py
Writes nlp/docs/disclosure_figs/fig*.png.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disclosure_figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

VALUE = "#1f4e9c"  # forward value path
GRAD = "#c0392b"  # gradient path
SIDE = "#2e8b57"  # side stream / statistics update
GREY = "#555555"
FILL = {"value": "#e8eef9", "grad": "#fbeaea", "side": "#e6f4ec", "hist": "#f3f0e6", "plain": "#f5f5f5"}


def box(ax, x, y, w, h, text, kind="plain", edge=GREY, size=11, bold=False, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=FILL[kind],
                                ec=edge, lw=1.4, linestyle="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, color=GREY, dashed=False, lw=1.6, rad=0.0, text=None, toff=(0, 0.12), tsize=10, ha="center"):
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
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    marked = [np.argmax(X[:, 0] - X[:, 1]), np.argsort(X[:, 1])[-25]]
    for ax, (P, title, sub) in zip(axes, panels):
        ax.scatter(P[:, 0], P[:, 1], s=6, c="#7f9cc9", alpha=0.6)
        ax.scatter(P[marked, 0], P[marked, 1], s=70, c=["#c0392b", "#e67e22"], edgecolor="k", zorder=3)
        ax.axhline(0, color="#bbb", lw=0.8)
        ax.axvline(0, color="#bbb", lw=0.8)
        ax.set_aspect("equal")
        ax.set_xlim(-6, 8)
        ax.set_ylim(-5, 6)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("channel 1")
        ax.set_ylabel("channel 2")
        ax.text(0.5, -0.27, sub, transform=ax.transAxes, ha="center", fontsize=11)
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
        ax.text(x0, y0 + n_seq * s + 0.15, "current batch: 3 sequences, 8 positions each", fontsize=10)
        ax.text(x0 + t * s + s * 0.45, y0 - 0.35, "t", ha="center", fontsize=12, color=VALUE, fontweight="bold")
        ax.annotate("", (x0 + n_pos * s, y0 - 0.6), (x0, y0 - 0.6), arrowprops=dict(arrowstyle="-|>", color=GREY))
        ax.text(x0 + n_pos * s / 2, y0 - 0.95, "position in the sequence (time)", ha="center", fontsize=10,
                color=GREY)
        target = (x0 + t * s + s * 0.9, y0 + s + 0.27)
        if causal:
            box(ax, 6.3, 0.9, 3.4, 1.4, "statistics of previous\nbatches only: $\\mu_R,\\ W_R$", "hist", size=10.5)
            box(ax, 6.3, 3.5, 3.4, 0.9, "previous batches", "hist", size=10)
            arrow(ax, (8.0, 3.5), (8.0, 2.35), SIDE)
            arrow(ax, (6.3, 1.6), target, VALUE)
            ax.set_title("(b) This invention: the output at t uses only past statistics,\n"
                         "so it cannot depend on any later token", fontsize=12)
        else:
            box(ax, 6.3, 0.9, 3.4, 1.4, "statistics of the current\nbatch: $\\mu_B,\\ \\Sigma_B$", "grad", edge=GRAD, size=10.5)
            arrow(ax, (x0 + 6.0 * s, y0 + 3 * s), (7.4, 2.35), GRAD, rad=-0.35)
            ax.text(5.6, 3.45, "include future tokens", fontsize=10, color=GRAD)
            arrow(ax, (6.3, 1.6), target, GRAD)
            ax.set_title("(a) Standard batch whitening: future tokens (red) influence\n"
                         "the output at position t through the batch statistics", fontsize=12)
    save(fig, "fig2_causality.png")


def fig_step():
    fig, ax = canvas(15, 9.6)
    box(ax, 0.3, 6.3, 2.8, 2.0, "History buffers\n(from steps < t)\n$\\mu_R,\\ \\Sigma_R$\n$W_R$: whitening of $\\Sigma_R$",
        "hist", bold=False)
    box(ax, 0.3, 2.5, 2.8, 1.6, "Current batch\ninput $X$", "plain", bold=True)

    ax.text(3.9, 8.75, "FORWARD VALUE: what the next layer sees", color=VALUE, fontsize=12, fontweight="bold")
    box(ax, 3.9, 6.5, 3.5, 1.8, "$y_R = W_R\\,(x-\\mu_R)$, each token $x$\n\nfixed statistics from the past:\ncausal",
        "value", edge=VALUE)
    box(ax, 8.1, 6.5, 3.2, 1.8, "$y = y_R + z - \\mathrm{sg}(z)$\n\nvalue: $y_R$\ngradient: through $z$", "value",
        edge=VALUE)
    box(ax, 12.0, 6.5, 2.8, 1.8, "per-token\nnormalization\n(fused)\nto the next sublayer", "value", edge=VALUE)

    ax.text(3.9, 4.75, "GRADIENT PATH: what the backward pass differentiates", color=GRAD, fontsize=12,
            fontweight="bold")
    box(ax, 3.9, 2.3, 3.5, 2.1, "current batch: $\\mu_B,\\ \\Sigma_B$\n"
                                "$A_B$ = shrink$((1-m)\\Sigma_R + m\\Sigma_B)$\n"
                                "$L_B = \\mathrm{chol}(A_B)$\n$R = W_R L_B$, held constant", "grad", edge=GRAD,
        size=10.5)
    box(ax, 8.1, 2.3, 3.2, 2.1, "$z = R\\,L_B^{-1}(x-\\mu_B) + c$\n\nsame value as $y_R$,\n"
                                "but a function of $\\mu_B, \\Sigma_B$", "grad", edge=GRAD, size=10.5)
    box(ax, 12.0, 2.3, 2.8, 2.1, "Backward\nclosed-form Cholesky\ngradient through\n$\\mu_B, \\Sigma_B$ to $X$",
        "grad", edge=GRAD, size=10.5, dashed=True)

    arrow(ax, (3.1, 7.4), (3.9, 7.4), VALUE)
    arrow(ax, (2.6, 4.1), (3.9, 6.7), VALUE)
    arrow(ax, (3.1, 3.0), (3.9, 3.0), GRAD)
    arrow(ax, (2.6, 6.3), (3.9, 4.1), GREY, text="$\\Sigma_R,\\ W_R$", toff=(-0.75, 0.3), tsize=10)
    arrow(ax, (7.4, 7.4), (8.1, 7.4), VALUE)
    arrow(ax, (11.3, 7.4), (12.0, 7.4), VALUE)
    arrow(ax, (7.4, 3.35), (8.1, 3.35), GRAD)
    arrow(ax, (9.7, 4.4), (9.7, 6.5), GRAD, text="$+z-\\mathrm{sg}(z)$", toff=(0.12, -0.1), ha="left")
    arrow(ax, (13.4, 6.5), (13.4, 4.4), GRAD, dashed=True, text="loss gradient", toff=(0.12, -0.1), ha="left")

    box(ax, 3.9, 0.2, 10.9, 1.4, "Update for step t+1, on a side stream, off the critical path:\n"
                                 "$\\mu_R \\leftarrow (1-m)\\mu_R + m\\mu_B$,   "
                                 "$\\Sigma_R \\leftarrow (1-m)\\Sigma_R + m\\Sigma_B$,   "
                                 "next $W_R$ = whitening of $A_B$\n"
                                 "($L_B^{-1}$ for a Cholesky forward; Newton-Schulz $A_B^{-1/2}$, "
                                 "computed during the backward pass, for a symmetric forward)", "side", edge=SIDE,
        size=10.5)
    arrow(ax, (13.4, 2.3), (13.4, 1.6), SIDE)
    ax.plot([3.9, 0.1, 0.1], [0.9, 0.9, 7.3], color=SIDE, lw=1.6)
    arrow(ax, (0.1, 7.3), (0.3, 7.3), SIDE)
    ax.text(0.2, 1.1, "becomes the\nhistory of step t+1", fontsize=10, color=SIDE)
    save(fig, "fig3_training_step.png")


def fig_streams():
    fig, ax = canvas(15, 6.6)

    def lane(y, label):
        ax.text(0.1, y + 0.3, label, fontsize=11, fontweight="bold", va="center")
        ax.plot([2.3, 14.9], [y - 0.12, y - 0.12], color="#ccc", lw=0.8)

    def blk(x, y, w, text, kind, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="round,pad=0.01,rounding_size=0.08", fc=FILL[kind],
                                    ec=edge, lw=1.2))
        ax.text(x + w / 2, y + 0.31, text, ha="center", va="center", fontsize=9.5)
        return x + w

    ax.text(0.1, 6.35, "(a) Conventional batch whitening: the whitening chain runs in series with the main computation",
            fontsize=12)
    lane(5.4, "GPU")
    x = 2.4
    for w, t, k, e in [(1.1, "batch stats", "grad", GRAD), (1.5, "factorize or\niterate", "grad", GRAD),
                       (1.1, "whiten X", "value", VALUE), (2.6, "rest of forward", "plain", GREY),
                       (2.8, "rest of backward", "plain", GREY), (1.9, "gradient through\nfactorization", "grad",
                                                                       GRAD), (1.1, "dX", "value", VALUE)]:
        x = blk(x, 5.4, w, t, k, e) + 0.05
    ax.annotate("", (x, 4.95), (2.4, 4.95), arrowprops=dict(arrowstyle="<->", color=GREY))
    ax.text((x + 2.4) / 2, 4.6, "step time", ha="center", fontsize=10, color=GREY)

    ax.text(0.1, 3.85, "(b) This invention: the forward needs only $W_R$ from the previous step; the whitening work "
                       "runs on a side stream", fontsize=12)
    lane(2.85, "Main stream")
    lane(1.55, "Side stream")
    x = 2.4
    x_fwd = x
    x = blk(x, 2.85, 1.6, "whiten X with $W_R$\n+ per-token norm", "value", VALUE) + 0.05
    x = blk(x, 2.85, 2.6, "rest of forward", "plain", GREY) + 0.05
    x_bwd = x
    x = blk(x, 2.85, 2.8, "rest of backward", "plain", GREY) + 0.05
    x_dx = x
    x_end = blk(x, 2.85, 1.6, "dX: two matrix\nproducts", "value", VALUE)
    s1 = blk(x_fwd + 0.4, 1.55, 3.3, "batch stats, running update,\nCholesky $L_B$ and $R$", "side", SIDE)
    s2 = blk(x_bwd + 0.4, 1.55, 3.0, "Newton-Schulz: next $W_R$\n(symmetric forward)", "side", SIDE)
    ax.annotate("", (x_dx + 0.1, 2.85), (s1, 2.0), arrowprops=dict(arrowstyle="-|>", color=SIDE, ls="--"))
    ax.text(s1 + 0.15, 1.6, "event E1", fontsize=10, color=SIDE)
    ax.annotate("", (x_end + 0.9, 2.0), (s2, 1.86), arrowprops=dict(arrowstyle="-|>", color=SIDE, ls="--"))
    ax.text(x_end + 0.1, 2.1, "E2: next step", fontsize=10, color=SIDE)
    ax.annotate("", (x_end, 1.05), (2.4, 1.05), arrowprops=dict(arrowstyle="<->", color=GREY))
    ax.text((x_end + 2.4) / 2, 0.7, "step time: the whitening work overlaps the main computation",
            ha="center", fontsize=10, color=GREY)
    ax.text(14.9, 0.2, "schematic, not to scale", ha="right", fontsize=9, color=GREY, style="italic")
    save(fig, "fig4_streams.png")


def fig_block():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("(a) Placement in a transformer block", fontsize=12)
    box(ax, 1.2, 0.2, 3, 0.8, "residual stream", "plain")
    box(ax, 1.2, 1.7, 3, 0.9, "attention sublayer", "plain")
    box(ax, 1.2, 3.3, 3, 1.5, "causal BW layer:\nwhitening + fused\nper-token norm", "value", edge=VALUE, bold=True)
    box(ax, 1.2, 5.5, 3, 0.9, "MLP", "plain")
    box(ax, 1.2, 7.0, 3, 0.8, "residual stream", "plain")
    for a, b in [(1.0, 1.7), (2.6, 3.3), (4.8, 5.5), (6.4, 7.0)]:
        arrow(ax, (2.7, a), (2.7, b))
    ax.text(4.35, 3.75, "in place of the\nMLP's LayerNorm", fontsize=10, color=VALUE)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("(b) At inference the whitening is a fixed linear map", fontsize=12)

    def row(y, title, chain, result):
        ax.text(0.1, y + 1.55, title, fontsize=11, fontweight="bold")
        x = 0.1
        for i, (t, k, e) in enumerate(chain):
            box(ax, x, y, 1.45, 1.0, t, k, edge=e, size=10.5)
            if i:
                arrow(ax, (x - 0.35, y + 0.5), (x, y + 0.5))
            x += 1.8
        arrow(ax, (x - 0.3, y + 0.5), (x + 0.2, y + 0.5), SIDE, lw=2.2)
        box(ax, x + 0.25, y - 0.15, 9.9 - x - 0.25, 1.3, result, "side", edge=SIDE, size=10.5)

    row(4.9, "Per-token norm before the whitening, or none: exact fold",
        [("$x$", "plain", GREY), ("$W_R(x-\\mu_R)$", "value", VALUE), ("$W_{\\mathrm{lin}}$", "plain", GREY)],
        "one matrix\n$W' = W_{\\mathrm{lin}} W_R$, bias folded\nno added latency")
    row(1.3, "Per-token norm after the whitening (as tested here)",
        [("$W_R(x-\\mu_R)$", "value", VALUE), ("per-token\nnorm", "value", VALUE),
         ("$W_{\\mathrm{lin}}$", "plain", GREY)],
        "one matrix product with\nstacked weights, then a\nper-token scale")
    save(fig, "fig5_placement_inference.png")


def fig_results():
    names = ["LayerNorm", "BW, Newton-Schulz ZCA,\ngradient through iterations\n(prior approach)",
             "BW, this invention,\nCholesky forward", "BW, this invention,\nsymmetric forward"]
    ms = [13.94, 21.55, 15.72, 15.77]
    steps = [5000, 4232, 4438, 4214]
    wall = [69.7, 91.2, 69.8, 66.5]
    colors = ["#999999", "#d98880", "#7fa7d9", "#1f4e9c"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, vals, title, fmt in zip(axes, (ms, steps, wall),
                                    ("ms per training step", "steps to reach LayerNorm's final loss",
                                     "wall time to reach LayerNorm's final loss (s)"),
                                    ("{:.2f}", "{:d}", "{:.1f}")):
        bars = ax.barh(range(4), vals, color=colors)
        ax.set_yticks(range(4))
        ax.set_yticklabels(names if ax is axes[0] else [""] * 4, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_title(title + "\n(lower is better)", fontsize=11)
        for b, v in zip(bars, vals):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=10)
        ax.set_xlim(0, max(vals) * 1.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("nanoGPT (6 layers, width 384), identical hyperparameters; BW rows are means of 3 seeds",
                 fontsize=11.5, y=1.05)
    save(fig, "fig6_results.png")


if __name__ == "__main__":
    for f in (fig_whitening, fig_leak, fig_step, fig_streams, fig_block, fig_results):
        f()
    print("wrote", sorted(os.listdir(OUT)))
