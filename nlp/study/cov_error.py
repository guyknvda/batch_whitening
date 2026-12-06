"""Covariance-estimation error of BW against block size, from train.py --cov_dump_dir files.

Usage: python nlp/study/cov_error.py <dump_dir> <out.json>

Each dump holds, per BW layer and per training batch, the token sum and X^T X of
the layer input (model frozen at that step). Batches 0..K/2-1 give the
estimates, batches K/2..K-1 the reference covariance Sigma. Per block size c
(contiguous channel blocks, as in the model) and estimator (one batch, or the
running average with weight alpha on the newest batch):

  frob      paper's error: ||S_b - Sigma_b||_F on the correlation scale, mean over blocks
  frob_pred sqrt(c^2 / (2 V)), V = tokens per batch (/ alpha for the running average)
  spec      relative spectral error ||S_b - Sigma_b||_2 / ||Sigma_b||_2, mean over blocks
  spec_pred 2 sqrt(c / V) + c / V
  white     RMS deviation from white of the full output covariance on the reference,
            ||W Sigma W^T - I||_F / sqrt(C), W block-diagonal ZCA from the estimate
  white_blk the same with W from the reference blocks (no estimation noise): the part
            due to the dropped cross-block correlations
  cond      condition number of W Sigma W^T (geometric mean over estimates)
  cond_blk  the same for the reference-block W
  snd       stochastic normalization disturbance (Huang et al. 2019, 2020), RMS form:
            sqrt(E_i E_x ||G_i(x) - mean_j G_j(x)||^2 / C), G_i(x) = W_i (x - mu_i)
Layer values are averaged (geometric mean for cond).
"""
import glob
import json
import os
import sys

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"

BLOCKS = (8, 16, 32, 64, 128, 192, 384)
ALPHA = 0.7


def moments(s, q, n):
    mu = s / n
    return mu, q / n - torch.outer(mu, mu)


def blocks(A, c):
    C = A.shape[-1]
    return torch.stack([A[i:i + c, i:i + c] for i in range(0, C, c)])


def zca(A):
    e, V = torch.linalg.eigh(A)
    e = e.clamp_min(e[..., -1:] * 1e-12)
    return (V * e.rsqrt().unsqueeze(-2)) @ V.transpose(-1, -2)


def blockdiag(Wb):
    return torch.block_diag(*Wb)


def white_stats(W, Sigma):
    C = Sigma.shape[0]
    S = W @ Sigma @ W.T
    e = torch.linalg.eigvalsh(S)
    dev = torch.linalg.matrix_norm(S - torch.eye(C, dtype=S.dtype, device=S.device)).item() / C ** 0.5
    return dev, (e[-1] / e[0].clamp_min(1e-30)).item()


def layer_metrics(s, q, n):
    K = s.shape[0]
    est, ref = range(K // 2), range(K // 2, K)
    mu_r, Sig = moments(s[list(ref)].sum(0), q[list(ref)].sum(0), n * len(ref))
    d = Sig.diagonal().clamp_min(1e-30).rsqrt()
    corr = lambda A: d[:, None] * A * d[None, :]
    Sig_c = corr(Sig)
    batch = [moments(s[i], q[i], n) for i in est]
    ema, run = [], None
    for mu, S in batch:
        run = S if run is None else (1 - ALPHA) * run + ALPHA * S
        ema.append((mu, run))
    burn = min(8, len(ema) // 2)  # running average past its start-up
    out = {}
    for name, ests, V in (("batch", batch, n), ("ema", ema[burn:], n / ALPHA)):
        for c in BLOCKS:
            Rb = blocks(Sig_c, c)
            W_ref = blockdiag(zca(blocks(Sig, c)))
            wb, cb = white_stats(W_ref, Sig)
            frob, spec, white, cond, Ws, bs = [], [], [], [], [], []
            for mu, S in ests:
                Eb = blocks(corr(S), c) - Rb
                frob.append(torch.linalg.matrix_norm(Eb).mean().item())
                spec.append((torch.linalg.matrix_norm(Eb, ord=2) / torch.linalg.matrix_norm(Rb, ord=2)).mean().item())
                W = blockdiag(zca(blocks(S, c)))
                w, k = white_stats(W, Sig)
                white.append(w)
                cond.append(k)
                Ws.append(W)
                bs.append(W @ mu)
            Wm, bm = torch.stack(Ws).mean(0), torch.stack(bs).mean(0)
            M2 = Sig + torch.outer(mu_r, mu_r)
            snd = []
            for W, b in zip(Ws, bs):
                D, dv = W - Wm, b - bm
                snd.append((torch.trace(D @ M2 @ D.T) - 2 * dv @ D @ mu_r + dv @ dv).item())
            C = Sig.shape[0]
            out[f"{name}/{c}"] = dict(
                frob=float(np.mean(frob)), frob_pred=float(np.sqrt(c * c / (2 * V))),
                spec=float(np.mean(spec)), spec_pred=float(2 * np.sqrt(c / V) + c / V),
                white=float(np.mean(white)), white_blk=wb,
                cond=float(np.exp(np.mean(np.log(cond)))), cond_blk=cb,
                snd=float(np.sqrt(max(np.mean(snd), 0) / C)))
    return out


def main(dump_dir, out_path):
    res = {}
    for f in sorted(glob.glob(os.path.join(dump_dir, "step*.pt")), key=lambda p: int(p.split("step")[-1][:-3])):
        d = torch.load(f)
        n, S, Q = d["n"], d["sum"].double().to(DEV), d["xtx"].double().to(DEV)
        per_layer = [layer_metrics(S[l], Q[l], n) for l in range(S.shape[0])]
        step = {}
        for key in per_layer[0]:
            step[key] = {m: (float(np.exp(np.mean([np.log(p[key][m]) for p in per_layer])))
                             if m.startswith("cond") else float(np.mean([p[key][m] for p in per_layer])))
                         for m in per_layer[0][key]}
        step["layers"] = len(per_layer)
        step["tokens_per_batch"] = n
        res[str(d["step"])] = step
        print(f"step {d['step']}: {len(per_layer)} layers", flush=True)
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
