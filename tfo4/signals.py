"""Row-level quantities for a path P against B (label-free). d_c = z_c(b) - z_c(a) for the fixed content pair of the row."""
import numpy as np
from .data import POOL


def pair_quantities(D, P="L"):
    """Returns dict of arrays over all rows (NaN where undefined / condition missing)."""
    R = D.R; idx = np.arange(R); a = D.A["B"]; b = D.A[P]; dis = a != b
    out = {"a": a, "b": b, "disagree": dis}
    def d(c):
        if c not in D.Z: return np.full(R, np.nan)
        return D.Z[c][idx, b] - D.Z[c][idx, a]
    for c in list(D.Z): out[f"d_{c}"] = d(c)
    out["G"] = -out["d_B"]
    # rank of b in B (1 = top); margin / entropy of B
    zB = D.Z["B"]; rank_b = np.array([1 + int((zB[i, :D.K[i]] > zB[i, b[i]]).sum()) for i in range(R)]); out["rank_b_B"] = rank_b
    srt = np.array([np.sort(zB[i, :D.K[i]])[::-1][:2] for i in range(R)]); out["margin2_B"] = srt[:, 0] - srt[:, 1]
    pB = np.exp(D.LS["B"]); pB = np.where(np.isfinite(D.LS["B"]), pB, 0.0); out["entropy_B"] = -(pB * np.where(pB > 0, np.log(np.maximum(pB, 1e-12)), 0)).sum(1)
    out["conf_B_a"] = pB[idx, a]; pP = np.where(np.isfinite(D.LS[P]), np.exp(D.LS[P]), 0.0); out["conf_P_b"] = pP[idx, b]; out["conf_diff"] = out["conf_P_b"] - out["conf_B_a"]
    others = [c for c in POOL if c not in ("B", P) and c in D.A]
    out["support_other"] = np.mean([D.A[c] == b for c in others], axis=0) if others else np.full(R, np.nan)
    out["consensus_all"] = np.mean([D.A[c] == b for c in POOL if c in D.A], axis=0)
    # cross-rotation content consistency of B's a and P's b (label-free, needs the item's other rotations)
    cont_a = np.array([D.rows[i]["perm"][a[i]] for i in range(R)]); cont_b = np.array([D.rows[i]["perm"][b[i]] for i in range(R)])
    contB = {}; contP = {}
    for i in range(R): contB.setdefault(D.item[i], []).append(D.rows[i]["perm"][a[i]]); contP.setdefault(D.item[i], []).append(D.rows[i]["perm"][b[i]])
    out["cons_B_item"] = np.array([np.mean(np.array(contB[D.item[i]]) == cont_a[i]) for i in range(R)]); out["cons_P_item"] = np.array([np.mean(np.array(contP[D.item[i]]) == cont_b[i]) for i in range(R)])
    out["cont_a"] = cont_a; out["cont_b"] = cont_b
    # acoustic differences (shared real logits; negative controls kept standalone)
    out["dS"] = out["d_B"] - out["d_B_S"]
    if P == "L": out["d2S"] = out["d_L"] - out["d_LS"]; out["d2M"] = out["d_L"] - out["d_LM"]
    elif P == "FQ": out["d2S"] = out["d_FQ"] - out["d_FQ_S"]; out["d2M"] = np.full(R, np.nan)
    else: out["d2S"] = np.full(R, np.nan); out["d2M"] = np.full(R, np.nan)
    out["dS01"] = out["d_X"] - out["d_S"]; out["dM01"] = out["d_X"] - out["d_M"]
    out["cd_B"] = 2 * out["d_B"] - out["d_B_S"]; out["cd_P"] = 2 * out[f"d_{P}"] - (out["d_LS"] if P == "L" else (out["d_FQ_S"] if P == "FQ" else np.nan))
    out["avg_pref"] = out[f"d_{P}"] + out["d_B"]   # > 0  <=>  equal-weight average of B and P prefers b
    return out


def strength(dS):
    s = np.where(np.abs(dS) <= 0.125, "flat", np.where(np.abs(dS) <= 0.5, "moderate", "strong")); return s
