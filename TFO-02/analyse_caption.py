"""Part 2 analysis: caption -> text-only answer vs end-to-end, by cell / task; cross-model matrix; caption mention rates."""
import sys, os, json, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo2.common import CFG, items, load_perm_logits, ROOT, masked_argmax, cell_of, CELLS, table
sys.path.insert(0, os.path.join(ROOT, "..", "TFO-01"))
from tfo.stats import cluster_bootstrap_diff, mcnemar_exact
_prefix = re.compile(r"^\(([A-Ha-h])\)\s*")
TAGS = list(CFG["models"])

def per_item(vals, ids):
    d = {}
    for v, i in zip(vals, ids): d.setdefault(int(i), []).append(v)
    return {i: float(np.mean(v)) for i, v in d.items()}

def main():
    it = items(); N = len(it); tb = table(); chs = tb.column("choices").to_pylist()
    hashes = np.array([m["audio_hash"] for m in it]); tasks = np.array([m["task"] for m in it])
    # end-to-end (TFO-01 formal) per row, and cells from r=0
    E2E = {}; cells = {}
    for tag in TAGS:
        P = load_perm_logits(tag); rows = P["rows"]
        ok = np.array([masked_argmax(P["LOG"]["audio"][ri], r["K"]) == r["gold_pos"] for ri, r in enumerate(rows)], float)
        E2E[tag] = {"rows": rows, "ok": ok, "item": per_item(ok, [r["item"] for r in rows]), "key": {(r["item"], r["r"]): ri for ri, r in enumerate(rows)}}
        c = np.empty(N, dtype=object)
        for ri, r in enumerate(rows):
            if r["r"] != 0: continue
            a = masked_argmax(P["LOG"]["audio"][ri], r["K"]); s = masked_argmax(P["LOG"]["silence"][ri], r["K"]); g = r["gold_pos"]
            c[r["item"]] = cell_of(s == g, a == g, a == s)
        cells[tag] = c
    out = {"cells": {tag: {c: int((cells[tag] == c).sum()) for c in CELLS} for tag in TAGS}, "runs": {}, "captions": {}, "missing": []}
    # ---- caption stats and mention rates (agnostic and aware)
    def mentions(caption, option):
        o = _prefix.sub('', option).strip().lower(); o = re.sub(r"[^a-z0-9 ]", " ", o).strip()
        if len(o) < 3: return False
        return re.search(r"\b" + re.escape(o) + r"\b", caption.lower()) is not None
    for tag in TAGS:
        for variant in ["agnostic", "aware"]:
            p = os.path.join(ROOT, "results", f"captions_{tag}_{variant}.jsonl")
            if not os.path.exists(p): out["missing"].append(p); continue
            caps = {}
            for l in open(p):
                r = json.loads(l); caps[r["audio_hash"] if variant == "agnostic" else r["item"]] = r
            got = []; gm = []; dm = []; ntok = []; trunc = []
            for i in range(N):
                key = it[i]["audio_hash"] if variant == "agnostic" else i
                if key not in caps: continue
                r = caps[key]; cap = r["caption"]; ch = chs[i]; g = it[i]["gold_orig"]
                got.append(i); ntok.append(r["n_tokens"]); trunc.append(r["truncated"])
                gm.append(mentions(cap, ch[g])); dm.append(any(mentions(cap, ch[j]) for j in range(len(ch)) if j != g))
            got = np.array(got); gm = np.array(gm); dm = np.array(dm)
            st = {"n_items_covered": int(len(got)), "mean_tokens": float(np.mean(ntok)), "truncated_rate": float(np.mean(trunc)), "gold_mention_rate": float(gm.mean()), "distractor_mention_rate": float(dm.mean()),
                  "gold_only_rate": float((gm & ~dm).mean()), "by_cell": {}}
            for c in CELLS:
                m = np.array([cells[tag][i] == c for i in got])
                if m.sum(): st["by_cell"][c] = {"n": int(m.sum()), "gold_mention": float(gm[m].mean()), "distractor_mention": float(dm[m].mean()), "gold_only": float((gm[m] & ~dm[m]).mean())}
            st["by_task"] = {t: {"gold_mention": float(gm[tasks[got] == t].mean()), "distractor_mention": float(dm[tasks[got] == t].mean())} for t in ["sound", "music", "speech"]}
            out["captions"][f"{tag}_{variant}"] = st
    # ---- text-only answering runs
    for target in TAGS:
        for src, variant in [("none", "none")] + [(s, v) for s in TAGS for v in ["agnostic", "aware"]]:
            p = os.path.join(ROOT, "results", f"textans_{target}__{src}_{variant}.npz")
            if not os.path.exists(p): out["missing"].append(p); continue
            z = np.load(p, allow_pickle=True); LOG = z["LOG"]; rows = json.loads(str(z["rows"]))
            ok = np.array([masked_argmax(LOG[k], r["K"]) == r["gold_pos"] for k, r in enumerate(rows)], float)
            item_ok = per_item(ok, [r["item"] for r in rows]); ids = sorted(item_ok)
            e2e = E2E[target]; e_rows = np.array([e2e["ok"][e2e["key"][(r["item"], r["r"])]] for r in rows])
            cap_i = np.array([item_ok[i] for i in ids]); e_i = np.array([e2e["item"][i] for i in ids]); clus = hashes[ids]
            dlt, lo, hi, _ = cluster_bootstrap_diff(e_i, cap_i, clus)
            run = {"n_rows": len(rows), "n_items": len(ids), "acc_rows": float(ok.mean()), "acc_items": float(cap_i.mean()), "e2e_acc_items": float(e_i.mean()), "delta_vs_e2e": dlt, "ci95": [lo, hi],
                   "two_by_two_rows": {"both_right": int(((e_rows == 1) & (ok == 1)).sum()), "e2e_wrong_cap_right": int(((e_rows == 0) & (ok == 1)).sum()),
                                       "e2e_right_cap_wrong": int(((e_rows == 1) & (ok == 0)).sum()), "both_wrong": int(((e_rows == 0) & (ok == 0)).sum())},
                   "mcnemar_rows_p": mcnemar_exact(int(((e_rows == 1) & (ok == 0)).sum()), int(((e_rows == 0) & (ok == 1)).sum())),
                   "by_task": {t: {"cap": float(cap_i[tasks[ids] == t].mean()), "e2e": float(e_i[tasks[ids] == t].mean())} for t in ["sound", "music", "speech"]},
                   "by_cell_of_target": {}}
            for c in CELLS:
                m = np.array([cells[target][i] == c for i in ids])
                if m.sum(): run["by_cell_of_target"][c] = {"n": int(m.sum()), "cap_acc": float(cap_i[m].mean()), "e2e_acc": float(e_i[m].mean())}
            out["runs"][f"{target}__{src}_{variant}"] = run
    # ---- cross-model matrices (acc_items)
    for variant in ["agnostic", "aware"]:
        out[f"matrix_{variant}"] = {t: {s: out["runs"].get(f"{t}__{s}_{variant}", {}).get("acc_items") for s in TAGS} for t in TAGS}
    out["text_only_none"] = {t: out["runs"].get(f"{t}__none_none", {}).get("acc_items") for t in TAGS}
    json.dump(out, open(os.path.join(ROOT, "results", "caption_analysis.json"), "w"), indent=1)
    print("captions:", json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ["by_cell", "by_task"]} for k, v in out["captions"].items()}, indent=1))
    for k, v in out["runs"].items():
        print(f"{k}: items acc {v['acc_items']*100:.1f} vs e2e {v['e2e_acc_items']*100:.1f} (Δ{v['delta_vs_e2e']*100:+.1f} CI {[round(x*100,1) for x in v['ci95']]}) 2x2 {v['two_by_two_rows']} by cell " +
              ", ".join(f"{c}:{x['cap_acc']*100:.0f}/{x['e2e_acc']*100:.0f}" for c, x in v["by_cell_of_target"].items()))
    print("missing:", len(out["missing"]))

if __name__ == "__main__":
    main()
