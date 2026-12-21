"""Part 4: dataset version check against the official MMAU test-mini metadata, the audio-necessary subset, and label-error candidates."""
import sys, json, os, re, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo2.common import CFG, items, load_perm_logits, LETTERS, ROOT, table, masked_argmax
sys.path.insert(0, os.path.join(ROOT, "..", "TFO-01"))
from tfo.stats import cluster_bootstrap_diff
_prefix = re.compile(r"^\(([A-Ha-h])\)\s*")
norm = lambda s: _prefix.sub('', s).strip().lower()

def main(official_json=None):
    it = items(); out = {}
    tb = table(); q = tb.column("instruction").to_pylist(); ch = tb.column("choices").to_pylist(); ans = tb.column("answer").to_pylist()
    # ---- version check
    if official_json and os.path.exists(official_json):
        off = {o["id"]: o for o in json.load(open(official_json))}
        matched = [i for i in range(len(it)) if it[i]["id"] in off]
        same_q = sum(off[it[i]["id"]]["question"].strip() == q[i].strip() for i in matched)
        same_ans = sum(norm(off[it[i]["id"]]["answer"]) == norm(ans[i]) for i in matched)
        same_choices = sum([norm(c) for c in off[it[i]["id"]]["choices"]] == [norm(c) for c in ch[i]] for i in matched)
        changed = [{"item": i, "id": it[i]["id"], "task": it[i]["task"], "sub": it[i]["sub"], "ours_q": q[i], "official_q": off[it[i]["id"]]["question"],
                    "ours_choices": ch[i], "official_choices": off[it[i]["id"]]["choices"], "ours_answer": ans[i], "official_answer": off[it[i]["id"]]["answer"]}
                   for i in matched if norm(off[it[i]["id"]]["answer"]) != norm(ans[i]) or [norm(c) for c in off[it[i]["id"]]["choices"]] != [norm(c) for c in ch[i]] or off[it[i]["id"]]["question"].strip() != q[i].strip()]
        out["version_check"] = {"official_source": "https://raw.githubusercontent.com/Sakshi113/MMAU/main/mmau-test-mini.json (MMAU-v05.15.25 per repo README)",
                                "n_official": len(off), "n_ours": len(it), "ids_matched": len(matched), "same_question": same_q, "same_choices": same_choices, "same_answer": same_ans,
                                "n_items_any_difference": len(changed), "answer_changed": sum(norm(c["ours_answer"]) != norm(c["official_answer"]) for c in changed),
                                "answer_changed_by_task": {t: sum(norm(c["ours_answer"]) != norm(c["official_answer"]) and c["task"] == t for c in changed) for t in ["sound", "music", "speech"]}}
        json.dump(changed, open(os.path.join(ROOT, "results", "version_diff_items.json"), "w"), indent=1, ensure_ascii=False)
        changed_ids = {c["item"] for c in changed if norm(c["ours_answer"]) != norm(c["official_answer"])}
    else:
        out["version_check"] = {"status": "official json not available"}; changed_ids = set()
    # ---- per-model predictions (formal caches)
    P = {tag: load_perm_logits(tag) for tag in CFG["models"]}
    content = {}; silence_wrong_r0 = {}; silence_wrong_all = {}; native_item = {}; vote_item = {}
    for tag, p in P.items():
        rows = p["rows"]; cont = {}; sw0 = set(); swall = {}; nat = {}
        for ri, r in enumerate(rows):
            a = masked_argmax(p["LOG"]["audio"][ri], r["K"]); s = masked_argmax(p["LOG"]["silence"][ri], r["K"])
            cont.setdefault(r["item"], []).append(r["perm"][a]); nat.setdefault(r["item"], []).append(float(a == r["gold_pos"]))
            if r["r"] == 0 and s != r["gold_pos"]: sw0.add(r["item"])
            swall.setdefault(r["item"], []).append(s != r["gold_pos"])
        content[tag] = cont; silence_wrong_r0[tag] = sw0; silence_wrong_all[tag] = {i for i, v in swall.items() if all(v)}
        native_item[tag] = {i: float(np.mean(v)) for i, v in nat.items()}
        vote = {}; soft = {}
        for ri, r in enumerate(rows):
            x = p["LOG"]["audio"][ri][:r["K"]].astype(np.float64); z = x - x.max(); z = z - np.log(np.exp(z).sum())
            d_ = soft.setdefault(r["item"], np.zeros(8))
            for pos in range(r["K"]): d_[r["perm"][pos]] += z[pos]
        for i, v in cont.items():
            vals, cnts = np.unique(v, return_counts=True); best = vals[cnts == cnts.max()]
            pick = best[np.argmax(soft[i][best])] if len(best) > 1 else best[0]   # ties -> soft score (same rule as debias.py)
            vote[i] = float(pick == it[i]["gold_orig"])
        vote_item[tag] = vote
    # TFO-01 main rule and debias predictions per item
    main_item = {}; deb_item = {}
    for tag in CFG["models"]:
        m = {}
        for l in open(os.path.join(ROOT, "..", "TFO-01", "results", f"pred_fml_{tag}.jsonl")):
            r = json.loads(l); gpos = (it[r["item"]]["gold_orig"] - r["r"]) % r["K"]; m.setdefault(r["item"], []).append(float(r["main"] == gpos))
        main_item[tag] = {i: float(np.mean(v)) for i, v in m.items()}
        f = os.path.join(ROOT, "results", f"debias_pred_{tag}.npz")
        if os.path.exists(f):
            z = np.load(f); d = {}
            for pr, g, i in zip(z["pred"], z["gold"], z["item"]): d.setdefault(int(i), []).append(float(pr == g))
            deb_item[tag] = {i: float(np.mean(v)) for i, v in d.items()}
    # ---- audio-necessary subsets
    allm = list(CFG["models"]); n = len(it)
    union0 = set.union(*[silence_wrong_r0[t] for t in allm]); inter0 = set.intersection(*[silence_wrong_r0[t] for t in allm])
    unionS = set.union(*[silence_wrong_all[t] for t in allm]); interS = set.intersection(*[silence_wrong_all[t] for t in allm])
    subsets = {"all": set(range(n)), "union_r0": union0, "intersection_r0": inter0, "union_stable": unionS, "intersection_stable": interS}
    for t in allm: subsets[f"own_r0_{t}"] = silence_wrong_r0[t]; subsets[f"own_stable_{t}"] = silence_wrong_all[t]
    out["subset_sizes"] = {k: len(v) for k, v in subsets.items()}
    out["subset_by_task"] = {k: {tk: sum(it[i]["task"] == tk for i in v) for tk in ["sound", "music", "speech"]} for k, v in subsets.items() if not k.startswith("own_stable")}
    res = {}
    for sname, S in subsets.items():
        S = sorted(S); res[sname] = {"n": len(S)}
        for tag in allm:
            if sname.startswith("own_") and not sname.endswith(tag): continue
            clus = np.array([it[i]["audio_hash"] for i in S]); nat = np.array([native_item[tag][i] for i in S])
            row = {"native": float(nat.mean()) if len(S) else None}
            for name, dct in [("vote", vote_item[tag]), ("tfo1_main", main_item[tag]), ("debias_fullprior", deb_item.get(tag))]:
                if dct is None or not len(S): row[name] = None; continue
                v = np.array([dct[i] for i in S]); d, lo, hi, _ = cluster_bootstrap_diff(nat, v, clus, n_boot=4000)
                row[name] = {"acc": float(v.mean()), "delta": d, "ci95": [lo, hi]}
            res[sname][tag] = row
    out["subset_results"] = res
    # ---- label-error candidates: consistent same non-gold content across all rotations in all three models
    cands = []
    for i in range(n):
        per = {}
        for tag in allm:
            v = set(content[tag][i]); per[tag] = list(v)
        singles = [per[t][0] for t in allm if len(per[t]) == 1]
        if len(singles) == 3 and len(set(singles)) == 1 and singles[0] != it[i]["gold_orig"]:
            cands.append({"item": i, "id": it[i]["id"], "task": it[i]["task"], "sub": it[i]["sub"], "dataset": it[i]["dataset"], "question": q[i], "choices": ch[i],
                          "gold": ch[i][it[i]["gold_orig"]], "consensus": ch[i][singles[0]], "n_models": 3, "official_answer_changed": i in changed_ids,
                          "official_answer": (json.load(open(official_json)) if False else None)})
    # extend with old single-order caches (R1-AQA, Omni-7B): original and rotated orders
    extra = {}
    for name, files in {"r1aqa": ["mmau_r1aqa.pt", "mmau_r1aqa_rot.pt"], "omni7b": ["mmau_qwen25omni.pt", "mmau_qwen25omni_rot.pt"]}.items():
        cont = {}
        for f in files:
            pth = os.path.join(ROOT, "..", "cache", f)
            if not os.path.exists(pth): continue
            d = torch.load(pth, map_location="cpu", weights_only=False, mmap=True)
            for m in d["meta"]:
                i = m["i"]; K = m["n_choices"]; r = (it[i]["gold_orig"] - m["gold"]) % K if d.get("rotate") else 0
                perm = [(j + r) % K for j in range(K)]; a = masked_argmax(d["LOG"]["audio"][i].numpy(), K); cont.setdefault(i, []).append(perm[a])
        extra[name] = cont
    for c in cands:
        i = c["item"]; agree = 3
        for name, cont in extra.items():
            v = set(cont.get(i, [])); c[f"{name}_contents"] = [ch[i][x] for x in sorted(v)]
            if len(v) == 1 and ch[i][list(v)[0]] == c["consensus"]: agree += 1
        c["n_models"] = agree
    if official_json and os.path.exists(official_json):
        off = {o["id"]: o for o in json.load(open(official_json))}
        for c in cands: c["official_answer"] = off.get(c["id"], {}).get("answer")
    cands.sort(key=lambda c: -c["n_models"])
    json.dump(cands, open(os.path.join(ROOT, "results", "label_candidates.json"), "w"), indent=1, ensure_ascii=False)
    out["label_candidates"] = {"n_3model_consensus_nongold": len(cands), "n_by_models_agree": {k: sum(c["n_models"] == k for c in cands) for k in [3, 4, 5]},
                               "official_answer_changed_among_candidates": sum(c["official_answer_changed"] for c in cands),
                               "official_answer_equals_consensus": sum(norm(c["official_answer"] or "") == norm(c["consensus"]) for c in cands),
                               "base_rate_answer_changed": len(changed_ids) / n, "by_task": {t: sum(c["task"] == t for c in cands) for t in ["sound", "music", "speech"]}}
    # how do the three models do on items whose official answer changed vs not (using ours as gold)
    if changed_ids:
        out["accuracy_on_changed_items"] = {tag: {"changed": float(np.mean([native_item[tag][i] for i in changed_ids])), "unchanged": float(np.mean([native_item[tag][i] for i in range(n) if i not in changed_ids]))} for tag in allm}
    json.dump(out, open(os.path.join(ROOT, "results", "subset_labels.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "subset_results"}, indent=1, ensure_ascii=False))
    for s, r in res.items():
        print(s, r["n"], {t: ({k: (round(v["acc"]*100, 1) if isinstance(v, dict) else (round(v*100, 1) if v is not None else None)) for k, v in rr.items()}) for t, rr in r.items() if t != "n"})

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
