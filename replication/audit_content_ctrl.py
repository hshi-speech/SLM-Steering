"""Text-only control for the content probes: ridge from the e5 embedding of the QUESTION (384-d) to the gold-option
embedding, same folds; i.e. what a learned text prior alone achieves on the option-ranking task. Merged into the content JSON."""
import json, sys, numpy as np, torch
from probes import folds_for, cv_predict
E = torch.load("cache/opt_emb_e5.pt", map_location="cuda", weights_only=False); OPT, MASK, gold, Q = E["OPT"], E["MASK"], E["gold"], E["Q"]
N = OPT.shape[0]; Ygold = OPT[torch.arange(N, device="cuda"), gold.clamp_min(0)]
def rank_pred(P, idx):
    Pn = torch.nn.functional.normalize(P, dim=-1); return torch.einsum("nd,nkd->nk", Pn, OPT[idx]).masked_fill(~MASK[idx], -9).argmax(1)
score = lambda P, idx: float((rank_pred(P, idx) == gold[idx]).float().mean())
for f in sys.argv[1:]:
    c = json.load(open(f)); task = np.array(c["meta_task"]); sub = np.array(c["meta_sub"]); folds = folds_for(task, 5, seed=0)
    P, _ = cv_predict(Q, Ygold, folds, score, strata=task); p = rank_pred(P, torch.arange(N, device="cuda")).cpu().numpy(); g = gold.cpu().numpy()
    c["question_e5_probe_acc"] = float((p == g).mean()); c["per_example"]["question_e5"] = p.tolist()
    for s in c["sub_table"]: c["sub_table"][s]["question_e5"] = float((p[sub == s] == g[sub == s]).mean())
    for t in c["task_table"]: c["task_table"][t]["question_e5"] = float((p[task == t] == g[task == t]).mean())
    json.dump(c, open(f, "w")); print(f, "question-e5 learned text prior acc:", round(c["question_e5_probe_acc"], 3))
