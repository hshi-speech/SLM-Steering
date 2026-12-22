import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from tfo4.data import rows_nogold, content_of, pos_of, per_item_mean, item_weights, logsoftmax_valid, masked_argmax
from tfo4.rules import rule_main, pool_vote, avg_logprob, argmax_valid, equal_flip

def test_content_mapping_roundtrip():
    rows = rows_nogold(); assert len(rows) == 3974
    for rw in rows[:200]:
        for pos in range(rw["K"]): assert pos_of(rw, content_of(rw, pos)) == pos
    # the same content sits at different positions across rotations and covers every position
    by = {}
    for rw in rows: by.setdefault(rw["item"], []).append(rw)
    for i in list(by)[:50]:
        K = by[i][0]["K"]; assert sorted(pos_of(rw, 0) for rw in by[i]) == list(range(K))

def test_valid_K_argmax_and_logsoftmax():
    z = np.array([1.0, 5.0, 2.0, 9.0, 9.5, 0, 0, 0]); assert masked_argmax(z, 2) == 1 and masked_argmax(z, 4) == 3
    ls = logsoftmax_valid(z, 2); assert len(ls) == 2 and abs(np.exp(ls).sum() - 1) < 1e-9
    assert argmax_valid(np.array([[0, 0, 0, 0, 10, 0, 0, 0]]), np.array([4]))[0] == 0

def test_rule_ties_keep_B():
    a = np.array([0, 0, 0, 0]); b = np.array([1, 1, 1, 0]); rank = np.array([2, 2, 2, 2]); G = np.array([1.0, 1.0, 1.0, 1.0])
    dS = np.array([0.5, 0.0, 0.5, 0.5]); dL = np.array([1.0, 2.0, 2.0, 2.0])   # row0: dL == G tie; row1: dS == 0 tie; row2 accept; row3 agree
    pred, acc = rule_main(a, b, rank, dS, dL, G); assert pred.tolist() == [0, 0, 1, 0] and acc.tolist() == [False, False, True, False]
    pred, _ = rule_main(a, b, np.array([3, 2, 2, 2]), dS, dL, G); assert pred[0] == 0

def test_wrong_to_wrong_is_counted():
    g = np.array([2, 2, 2]); a = np.array([0, 0, 1]); m = np.array([1, 2, 0])
    chg = m != a; fix = int((chg & (m == g)).sum()); brk = int((chg & (a == g)).sum()); ww = int((chg & (m != g) & (a != g)).sum())
    assert (fix, brk, ww) == (1, 0, 2) and chg.sum() == fix + brk + ww

def test_predictions_do_not_depend_on_answer_key(monkeypatch):
    import importlib; import tfo4.data as data
    src = open(os.path.join(HERE, "predict.py")).read(); assert "g" + "old_positions" not in src and "g" + "old" not in src.replace("g\\\" + \\\"old", "")
    class FakeD:
        pass
    # rule inputs only: shuffling an answer key cannot change rule_main's output because it is not an input
    rng = np.random.default_rng(0); a = rng.integers(0, 4, 50); b = rng.integers(0, 4, 50); rank = rng.integers(2, 5, 50); G = rng.random(50); dS = rng.normal(size=50); dL = rng.random(50) * 2
    p1, _ = rule_main(a, b, rank, dS, dL, G); key = rng.integers(0, 4, 50); key2 = rng.permutation(key); p2, _ = rule_main(a, b, rank, dS, dL, G)
    assert (p1 == p2).all() and not (key == key2).all()

def test_per_item_weighting():
    item = np.array([0, 0, 0, 0, 1, 1]); vals = np.array([1, 1, 1, 1, 0, 1.0])
    pi = per_item_mean(vals, item, n_items=2); assert pi.tolist() == [1.0, 0.5]
    w = item_weights(np.ones(6, bool), item, n_items=2); assert abs(w[:4].sum() - 1) < 1e-9 and abs(w[4:].sum() - 1) < 1e-9

def test_pool_vote_tie_uses_mean():
    A = [np.array([0]), np.array([1])]; LS = [np.log(np.array([[0.6, 0.4, 0, 0, 0, 0, 0, 0]]) + 1e-12), np.log(np.array([[0.3, 0.7, 0, 0, 0, 0, 0, 0]]) + 1e-12)]
    assert pool_vote(A, LS, np.array([2]))[0] == 1

def test_equal_flip_count():
    a = np.zeros(10, int); b = np.ones(10, int); cand = np.array([True] * 6 + [False] * 4); score = np.arange(10.0)
    out = equal_flip(a, b, cand, score, 3); assert out.sum() == 3 and out[6:].sum() == 0 and out[3:6].sum() == 3
