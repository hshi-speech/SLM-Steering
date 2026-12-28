import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tfo.rule import window, analyse_row, decide_from_trajectory, ranks_per_layer, max_run


def make_lens(L, K, top_by_layer, last_order):
    """Build letter logits so that top_by_layer[l] is rank-1 at layer l (l < L-1) and the last layer has the given full order."""
    x = np.zeros((L, 8)) - 10.0
    for l in range(L - 1):
        x[l, :K] = np.linspace(0, 1, K)[::-1]  # default: option 0 first
        x[l, top_by_layer[l]] = 5.0
    x[L - 1, :K] = 0
    for r, c in enumerate(last_order): x[L - 1, c] = 10.0 - r
    return x


def test_window_bounds():
    assert window(32).tolist() == list(range(15, 28))   # layers 16..28
    assert window(36).tolist() == list(range(17, 32))   # layers 18..32
    assert window(30).tolist() == list(range(14, 27))   # layers 15..27


def test_max_run():
    assert max_run([True, True, False, True, True, True]) == 3
    assert max_run([False]) == 0


def test_exact_half_does_not_trigger():
    L = 32; K = 4; win = window(L); n = len(win)  # 13 -> half is 6.5; use a 12-layer window to test exact half
    win = win[:12]
    top = [0] * L
    for k, l in enumerate(win): top[l] = 1 if k < 6 else 0     # b first in exactly 6 of 12 (consecutive)
    x = make_lens(L, K, top, [0, 1, 2, 3])
    r = analyse_row(x, K, win)
    assert r["a"] == 0 and r["b"] == 1 and r["cnt_b"] == 6 and r["run_b"] == 6
    assert r["strict_majority_b"] is False and r["main_triggered"] is False and r["main"] == 0
    assert r["consecutive_only"] == 1 and r["majority_only"] == 0


def test_majority_but_broken_runs_does_not_trigger():
    L = 32; K = 4; win = window(L)  # 13 layers
    top = [0] * L
    pattern = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]  # b first in 7 of 13, never 2 in a row
    for k, l in enumerate(win): top[l] = pattern[k]
    x = make_lens(L, K, top, [0, 1, 2, 3])
    r = analyse_row(x, K, win)
    assert r["cnt_b"] == 7 and r["strict_majority_b"] is True and r["run_b"] == 1
    assert r["main_triggered"] is False and r["main"] == 0 and r["majority_only"] == 1 and r["consecutive_only"] == 0


def test_trigger_when_majority_and_run():
    L = 32; K = 4; win = window(L)
    top = [0] * L
    pattern = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]  # 8 of 13, run of 3
    for k, l in enumerate(win): top[l] = pattern[k]
    x = make_lens(L, K, top, [0, 1, 2, 3])
    r = analyse_row(x, K, win)
    assert r["main_triggered"] is True and r["main"] == 1
    ans, trig, cnt, run = decide_from_trajectory([top[l] for l in win], 0, 1)
    assert ans == 1 and trig and cnt == 8 and run == 3


def test_support_for_third_candidate_never_flips_to_it():
    L = 32; K = 4; win = window(L)
    top = [2] * L  # candidate 2 dominates every layer but is rank-3 at the end
    x = make_lens(L, K, top, [0, 1, 2, 3])
    r = analyse_row(x, K, win)
    assert r["b"] == 1 and r["main"] == 0 and r["main_triggered"] is False and r["majority_vote"] == 2


def test_option_mapping_back_to_content():
    # rotation r: displayed position j shows original option (j + r) % K
    K = 4; r = 3; perm = [(j + r) % K for j in range(K)]
    gold_orig = 1; gold_pos = perm.index(gold_orig)
    assert gold_pos == (gold_orig - r) % K
    assert perm[gold_pos] == gold_orig


def test_prediction_independent_of_gold_field():
    import json
    L = 32; K = 4; win = window(L)
    rng = np.random.default_rng(0); x = rng.standard_normal((L, 8))
    meta_with = {"gold": 2, "K": K}; meta_without = {"K": K}
    out1 = analyse_row(x, meta_with["K"], win); out2 = analyse_row(x, meta_without["K"], win)
    assert json.dumps(out1, sort_keys=True) == json.dumps(out2, sort_keys=True)
    assert "gold" not in out1


def test_ranks_invalid_options_ignored():
    x = np.zeros((3, 8)); x[:, 5] = 100.0  # option index 5 is outside K=4 and must be ignored
    order, rank = ranks_per_layer(x, 4)
    assert order.shape == (3, 4) and set(order[0].tolist()) == {0, 1, 2, 3}
