import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/zixiongsu/steering")
from tfo3.common import build_QO, rows_for, items, LETTERS
from tfo3.prompts import segments_for, render_text_parts, N_BANK
import cache_multi as cm

def test_QO_matches_P0():
    it = items()
    for m in it[:50]:
        Q, O = build_QO(m["question"], m["choices"]); cm.PROMPT_STYLE = "P0"
        assert Q + "\n" + O == cm.build_text(m["question"], m["choices"])

def test_rows_3974():
    rows = rows_for(); assert len(rows) == 3974
    Ks = {}
    for r in rows: Ks[r["item"]] = r["K"]
    from collections import Counter
    assert Counter(Ks.values()) == {4: 948, 2: 27, 5: 24, 8: 1}
    for r in rows: assert r["perm"][r["gold_pos"]] == items()[r["item"]]["gold_orig"]

def test_B_renders_like_P0():
    m = items()[0]; w = np.zeros(16000, np.float32)
    seg = segments_for("B", m["question"], m["choices"], w, w, w, "N")
    parts = render_text_parts(seg); assert parts[0][0] == "audio"
    cm.PROMPT_STYLE = "P0"; assert "".join(v for k, v in parts[1:]) == cm.build_text(m["question"], m["choices"])

def test_conditions_segment_counts():
    m = items()[0]; w = np.zeros(16000, np.float32)
    for cond, n_aud in [("B", 1), ("F", 1), ("FQ", 1), ("RQ", 1), ("FN", 1), ("L", 2), ("RR", 2), ("LN", 2), ("LS", 2), ("LM", 2), ("XNSQO", 2)]:
        seg = segments_for(cond, m["question"], m["choices"], w, w, w, N_BANK[0])
        assert sum(k == "audio" for k, _ in seg) == n_aud, cond

def test_text_join_rule():
    seg = [("text", "Q"), ("audio", None), ("text", "Q"), ("text", "O")]
    parts = render_text_parts(seg); assert [p[1] for p in parts if p[0] == "text"] == ["Q\n", "Q\n", "O"]
