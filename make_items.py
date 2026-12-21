"""Item table: ids, audio hash (clip identity), metadata, option texts. results/items.json"""
import json, hashlib, re, io, numpy as np, soundfile as sf, pyarrow.parquet as pq
CFG = json.load(open("config.json")); _prefix = re.compile(r"^\(([A-Ha-h])\)\s*")
t = pq.read_table(CFG["data"]["parquet"]); ctx = t.column("context").to_pylist()
items = []
for i in range(t.num_rows):
    oa = json.loads(t.column("other_attributes")[i].as_py()); ch = list(t.column("choices")[i].as_py()); ans = t.column("answer")[i].as_py()
    b = ctx[i]["bytes"]; info = sf.info(io.BytesIO(b))
    items.append({"item": i, "id": oa["id"], "audio_hash": hashlib.md5(b).hexdigest(), "task": oa["task"], "category": oa["category"], "sub": oa["sub-category"],
                  "difficulty": oa["difficulty"], "dataset": oa["dataset"], "K": len(ch), "gold_orig": ch.index(ans), "dur": info.frames / info.samplerate,
                  "question": t.column("instruction")[i].as_py(), "choices": [_prefix.sub('', c).strip() for c in ch]})
json.dump(items, open("results/items.json", "w"), ensure_ascii=False)
import collections; print(len(items), "items;", len(set(x["audio_hash"] for x in items)), "unique clips;", collections.Counter(x["K"] for x in items))
