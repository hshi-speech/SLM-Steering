"""Sub-category breakdown of CV-selected method vs baseline from an analysis JSON."""
import json, sys, collections
import numpy as np

def main(path, method):
    R = json.load(open(path)); P = R["per_example"]
    base = np.array(P["baseline"], bool); new = np.array(P[method], bool)
    sub = np.array(R["meta_sub"]); task = np.array(R["meta_task"])
    print(f"{path.split('/')[-1]}  method={method}  overall {base.mean()*100:.1f} -> {new.mean()*100:.1f} (+{(new.mean()-base.mean())*100:.1f})")
    rows = []
    for s in sorted(set(sub)):
        m = sub == s
        rows.append((task[m][0], s, int(m.sum()), base[m].mean()*100, new[m].mean()*100, int((new & ~base)[m].sum()), int((base & ~new)[m].sum())))
    rows.sort(key=lambda r: -(r[4]-r[3]))
    print(f"  {'task':6s} {'sub-category':40s} {'n':>3s} {'base':>6s} {'new':>6s} {'delta':>6s}  fixed/broken")
    for r in rows:
        print(f"  {r[0]:6s} {r[1]:40s} {r[2]:3d} {r[3]:6.1f} {r[4]:6.1f} {r[4]-r[3]:+6.1f}  {r[5]}/{r[6]}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "K=20/steer/raw/silence")
