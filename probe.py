#!/usr/bin/env python3
"""
probe.py -- prints the few shapes cascade.py part 2 needs. No calls, no writes.
Run:  python probe.py
"""
import json, os

def show(label, v, depth=0):
    pad = "  " * depth
    t = type(v).__name__
    if hasattr(v, "shape"):
        print(f"{pad}{label}: {t} shape={v.shape} dtype={getattr(v,'dtype','?')}")
    elif isinstance(v, dict):
        print(f"{pad}{label}: dict with {len(v)} keys -> {list(v)[:12]}")
    elif isinstance(v, (list, tuple)):
        print(f"{pad}{label}: {t} len={len(v)}")
        if v:
            show("[0]", v[0], depth + 1)
    else:
        s = repr(v)
        print(f"{pad}{label}: {t} = {s[:300]}")

print("===== features.load_features() =====")
try:
    import features
    out = features.load_features()
    show("returned", out)
    if isinstance(out, (list, tuple)):
        for i, part in enumerate(out):
            show(f"part[{i}]", part, 1)
    elif isinstance(out, dict):
        for k, v in list(out.items())[:12]:
            show(k, v, 1)
except Exception as e:
    print("  failed:", e)

print("\n===== simulator.Table =====")
try:
    import simulator
    t = simulator.Table()
    print("  public attributes:")
    for a in sorted(dir(t)):
        if a.startswith("_"):
            continue
        v = getattr(t, a)
        if callable(v):
            continue
        show(a, v, 2)
    rows = t.rows("train")
    print(f"\n  rows('train'): len={len(rows)}")
    print(f"  type of a row: {type(rows[0]).__name__}")
    r0 = rows[0]
    if isinstance(r0, dict):
        print(f"  row keys: {list(r0)}")
        print(f"  row[0]: { {k: str(v)[:60] for k, v in list(r0.items())[:10]} }")
    else:
        print(f"  row attrs: {[a for a in dir(r0) if not a.startswith('_')][:20]}")
        print(f"  repr: {repr(r0)[:300]}")
    rw = t.rewards(rows[:3], 0.5)
    show("rewards(rows[:3], lam=0.5)", rw, 1)
    print("  rewards values:", rw[:3] if hasattr(rw, "__getitem__") else rw)
except Exception as e:
    print("  failed:", e)

print("\n===== results/linucb_results.json (tuned configs) =====")
p = os.path.join("results", "linucb_results.json")
try:
    d = json.load(open(p, encoding="utf-8"))
    show("top level", d)
    txt = json.dumps(d)
    print("  first 900 chars:")
    print("  " + txt[:900])
except Exception as e:
    print("  failed:", e)