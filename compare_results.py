"""Compare two folders of result .json files number by number.

Use it to check that re-running an experiment on Windows reproduces the Mac numbers:
    Copy-Item results results_mac -Recurse     (do this BEFORE re-running anything)
    python baselines.py                        (re-run an experiment; it rewrites results\\*.json)
    python compare_results.py                  (compares results_mac\\ with results\\)

Read-only. Files that were not re-run are identical copies, so they compare as equal.
Timing fields (milliseconds, seconds) legitimately differ between computers; the report shows
the biggest differences with their names so you can spot those.

Options:  python compare_results.py [folder_a] [folder_b] [--tol 1e-6]
"""
import json
import math
import os
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
tol = 1e-6
if "--tol" in sys.argv:
    tol = float(sys.argv[sys.argv.index("--tol") + 1])
    args = [a for a in args if a != str(tol) and a != sys.argv[sys.argv.index("--tol") + 1]]
dir_a = args[0] if len(args) > 0 else "results_mac"
dir_b = args[1] if len(args) > 1 else "results"


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, path + (str(i),))
    else:
        yield "/".join(path), x


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def load(path):
    with open(path, encoding="utf-8") as f:
        return dict(leaves(json.load(f)))


if not (os.path.isdir(dir_a) and os.path.isdir(dir_b)):
    raise SystemExit(f"Need two folders: '{dir_a}' and '{dir_b}'. Make the backup first: Copy-Item results results_mac -Recurse")

files_a = {f for f in os.listdir(dir_a) if f.endswith(".json")}
files_b = {f for f in os.listdir(dir_b) if f.endswith(".json")}
for f in sorted(files_a ^ files_b):
    print(f"ONLY IN {dir_a if f in files_a else dir_b}: {f}")

n_ok = n_check = 0
for f in sorted(files_a & files_b):
    a, b = load(os.path.join(dir_a, f)), load(os.path.join(dir_b, f))
    diffs, compared, struct = [], 0, 0
    for p in a.keys() | b.keys():
        if p not in a or p not in b:
            struct += 1
            continue
        x, y = a[p], b[p]
        if is_num(x) and is_num(y):
            compared += 1
            d = 0.0 if (math.isnan(x) and math.isnan(y)) else abs(x - y)
            if d > tol or math.isnan(d):
                diffs.append((d, p))
        elif x != y:
            diffs.append((float("inf"), p + "  (text differs)"))
    if not diffs and not struct:
        n_ok += 1
        print(f"OK     {f}: {compared} numbers match (tolerance {tol:g})")
    else:
        n_check += 1
        diffs.sort(reverse=True)
        worst = diffs[0][0] if diffs else 0
        print(f"CHECK  {f}: {len(diffs)} of {compared} numbers differ by more than {tol:g}"
              f"{', ' + str(struct) + ' entries exist in only one file' if struct else ''}; largest difference {worst:.3g}")
        for d, p in diffs[:3]:
            print(f"         {p}  ->  {d:.3g}")
print(f"\nSUMMARY: {n_ok} files match, {n_check} to look at")