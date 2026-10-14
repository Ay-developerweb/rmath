import json
import re
from collections import Counter

r = json.load(open(r"conformance\baseline.json", encoding="utf-8"))


def lr(t):
    for p in ("call", "setup", "teardown"):
        if t.get(p, {}).get("longrepr"):
            return str(t[p]["longrepr"])
    return ""


failed = [t for t in r["tests"] if t["outcome"] == "failed"]
ones = Counter(t["nodeid"].split("::")[0] for t in failed if "argument: 'cols'" in lr(t))
print("ones-cols by file:", dict(ones))
dtypekw = Counter(
    t["nodeid"].split("::")[0]
    for t in failed
    if "unexpected keyword argument 'dtype'" in lr(t)
)
print("ones-dtype-kw by file:", dict(dtypekw))
print()
print("--- small buckets (D + I members) ---")
for t in failed:
    L = lr(t)
    nid = t["nodeid"]
    if "required attributes" in L or "has no attribute 'asarray'" in L:
        continue
    if nid.startswith("array_api_tests/test_has_names"):
        continue
    if nid.startswith("array_api_tests/test_signatures") and "not found in" in L:
        continue
    if "is not defined in array" in L:
        continue
    m = re.findall(r"([A-Za-z_]*Error|Exception): ([^\n]+)", L)
    last = m[-1] if m else ("?", "?")
    print(f"{nid[:100]}")
    print(f"    {last[0]}: {last[1][:115]}")
