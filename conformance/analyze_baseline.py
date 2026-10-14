"""Analyze conformance/baseline.json into categorized buckets (read-only)."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
report = json.loads((HERE / "baseline.json").read_text(encoding="utf-8"))

print("== SUMMARY ==")
print(report.get("summary", {}))
print()

tests = report.get("tests", [])

def longrepr(t):
    for phase in ("call", "setup", "teardown"):
        lr = t.get(phase, {}).get("longrepr")
        if lr:
            return str(lr)
    return ""

def skip_reason(t):
    for phase in ("setup", "call", "teardown"):
        lr = str(t.get(phase, {}).get("longrepr") or "")
        m = re.search(r"Skipped: (.+?)[)'\"]*\s*$", lr)
        if m:
            return m.group(1)
    return "(no reason)"

CATS = Counter()
CAT_EXAMPLES = defaultdict(list)
FAILED_CATS = {}
MISSING_ATTRS = Counter()
REQ_ATTRS = Counter()
passed, skipped = [], []

def categorize(t):
    lr = longrepr(t)
    m = re.search(r"(\S+) is not defined in array", lr)
    if m:
        MISSING_ATTRS[m.group(1)] += 1
        return f"missing-attr: {m.group(1)}"
    m = re.search(r"does not have required attributes: ([^\n]+)", lr)
    if m:
        for a in m.group(1).split(","):
            REQ_ATTRS[a.strip()] += 1
        return "strategy-blocked (missing required attrs)"
    m = re.search(r"hypothesis\.errors\.(\w+)", lr)
    if m:
        return f"hypothesis-error: {m.group(1)}"
    errs = re.findall(r"([A-Za-z_]*Error|Exception): ([^\n]+)", lr)
    if errs:
        cls, msg = errs[-1]
        return f"{cls}: {msg[:100]}"
    if "Exception Group" in lr:
        return "exception-group: unclassified"
    return "OTHER/behavioral"

for t in tests:
    oc = t.get("outcome")
    if oc == "passed":
        passed.append(t["nodeid"])
    elif oc == "skipped":
        skipped.append((t["nodeid"], skip_reason(t)))
    else:
        cat = categorize(t)
        FAILED_CATS[t["nodeid"]] = cat
        CATS[cat] += 1
        if len(CAT_EXAMPLES[cat]) < 3:
            lr = longrepr(t).strip().splitlines()
            tail = next((l.strip() for l in reversed(lr) if l.strip()), "")
            CAT_EXAMPLES[cat].append((t["nodeid"], tail[:150]))

print("== FAILURE CATEGORIES ==")
for cat, n in CATS.most_common():
    print(f"{n:5d}  {cat}")
    for nodeid, ex in CAT_EXAMPLES[cat]:
        print(f"        e.g. {nodeid[:115]}")
        print(f"             {ex}")
print()

FAMILIES = Counter()

def family(t, cat):
    lr = longrepr(t)
    nid = t["nodeid"]
    if "does not have required attributes" in lr:
        return "B. hypothesis strategy blocked (no asarray/all/isnan/isfinite/reshape)"
    if "has no attribute 'asarray'" in lr or cat == "missing-attr: asarray":
        return "A. direct xp.asarray call -> AttributeError/stub"
    if nid.startswith("array_api_tests/test_has_names"):
        return "E. has_names: spec name absent (existence check)"
    if nid.startswith("array_api_tests/test_signatures") and "not found in" in lr:
        return "F. signatures: spec function/method absent"
    if "is not defined in array" in lr:
        return "C. direct call of stubbed spec function"
    if any(s in lr for s in ("missing 1 required positional argument: 'cols'",
                             "unexpected keyword argument 'dtype'",
                             "missing from signature", "KeyError: 'self'")):
        return "D. signature mismatch on functions rmath HAS"
    if "has no attribute 'fft'" in lr:
        return "G. fft extension absent"
    if "hasattr(xp" in lr or "has no attribute 'e'" in lr or "has no attribute 'pi'" in lr:
        return "H. constants absent (e/pi/inf/nan)"
    if "'_Info' object has no attribute" in lr or "test_finfo_dtype" in nid:
        return "Z. SHIM ARTIFACT (not a rmath defect)"
    return "I. other/behavioral (see examples)"

for t in tests:
    if t.get("outcome") == "failed":
        FAMILIES[family(t, FAILED_CATS[t["nodeid"]])] += 1

print("== ROLLED-UP FAMILIES ==")
for f, n in FAMILIES.most_common():
    print(f"{n:5d}  {f}")
print()

if MISSING_ATTRS:
    print(f"== STUB HITS: attrs not defined (total {sum(MISSING_ATTRS.values())}) ==")
    for a, n in MISSING_ATTRS.most_common():
        print(f"{n:5d}  {a}")
    print()

if REQ_ATTRS:
    print("== STRATEGY REQUIRED-ATTR MENTIONS ==")
    for a, n in REQ_ATTRS.most_common():
        print(f"{n:5d}  {a}")
    print()

print(f"== PASSED ({len(passed)}) ==")
for p in passed:
    print("  " + p)
print()

print(f"== SKIPPED ({len(skipped)}) reasons ==")
for r, n in Counter(s[1] for s in skipped).most_common():
    print(f"{n:5d}  {r}")
print()

print("== PER-FILE MATRIX ==")
matrix = defaultdict(Counter)
for t in tests:
    f = t["nodeid"].split("::")[0]
    matrix[f][t.get("outcome")] += 1
for f in sorted(matrix):
    c = matrix[f]
    print(f"{c.get('passed',0):4d}P {c.get('failed',0):5d}F {c.get('skipped',0):4d}S  {f}")
