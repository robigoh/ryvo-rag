"""Tiny accuracy check: each question must contain expected text (or refuse)."""
from rag import answer

REFUSAL = ["could not find", "couldn't find", "not contain", "no information"]

CASES = [
    # (question, expected substrings (any one must appear), should_refuse)
    ("How do I create a ZFS pool in Proxmox?", ["zpool create"], False),
    ("Which command shows the status of a ZFS pool?", ["zpool status"], False),
    ("What is the minimum number of disks for RAIDZ-1?", ["3", "three"], False),
    ("How do I add a Proxmox Backup Server datastore as storage?", ["pvesm add pbs"], False),
    ("What is the capital of France?", [], True),
    ("Who won the 2018 football World Cup?", [], True),
]

passed = 0
for q, expected, should_refuse in CASES:
    text, sources = answer(q)
    low = text.lower()
    if should_refuse:
        ok = any(r in low for r in REFUSAL)
    else:
        ok = any(e.lower() in low for e in expected)
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  {q}")
    if not ok:
        print(f"      got: {text[:200]!r}")

print(f"\n{passed}/{len(CASES)} passed")
