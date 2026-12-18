"""Summarise the exception ledger so problems can be fixed before submission.

python scripts/exception_report.py                 # every run in logs/exceptions.jsonl
python scripts/exception_report.py --latest        # only the most recent run
python scripts/exception_report.py --details       # also print tracebacks of unexpected/recovered items

Exit code 1 when any 'unexpected' exception exists: wire this into a final pre-submission check.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from integrity.error_tracking import default_log_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(default_log_path()))
    ap.add_argument("--latest", action="store_true", help="only the most recent run_id")
    ap.add_argument("--details", action="store_true")
    args = ap.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"No ledger at {path}: nothing has been recorded yet.")
        return 0
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.latest and records:
        last = records[-1]["run_id"]
        records = [r for r in records if r["run_id"] == last]
        print(f"(latest run: {last})")

    print(f"{len(records)} recorded exception(s) in {len({r['run_id'] for r in records})} run(s)\n")
    sev = Counter(r["severity"] for r in records)
    for s in ("unexpected", "recovered", "expected"):
        print(f"  {s:11} {sev.get(s, 0)}")
    print("\nBy severity / exception type / stage / count:")
    table = Counter((r["severity"], r["exception_type"], r["stage"]) for r in records)
    for (s, t, st), n in sorted(table.items(), key=lambda kv: (["unexpected", "recovered", "expected"].index(kv[0][0]), -kv[1])):
        print(f"  {s:11} {t:22} {st:22} x{n}")

    if args.details:
        for r in records:
            if r["severity"] in ("unexpected", "recovered"):
                print("\n" + "=" * 78)
                print(f"{r['severity'].upper()} {r['exception_type']} in {r['stage']} [{r['doc_id']}] run {r['run_id']}")
                print(r["traceback"])

    bad = sev.get("unexpected", 0)
    print("\nVERDICT:", "FIX REQUIRED: unexpected exceptions present" if bad else "no unexpected exceptions recorded")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
