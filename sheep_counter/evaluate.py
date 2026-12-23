"""Compare measured counts with hand-counted ground truth."""
import json
import sys


def evaluate(summary_path: str, truth_path: str) -> int:
    with open(summary_path) as fh:
        summary = json.load(fh)
    with open(truth_path) as fh:
        truth = json.load(fh)

    print("%-30s %8s %8s %8s" % ("clip", "counted", "true", "error"))
    print("-" * 58)
    rows = []
    for clip in summary["clips"]:
        name = clip["name"]
        t = truth.get("clips", {}).get(name)
        if t is None:
            print("%-30s %8d %8s %8s" % (name, clip["count"], "-", "-"))
            continue
        true = t["count"]
        err = clip["count"] - true
        pct = 100.0 * err / true if true else 0.0
        rows.append((name, clip["count"], true, err, pct))
        print("%-30s %8d %8d %+8d  (%+.1f%%)" % (name, clip["count"], true, err, pct))

    if rows:
        ae = sum(abs(r[3]) for r in rows)
        te = sum(r[2] for r in rows)
        print("-" * 58)
        print("total counted %d vs true %d -> absolute error %d (%.1f%% of true)"
              % (sum(r[1] for r in rows), te, ae, 100.0 * ae / te if te else 0.0))
    return 0


if __name__ == "__main__":
    sys.exit(evaluate(sys.argv[1], sys.argv[2]))
