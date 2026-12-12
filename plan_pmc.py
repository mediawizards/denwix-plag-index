"""Print the GitHub Actions matrix for the PMC build: metadata key prefixes, one job each.

PMC10..PMC99 cover 6- and 7-digit ids (plus the 8-digit ones of the same start);
the dense 8-digit range PMC10xxxxxx-PMC13xxxxxx is split further into 3-digit prefixes.
usage: python plan_pmc.py [MAX_GROUPS]
"""
import os, sys, json

cap = int(sys.argv[1]) if len(sys.argv) > 1 else 0
pre = [f"PMC{a}" for a in range(14, 100)] + [f"PMC{a}" for a in range(100, 140)]
inc = [{"shard": i, "prefixes": p} for i, p in enumerate(pre)]
if cap:
    inc = inc[:cap]
line = "matrix=" + json.dumps({"include": inc})
if os.environ.get("GITHUB_OUTPUT"):
    open(os.environ["GITHUB_OUTPUT"], "a").write(line + "\n")
else:
    print(line[:400], len(inc))
