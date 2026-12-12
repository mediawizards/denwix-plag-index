"""Print the GitHub Actions matrix for the OpenAlex build: the works snapshot's
part files split into GROUPS jobs of about the same compressed size.

usage: python plan_oa.py GROUPS [MAX_GROUPS]   (writes matrix=... to $GITHUB_OUTPUT)
"""
import os, sys, json, urllib.request

groups = int(sys.argv[1])
cap = int(sys.argv[2]) if len(sys.argv) > 2 else 0
url = "https://openalex.s3.amazonaws.com/data/jsonl/works/manifest.json"
req = urllib.request.Request(url, headers={"User-Agent": "denwix-plag-index-builder"})
m = json.load(urllib.request.urlopen(req, timeout=120))
files = sorted(m["files"], key=lambda f: -f["meta"]["content_length"])
bins = [{"size": 0, "files": []} for _ in range(groups)]
for f in files:  # biggest first into the lightest group
    b = min(bins, key=lambda x: x["size"])
    b["size"] += f["meta"]["content_length"]
    b["files"].append(f["url"].replace("s3://openalex/", ""))
bins = [b for b in bins if b["files"]]
if cap:
    bins = bins[:cap]
inc = [{"shard": i, "files": " ".join(b["files"]), "gb": round(b["size"] / 1e9, 2)} for i, b in enumerate(bins)]
print(f"snapshot {m['date']}: {len(files)} files, {m['content_length'] / 1e9:.0f} GB, {len(inc)} jobs", file=sys.stderr)
line = "matrix=" + json.dumps({"include": inc})
if os.environ.get("GITHUB_OUTPUT"):
    open(os.environ["GITHUB_OUTPUT"], "a").write(line + "\n")
else:
    print(line[:400])
