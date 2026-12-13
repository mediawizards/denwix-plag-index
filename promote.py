"""Publish a freshly built index folder over the live one in ONE Hugging Face commit (no half-updated index).

usage: python promote.py SRC DST [--min-ratio 0.9] [--force]
  copies v2/SRC/* to v2/DST/* (LFS files server-side, small files re-uploaded), deletes DST files that SRC lacks.
  Safety: refuses when SRC has fewer than MIN_RATIO x DST's records (a broken or partial build), unless --force.
"""
import argparse, datetime, io, json, sys
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd, CommitOperationCopy, CommitOperationDelete

REPO = "mediawizards01/denwix-plag-index"


def meta(api, name):
    try:
        return json.load(open(hf_hub_download(REPO, f"v2/{name}/meta.json", repo_type="dataset", force_download=True)))
    except Exception:  # noqa: BLE001
        return None


STATUS_KEYS = ("update", "updated", "source", "records", "documents", "kind", "lang", "built")
BUILD_AREAS = ("wn-", "xb-", "ccb-", "ab-", "test")


def sync_status():
    """Rebuild v2/status.json from every live meta.json that has a version, in its own small commit.
    parent_commit makes two promotes running at once retry instead of overwriting each other's entry."""
    api = HfApi()
    for t in range(10):
        sha = api.dataset_info(REPO).sha
        names = [f.path.split("/")[1] for f in api.list_repo_tree(REPO, path_in_repo="v2", repo_type="dataset", revision=sha)
                 if not hasattr(f, "size")]
        idx = {}
        for n in names:
            if n.startswith(BUILD_AREAS) or n == "staging":
                continue
            try:
                m = json.load(open(hf_hub_download(REPO, f"v2/{n}/meta.json", repo_type="dataset", revision=sha)))
            except Exception:  # noqa: BLE001
                continue
            if m.get("updated") or m.get("built"):  # published by promote.py, or an older build (its build date)
                idx[n] = {k: m.get(k) for k in STATUS_KEYS}
                # Publish count for the page: "update"; metas from before the split kept it in "version".
                idx[n]["update"] = m.get("update") or (m.get("version") if m.get("version") not in (None, 2) else 1)
        newest = max((v.get("updated") or "" for v in idx.values()), default="")
        body = json.dumps({"updated": newest, "indexes": idx}, indent=1).encode()
        try:
            api.create_commit(REPO, [CommitOperationAdd(path_in_repo="v2/status.json", path_or_fileobj=io.BytesIO(body))],
                              commit_message="status.json", repo_type="dataset", parent_commit=sha)
            print("status.json:", ", ".join(sorted(idx)))
            return
        except Exception as e:  # noqa: BLE001  (someone else committed in between: read again)
            print("status retry", e, flush=True)
            import time; time.sleep(20 * (t + 1))
    print("status.json not updated (will be fixed by the next promote or self-repair)")


def fix_versions():
    """Metas published before 2026-12-13 evening carried the publish count in "version" (3, 1, ...), which the
    engine reads as an unknown format and skips. Put version 2 back and move the count to "update", in one commit."""
    api = HfApi()
    names = [f.path.split("/")[1] for f in api.list_repo_tree(REPO, path_in_repo="v2", repo_type="dataset") if not hasattr(f, "size")]
    ops = []
    for n in names:
        m = meta(api, n)
        if not m or m.get("version") == 2:
            continue
        m["update"] = m.get("update") or m.get("version")
        m["version"] = 2
        print("fix", n, "-> version 2, update", m["update"], flush=True)
        ops.append(CommitOperationAdd(path_in_repo=f"v2/{n}/meta.json", path_or_fileobj=io.BytesIO(json.dumps(m, indent=1).encode())))
    if ops:
        api.create_commit(REPO, ops, commit_message="meta.json: version = format 2, publish count -> update", repo_type="dataset")
    sync_status()


def main():
    if sys.argv[1:] == ["--status"]:
        return sync_status()
    if sys.argv[1:] == ["--fix-versions"]:
        return fix_versions()
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--min-ratio", type=float, default=0.9); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    api = HfApi()
    from verify import check
    ms, md = meta(api, a.src), meta(api, a.dst)
    if not ms:
        raise SystemExit(f"v2/{a.src} has no meta.json: build not finished")
    bad = check(a.src)
    if bad:  # half-built or corrupt: the live index stays as it is
        raise SystemExit(f"refused: v2/{a.src} is broken: {bad[:3]}")
    if md and not a.force and ms["records"] < a.min_ratio * md["records"]:
        raise SystemExit(f"refused: {a.src} has {ms['records']} records, live {a.dst} has {md['records']}")
    files = {f.path: f for f in api.list_repo_tree(REPO, path_in_repo=f"v2/{a.src}", recursive=True, repo_type="dataset", expand=True)
             if hasattr(f, "size")}
    try:
        have = {f.path for f in api.list_repo_tree(REPO, path_in_repo=f"v2/{a.dst}", recursive=True, repo_type="dataset")
                if hasattr(f, "size")}
    except Exception:  # noqa: BLE001  (first publish: nothing there yet)
        have = set()
    # The published meta.json carries the update record the page shows: version, date, what changed.
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    docs = sum(max(0, f.size // 4 - 1) for p, f in files.items() if p.endswith(".idx"))
    # "version" is the index FORMAT (the engine reads only version 2); "update" counts the publishes.
    old_update = (md or {}).get("update") or ((md or {}).get("version", 0) if (md or {}).get("version", 0) != 2 or (md or {}).get("updated") else 0)
    newm = dict(ms, version=2, update=int(old_update) + 1, updated=now, documents=docs,
                previous={"records": (md or {}).get("records"), "documents": (md or {}).get("documents"),
                          "source": (md or {}).get("source"), "updated": (md or {}).get("updated") or (md or {}).get("built")})
    ops, want = [], set()
    for path, f in files.items():
        if path.endswith("/source.json"):
            continue
        if path.endswith("/meta.json"):
            want.add(f"v2/{a.dst}/meta.json")
            ops.append(CommitOperationAdd(path_in_repo=f"v2/{a.dst}/meta.json", path_or_fileobj=io.BytesIO(json.dumps(newm, indent=1).encode())))
            continue
        dst = f"v2/{a.dst}/" + path[len(f"v2/{a.src}/"):]
        want.add(dst)
        if getattr(f, "lfs", None):
            ops.append(CommitOperationCopy(src_path_in_repo=path, path_in_repo=dst))
        else:
            ops.append(CommitOperationAdd(path_in_repo=dst, path_or_fileobj=hf_hub_download(REPO, path, repo_type="dataset")))
    ops += [CommitOperationDelete(path_in_repo=p) for p in have - want]
    before = api.dataset_info(REPO).sha  # to undo the publish if the result does not verify
    for t in range(10):
        try:
            api.create_commit(REPO, ops, commit_message=f"promote {a.src} -> {a.dst}", repo_type="dataset")
            break
        except Exception as e:  # noqa: BLE001
            if t == 9:
                raise
            print("retry", e, flush=True)
            import time; time.sleep(60 * (t + 1))
    bad = check(a.dst)
    if bad:
        undo = [CommitOperationCopy(src_path_in_repo=p, path_in_repo=p, src_revision=before) for p in have]
        undo += [CommitOperationDelete(path_in_repo=p) for p in want - have]
        if undo:
            api.create_commit(REPO, undo, commit_message=f"undo promote {a.src} -> {a.dst} (did not verify)", repo_type="dataset")
        raise SystemExit(f"published copy did not verify, restored the previous one: {bad[:3]}")
    sync_status()
    from notify import notify
    pr = md or {}
    grow = lambda new, old: f"{new:,}" + (f" ({new - old:+,})" if isinstance(old, int) else " (new)")
    rows = [("source", newm.get("source"), pr.get("source", "-")),
            ("documents", grow(docs, pr.get("documents")), pr.get("documents", "-")),
            ("fingerprints", grow(newm["records"], pr.get("records")), pr.get("records", "-")),
            ("update", newm["update"], pr.get("update", pr.get("version", "-")))]
    NL = chr(10)
    table = NL.join(["| | now | before |", "|---|---|---|"] + [f"| {k} | {v} | {w} |" for k, v, w in rows])
    notify(f"Updated: {a.dst} v{newm['update']} ({now})", table + NL + NL + "Verified before and after publishing (verify.py).")
    print(f"promoted {a.src} -> {a.dst}: {len(want)} files, {ms['records']} records (was {md and md['records']})")


if __name__ == "__main__":
    main()
