"""Publish a freshly built index folder over the live one in ONE Hugging Face commit (no half-updated index).

usage: python promote.py SRC DST [--min-ratio 0.9] [--force]
  copies v2/SRC/* to v2/DST/* (LFS files server-side, small files re-uploaded), deletes DST files that SRC lacks.
  Safety: refuses when SRC has fewer than MIN_RATIO x DST's records (a broken or partial build), unless --force.
"""
import argparse, json, sys
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd, CommitOperationCopy, CommitOperationDelete

REPO = "mediawizards01/denwix-plag-index"


def meta(api, name):
    try:
        return json.load(open(hf_hub_download(REPO, f"v2/{name}/meta.json", repo_type="dataset", force_download=True)))
    except Exception:  # noqa: BLE001
        return None


def main():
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
    ops, want = [], set()
    for path, f in files.items():
        if path.endswith("/source.json"):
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
    print(f"promoted {a.src} -> {a.dst}: {len(want)} files, {ms['records']} records (was {md and md['records']})")


if __name__ == "__main__":
    main()
