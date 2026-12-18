"""Safe resume/save of an aidetect data file on Hugging Face.

  python hfsync.py get FILE   download aidetect/FILE (retries; exits 1 if HF is unreachable, so the job
                              does not "start fresh" and later overwrite the real data)
  python hfsync.py put FILE   upload only when the local file has at least as many good rows as the copy on HF
"""
import os, shutil, sys, time
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError
from safejson import read

REPO = "mediawizards01/denwix-plag-index"
cmd, name = sys.argv[1], sys.argv[2]


def remote():
    for t in range(8):
        try:
            return hf_hub_download(REPO, f"aidetect/{name}", repo_type="dataset", force_download=True)
        except EntryNotFoundError:
            return None  # really new file
        except Exception as e:  # noqa: BLE001
            print("HF retry", t, str(e)[:100], flush=True)
            time.sleep(30 * (t + 1))
    raise SystemExit("Hugging Face unreachable: stopping instead of starting fresh")


if cmd == "get":
    p = remote()
    if p:
        shutil.copy(p, name); print("resumed", len(read(name)), "rows")
    else:
        print("new file")
elif cmd == "put":
    if not os.path.exists(name):
        sys.exit("nothing to save")
    mine = len(read(name))
    p = remote()
    theirs = len(read(p)) if p else 0
    if mine < theirs:
        sys.exit(f"not saving: local {mine} good rows < Hugging Face {theirs}")
    if mine == theirs:
        print("no new rows,", mine, "already on Hugging Face"); sys.exit(0)
    for t in range(8):
        try:
            HfApi().upload_file(path_or_fileobj=name, path_in_repo=f"aidetect/{name}", repo_id=REPO, repo_type="dataset",
                                commit_message=f"aidetect {name} ({mine} rows)")
            print("saved", mine, "rows (was", theirs, ")"); break
        except Exception as e:  # noqa: BLE001
            print("HF retry", t, str(e)[:100], flush=True); time.sleep(30 * (t + 1))
    else:
        sys.exit("upload failed")
