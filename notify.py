"""Tell the owner what changed: a comment on the pinned "Data updates" issue (GitHub emails it).

usage: python notify.py "Title line" "markdown body"     (needs GH_TOKEN + GITHUB_REPOSITORY, i.e. inside Actions)
Never fails the job: a notification problem only prints a warning.
"""
import json, os, subprocess, sys

TITLE = "Data updates (automatic log)"


def notify(title, body):
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not repo or not os.environ.get("GH_TOKEN"):
        print("notify skipped (not in Actions):", title); return
    try:
        out = subprocess.run(["gh", "issue", "list", "--repo", repo, "--state", "all", "--search", f'in:title "{TITLE}"',
                              "--json", "number,state", "-q", ".[0]"], capture_output=True, text=True).stdout.strip()
        n = json.loads(out)["number"] if out else None
        if not n:
            r = subprocess.run(["gh", "issue", "create", "--repo", repo, "--title", TITLE, "--body",
                                "Every automatic update of the plagiarism index and the AI-writing data is posted here as a comment "
                                "(GitHub emails each one). Live status: v2/status.json on Hugging Face."], capture_output=True, text=True)
            n = r.stdout.strip().rsplit("/", 1)[-1]
            subprocess.run(["gh", "issue", "pin", n, "--repo", repo])
        subprocess.run(["gh", "issue", "reopen", str(n), "--repo", repo], capture_output=True)
        subprocess.run(["gh", "issue", "comment", str(n), "--repo", repo, "--body", f"**{title}**\n\n{body}"], check=True)
    except Exception as e:  # noqa: BLE001
        print("notify warning:", e)


if __name__ == "__main__":
    if sys.argv[1] == "--train":  # AI-writing model retrained: post the report
        import datetime
        rep = open(sys.argv[2], encoding="utf-8").read().strip().split(chr(10))[-60:]
        fence = chr(96) * 3
        notify("AI-writing model retrained (" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC") + ")",
               "Not shown on the page until false alarms are 1% or less in every language." + chr(10) * 2 + fence + chr(10) + chr(10).join(rep) + chr(10) + fence)
    else:
        notify(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
