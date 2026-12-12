"""Read a .jsonl file that may end in a half-written line (a job stopped mid-write): bad lines are skipped."""
import json


def read(path):
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            o = json.loads(line)
            if isinstance(o, dict) and "text" in o and "label" in o:
                out.append(o)
        except ValueError:
            pass
    return out


def repair(path):
    """Rewrite the file with only its good lines (so appending after a broken tail stays valid)."""
    rows = read(path)
    with open(path, "w", encoding="utf-8") as f:
        for o in rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    return rows
