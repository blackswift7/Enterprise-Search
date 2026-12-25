import argparse
import json
from pathlib import Path

from datasets import load_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--documents", type=int, default=3000, help="0 exports the full corpus")
parser.add_argument("--revision", default="main")
args = parser.parse_args()
if args.documents < 0:
    parser.error("--documents must be nonnegative")

output = Path("data")
output.mkdir(exist_ok=True)
for subset in ("documents", "questions"):
    rows = load_dataset("onyx-dot-app/EnterpriseRAG-Bench", subset, split="test",
                        streaming=True, revision=args.revision, batch_size=64)
    if subset == "documents" and args.documents:
        rows = rows.take(args.documents)
    path = output / f"{subset}.jsonl"
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(path)
