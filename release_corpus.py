"""Export every document in the official v1.0.0 release archive as JSON Lines."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

DIRECTORY = Path("data")
ARCHIVE_SHA256 = "9d1174928696ad08bc15f3f104739519de633c1605a4ec2034e0e3c0087bc5cd"


def document_title(content, slug):
    """Use the same title rule as the earlier four-source release subset."""
    first_line = content.lstrip().splitlines()[0].lstrip("# ").strip()
    return first_line if 0 < len(first_line) <= 160 else slug.replace("-", " ")


def documents(archive):
    seen = set()
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if member.is_dir() or path.suffix != ".txt":
            continue
        doc_id, slug = path.stem.split("__", maxsplit=1)
        content = archive.read(member).decode("utf-8-sig")
        if doc_id in seen or not content.strip():
            continue
        seen.add(doc_id)
        yield dict(doc_id=doc_id, source_type=path.parts[0], title=document_title(content, slug),
                   content=content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DIRECTORY / "all_documents.zip")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "full-release-documents.jsonl")
    args = parser.parse_args()
    with args.archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("The archive is not the official v1.0.0 all_documents.zip")
    counts = Counter()
    temporary = args.output.with_suffix(".tmp")
    with ZipFile(args.archive) as archive, temporary.open("w", encoding="utf-8") as output:
        for row in documents(archive):
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[row["source_type"]] += 1
    temporary.replace(args.output)
    print(json.dumps({"documents": counts.total(), "sources": dict(counts.most_common())}, indent=2))


if __name__ == "__main__":
    main()
