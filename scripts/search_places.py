"""Rebuild the offline search example from the pinned public-domain tzdb table."""
import argparse
import hashlib
from pathlib import Path

SOURCE_SHA256 = "e2e8e31c4e10f44576c79345e76060591dbb3eef6ce14e006afc8a373caa9593"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/usr/share/zoneinfo/zone.tab"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = args.source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        parser.error("Expected the pinned tzdb 2026f zone.tab. See docs/SEARCH.md.")
    names = {line.split("\t")[2].split("/")[-1].replace("_", " ").lower()
             for line in data.decode("ascii").splitlines() if line and not line.startswith("#")}
    titles = sorted(name for name in names if len(name) >= 5)
    catalog = ("\n".join(titles) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        handle.write(catalog)
    print(len(titles), hashlib.sha256(catalog).hexdigest())


if __name__ == "__main__":
    main()
