"""Run reproducible metadata-only CLI observations on three pinned public models."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

SAMPLE = (
    ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594"),
    ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Write to a new JSON path")
    args = parser.parse_args()
    results = []
    for model, revision in SAMPLE:
        start = perf_counter()
        p = subprocess.run([sys.executable, str(Path(__file__).with_name("intake.py")),
                            model, revision], capture_output=True, text=True, timeout=45)
        result = json.loads(p.stdout)
        result["cli_exit_code"] = p.returncode
        result["cli_wall_seconds"] = round(perf_counter() - start, 3)
        results.append(result)
    report = {"schema_version": 1, "sample_strategy": "convenience sample, not representative",
              "runs": results}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for row in results:
        print(row["model"], row.get("file_count", "n/a"), row["disposition"], row["cli_wall_seconds"])
    return 2 if any(r["disposition"] == "INCOMPLETE" for r in results) else 0

if __name__ == "__main__":
    sys.exit(main())
