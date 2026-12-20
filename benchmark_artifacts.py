"""Before/after on a labelled corpus: name-only triage (v1) versus byte scan (v2).

    python benchmark_artifacts.py --check results/synthetic-corpus-benchmark.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import artifact_scan
import corpus
from intake import file_class

NAME_ONLY_CLEAR = {"text_like_name_only", "safetensors_extension_only"}


def run() -> dict:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for label in corpus.build(root):
            scanned = artifact_scan.scan_file(root / label["path"], label["path"])
            new = artifact_scan.verdict([scanned])
            old_flag = file_class(label["path"]) not in NAME_ONLY_CLEAR
            rows.append({
                **label,
                "v1_name_only_flagged": old_flag,
                "v2_verdict": new,
                "v2_correct": new == label["expected"],
                "v2_findings": sorted({f["code"] for f in scanned["findings"]}),
            })
    bad = [r for r in rows if r["malicious"]]
    good = [r for r in rows if not r["malicious"]]
    return {
        "suite": "synthetic_model_artifact_corpus_v1",
        "note": "Synthetic files built by corpus.py; malicious payloads are never loaded.",
        "summary": {
            "files": len(rows), "malicious_or_suspicious": len(bad), "benign": len(good),
            "v1_name_only": {
                "malicious_flagged": sum(r["v1_name_only_flagged"] for r in bad),
                "malicious_missed": [r["path"] for r in bad if not r["v1_name_only_flagged"]],
                "benign_flagged_anyway": sum(r["v1_name_only_flagged"] for r in good),
                "can_say_unsafe": False,
            },
            "v2_byte_scan": {
                "malicious_flagged": sum(r["v2_verdict"] != "SAFE_FOR_TESTED_RISKS" for r in bad),
                "malicious_missed": [r["path"] for r in bad if r["v2_verdict"] == "SAFE_FOR_TESTED_RISKS"],
                "benign_flagged": sum(r["v2_verdict"] != "SAFE_FOR_TESTED_RISKS" for r in good),
                "verdicts_matching_label": sum(r["v2_correct"] for r in rows),
            },
        },
        "files": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", type=Path)
    group.add_argument("--write", type=Path)
    args = parser.parse_args()
    result = run()
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    s = result["summary"]
    line = (f"{s['files']} files. Name-only flagged {s['v1_name_only']['malicious_flagged']}/{s['malicious_or_suspicious']} "
            f"bad files and {s['v1_name_only']['benign_flagged_anyway']}/{s['benign']} benign; byte scan flagged "
            f"{s['v2_byte_scan']['malicious_flagged']}/{s['malicious_or_suspicious']} and "
            f"{s['v2_byte_scan']['benign_flagged']}/{s['benign']} benign.")
    if args.check:
        if args.check.read_text(encoding="utf-8") != text:
            print("Corpus results differ from the committed JSON.", file=sys.stderr)
            return 1
        print("Verified. " + line)
    elif args.write:
        args.write.write_text(text, encoding="utf-8")
        print("Wrote. " + line)
    else:
        print(text + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
