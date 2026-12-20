"""Download pinned public Hugging Face files as bytes and scan them; never load them.

    python hf_artifact_scan.py --output-dir results/hf-artifact-scan

Every file is fetched at an exact commit, checked against the hash the Hub
publishes for it (LFS sha256 or git blob sha1), scanned with artifact_scan and
then deleted. Nothing is imported, unpickled or executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import PurePosixPath
from urllib.parse import quote, urlsplit

import artifact_scan
from intake import model_urls, parse_json

MAX_DOWNLOAD = 64 * 1024**2
HF_HOSTS = ("huggingface.co", "hf.co")
TARGETS = (
    # Hugging Face's own test repo with deliberately dangerous pickles.
    ("mcpotato/42-eicar-street", "8fb61c4d511e9aaff0ea55396a124aa292830efc"),
    ("hf-internal-testing/tiny-random-gpt2", "71034c5d8bde858ff824298bdedc65515b97d2b9"),
    ("hf-internal-testing/tiny-random-bert", "f171d7baecaf37b5da5a3616d8833b9969753535"),
)


def hf_host(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(host == h or host.endswith("." + h) for h in HF_HOSTS)


class HFRedirectsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not hf_host(newurl):
            raise urllib.error.URLError("redirect left Hugging Face hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(HFRedirectsOnly())


def get(url: str, limit: int) -> bytes:
    if not hf_host(url):
        raise ValueError("refusing non-Hugging Face URL")
    req = urllib.request.Request(url, headers={"User-Agent": "ModelIntakeArtifactScan/2.0"})
    with OPENER.open(req, timeout=60) as resp:
        data = resp.read(limit + 1)
    if len(data) > limit:
        raise ValueError("download exceeded size limit")
    return data


def tree(model: str, revision: str) -> list[dict]:
    _, tree_url = model_urls(model, revision)
    rows = parse_json(get(tree_url, 4 * 1024**2))
    return [r for r in rows if isinstance(r, dict) and r.get("type") == "file"]


def verify(row: dict, data: bytes) -> str:
    lfs = row.get("lfs")
    if isinstance(lfs, dict) and lfs.get("oid"):
        return "sha256_match" if hashlib.sha256(data).hexdigest() == lfs["oid"] else "SHA256_MISMATCH"
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return "git_blob_match" if blob == row.get("oid") else "GIT_BLOB_MISMATCH"


def scan_model(model: str, revision: str) -> dict:
    rows = tree(model, revision)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        integrity = {}
        skipped = []
        for row in rows:
            path = row["path"]
            if not isinstance(path, str) or PurePosixPath(path).is_absolute() or ".." in path.split("/"):
                raise ValueError("unsafe path in tree")
            if row.get("size", 0) > MAX_DOWNLOAD:
                skipped.append(path)
                continue
            url = (f"https://huggingface.co/{quote(model, safe='/')}/resolve/{revision}/"
                   + quote(path, safe="/"))
            data = get(url, MAX_DOWNLOAD)
            integrity[path] = verify(row, data)
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        report = artifact_scan.scan_directory(root)
    if any("MISMATCH" in v for v in integrity.values()):
        report["verdict"] = "NEEDS_REVIEW"
    report.update(model=model, revision=revision, integrity=integrity, skipped_over_size_limit=skipped)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for model, revision in TARGETS:
        report = scan_model(model, revision)
        slug = model.replace("/", "__")
        (args.output_dir / f"{slug}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (args.output_dir / f"{slug}.md").write_text(
            artifact_scan.render_markdown(report, f"{model} @ {revision[:12]}"), encoding="utf-8")
        summary.append({"model": model, "revision": revision, "verdict": report["verdict"],
                        "files": report["file_count"], "by_severity": report["files_by_max_severity"],
                        "integrity_ok": all("MISMATCH" not in v for v in report["integrity"].values()),
                        "dangerous_imports": sorted({f"{i['module']}.{i['name']}" for f in report["files"]
                                                     for i in f["imports"] if i["classification"] == "CRITICAL"})})
        print(model, report["verdict"], report["file_count"])
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
