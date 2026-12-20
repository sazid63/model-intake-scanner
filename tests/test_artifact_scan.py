import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import artifact_scan
import benchmark_artifacts
import corpus
import hf_artifact_scan

ROOT = Path(__file__).resolve().parent.parent


class ArtifactScanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_every_corpus_file_gets_its_labelled_verdict(self):
        for label in corpus.build(self.root):
            result = artifact_scan.scan_file(self.root / label["path"], label["path"])
            self.assertEqual(artifact_scan.verdict([result]), label["expected"], label["path"])

    def test_committed_corpus_benchmark_is_reproducible(self):
        committed = json.loads((ROOT / "results" / "synthetic-corpus-benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual(committed, json.loads(json.dumps(benchmark_artifacts.run(), sort_keys=True)))

    def test_scanner_never_unpickles(self):
        path = self.write("x.pkl", corpus.call("os", "system"))
        with patch.object(pickle, "loads", side_effect=AssertionError("loaded")), \
             patch.object(pickle, "load", side_effect=AssertionError("loaded")), \
             patch("os.system", side_effect=AssertionError("executed")):
            self.assertEqual(artifact_scan.verdict([artifact_scan.scan_file(path)]), "UNSAFE")

    def test_real_cpython_pickle_of_dangerous_reduce_is_unsafe(self):
        class Evil:
            def __reduce__(self):
                return (eval, ("1+1",))
        data = pickle.dumps(Evil(), protocol=4)
        result = artifact_scan.scan_pickle_bytes(data)
        self.assertIn(("builtins", "eval"), {(i["module"], i["name"]) for i in result["imports"]})

    def test_disguised_pickle_is_called_out_as_format_mismatch(self):
        result = artifact_scan.scan_file(self.write("model.safetensors", corpus.call("os", "system")))
        self.assertIn("format_mismatch", {f["code"] for f in result["findings"]})

    def test_safetensors_trailing_bytes_and_bad_dtype(self):
        ok = corpus.safetensors({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"\x00" * 4)
        codes = lambda d: {f["code"] for f in artifact_scan.check_safetensors(d)}
        self.assertEqual(codes(ok), {"safetensors_valid"})
        self.assertIn("safetensors_trailing_bytes", codes(ok + b"junk"))
        bad = corpus.safetensors({"w": {"dtype": "PY_OBJECT", "shape": [1], "data_offsets": [0, 4]}}, b"\x00" * 4)
        self.assertIn("safetensors_bad_entry", codes(bad))

    def test_zip_bomb_ratio_flagged(self):
        import io, zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("archive/data/0", b"\x00" * 5_000_000)
        result = artifact_scan.scan_file(self.write("bomb.pt", buf.getvalue()))
        self.assertIn("zip_bomb_ratio", {f["code"] for f in result["findings"]})

    def test_directory_report_and_markdown(self):
        corpus.build(self.root)
        report = artifact_scan.scan_directory(self.root)
        self.assertEqual(report["verdict"], "UNSAFE")
        self.assertFalse(report["automatic_approval"])
        md = artifact_scan.render_markdown(report, "corpus")
        self.assertIn("UNSAFE: do not load", md)
        self.assertIn("os.system", md)

    def test_code_file_needs_review(self):
        result = artifact_scan.scan_file(self.write("modeling_custom.py", b"import os\n"))
        self.assertEqual(result["max_severity"], "MEDIUM")

    def test_hf_scan_verifies_hashes_and_refuses_foreign_redirects(self):
        payload = corpus.call("builtins", "eval", "1")
        good = pickle.dumps({"a": 1}, protocol=4)
        rows = [
            {"type": "file", "path": "danger.dat", "size": len(payload),
             "oid": hashlib.sha1(b"blob %d\0" % len(payload) + payload).hexdigest()},
            {"type": "file", "path": "w.bin", "size": len(good),
             "lfs": {"oid": hashlib.sha256(good).hexdigest()}},
        ]
        files = {"danger.dat": payload, "w.bin": good}

        def fake_get(url, limit):
            return files[url.rsplit("/", 1)[1]]

        with patch.object(hf_artifact_scan, "tree", return_value=rows), patch.object(hf_artifact_scan, "get", fake_get):
            report = hf_artifact_scan.scan_model("example/model", "a" * 40)
        self.assertEqual(report["verdict"], "UNSAFE")
        self.assertEqual(report["integrity"], {"danger.dat": "git_blob_match", "w.bin": "sha256_match"})
        self.assertFalse(hf_artifact_scan.hf_host("https://evil.example/hf.co"))
        self.assertTrue(hf_artifact_scan.hf_host("https://cas-bridge.xethub.hf.co/x"))
        with self.assertRaises(ValueError):
            hf_artifact_scan.get("http://huggingface.co/x", 10)


if __name__ == "__main__":
    unittest.main()
