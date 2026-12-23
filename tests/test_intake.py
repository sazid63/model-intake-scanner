import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import intake
from intake import MAX_BYTES

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "fixtures" / "mixed.json"
MODEL = "example/inert-model"
REV = "1234567890abcdef1234567890abcdef12345678"

class IntakeTests(unittest.TestCase):
    def setUp(self):
        envelope = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.info = envelope["info"]
        self.tree = envelope["tree"]

    def inspect(self):
        return intake.inspect(MODEL, REV, self.info, self.tree)

    def test_filename_classification_and_custom_code(self):
        r = self.inspect()
        self.assertEqual(r["disposition"], "REVIEW_REQUIRED")
        self.assertEqual(r["class_counts"], {
            "text_like_name_only": 2, "safetensors_extension_only": 1,
            "possible_pickle_or_unsafe_loader_format": 1, "code_or_executable_name": 1,
            "archive_not_inspected": 1, "unclassified_file": 1, "other_model_format_not_inspected": 1,
        })
        self.assertEqual(r["custom_code_metadata_markers"], ["config.auto_map"])
        self.assertFalse(r["automatic_approval"])

    def test_only_text_and_safetensors_still_not_approved(self):
        self.tree = self.tree[:3]
        self.info["siblings"] = self.info["siblings"][:3]
        self.info["config"] = {"model_type": "inert"}
        r = self.inspect()
        self.assertEqual(r["disposition"], "NO_LISTED_FLAGS_MANUAL_REVIEW")
        self.assertFalse(r["automatic_approval"])

    def test_missing_summary_is_incomplete_when_no_listed_flags(self):
        self.tree = self.tree[:3]
        self.info["siblings"] = self.info["siblings"][:3]
        del self.info["config"]
        self.assertEqual(self.inspect()["disposition"], "INCOMPLETE")

    def test_custom_pipeline_marker_in_secondary_metadata(self):
        self.info["transformersInfo"] = {"summary": {"custom_pipelines": {"foo": {"impl": "test"}}}}
        self.assertEqual(self.inspect()["custom_code_metadata_markers"],
                         ["config.auto_map", "transformersInfo.summary.custom_pipelines"])

    def test_commit_and_model_mismatch_or_restricted_access_fail_closed(self):
        for field, val in [("sha", "0" * 40), ("id", "other/model"), ("gated", "auto"),
                           ("private", True), ("disabled", None)]:
            with self.subTest(field=field):
                original = self.info[field]
                self.info[field] = val
                with self.assertRaises(intake.IntakeError):
                    self.inspect()
                self.info[field] = original

    def test_mismatch_missing_or_duplicates_fail_closed(self):
        for transform in [lambda x: x[:-1], lambda x: x + [x[-1]], lambda x: [],
                          lambda x: [{"type": "link", "path": "alias", "size": 0}]]:
            with self.subTest(transform=transform):
                with self.assertRaises(intake.IntakeError):
                    intake.inspect(MODEL, REV, self.info, transform(self.tree))

    def test_malformed_paths_sizes_fail_closed(self):
        for change in [{"path": "../file"}, {"path": "folder\\file"}, {"path": "/file"},
                       {"path": "fold//file"}, {"size": -1}, {"size": True}]:
            with self.subTest(change=change):
                bad = copy.deepcopy(self.tree)
                bad[0].update(change)
                with self.assertRaises(intake.IntakeError):
                    intake.inspect(MODEL, REV, self.info, bad)

    def test_empty_dot_and_control_path_components_are_rejected(self):
        for path in ("", ".", "a/./b", "a/../b", "bad\nname", "bad" + chr(127), None):
            with self.subTest(path=path):
                self.assertFalse(intake.valid_path(path))
        self.assertTrue(intake.valid_path("a"))
        self.assertTrue(intake.valid_path("nested/folder/file.txt"))

    def test_zero_byte_file_and_directory_rows_are_supported(self):
        self.info["config"] = {"model_type": "inert"}
        self.info["siblings"] = [{"rfilename": "empty.txt"}]
        self.tree = [
            {"type": "directory", "path": "empty-folder"},
            {"type": "file", "path": "empty.txt", "size": 0},
        ]
        result = self.inspect()
        self.assertEqual(result["file_count"], 1)
        self.assertEqual(result["inventory"][0]["size_bytes"], 0)
        self.assertEqual(result["disposition"], "NO_LISTED_FLAGS_MANUAL_REVIEW")

    def test_filename_signals_can_be_benign_and_remain_name_only(self):
        self.assertEqual(intake.file_class("examples/notes.py"), "code_or_executable_name")
        self.assertEqual(intake.file_class("examples/notes.txt"), "text_like_name_only")
        self.assertEqual(intake.file_class("weights.safetensors"), "safetensors_extension_only")

    def test_model_identifier_and_pinning_validation(self):
        for m, r in [(MODEL, "main"), (MODEL, "a" * 39), (MODEL, "A" * 40),
                     ("https://other.invalid/a/b", REV), ("example/m%2fodel", REV)]:
            with self.subTest(m=m, r=r):
                with self.assertRaises(intake.IntakeError):
                    intake.model_urls(m, r)
        urls = intake.model_urls(MODEL, REV)
        self.assertTrue(all(u.startswith("https://huggingface.co/api/models/") for u in urls))
        self.assertTrue(all(REV in u for u in urls))

    def test_parser_rejects_duplicate_keys_and_nonstandard_constants(self):
        for value in [b'{"x":1,"x":2}', b'{"x":NaN}']:
            with self.subTest(value=value):
                with self.assertRaises(intake.IntakeError):
                    intake.parse_json(value)

    def test_parser_accepts_exact_byte_limit_and_rejects_invalid_bytes_or_overflow(self):
        at_limit = b"{}" + b" " * (MAX_BYTES - 2)
        self.assertEqual(intake.parse_json(at_limit), {})
        for value in (b"\xff", b"{}" + b" " * (MAX_BYTES - 1)):
            with self.subTest(size=len(value)):
                with self.assertRaises(intake.IntakeError):
                    intake.parse_json(value)

    def test_live_uses_only_two_canonical_metadata_endpoints(self):
        with patch("intake.read_json", side_effect=[self.info, self.tree]) as fetch:
            result = intake.scan_live(MODEL, REV)
        self.assertEqual([c.args[0] for c in fetch.call_args_list],
                         list(intake.model_urls(MODEL, REV)))
        self.assertEqual(result["source"], "hugging_face_public_api")

    def test_http_redirects_refused_and_link_header_fails_closed(self):
        self.assertIsNone(intake.NoRedirect().redirect_request(None, None, 302, "", {},
                                                                "https://elsewhere.invalid"))
        from email.message import Message
        from unittest.mock import MagicMock
        url = intake.model_urls(MODEL, REV)[1]
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.geturl.return_value = url
        response.headers = Message()
        response.headers["Content-Type"] = "application/json"
        response.headers["Link"] = '<https://huggingface.co/api/models/>; rel="next"'
        with patch("intake.urllib.request.build_opener") as build:
            build.return_value.open.return_value = response
            with self.assertRaisesRegex(intake.IntakeError, "pagination"):
                intake.read_json(url)
        response.read.assert_not_called()

    def test_http_response_location_status_type_and_encoding_are_checked_offline(self):
        from email.message import Message
        from unittest.mock import MagicMock

        url = intake.model_urls(MODEL, REV)[0]
        cases = (
            ("location", "https://elsewhere.invalid/", 200, "application/json", "", "unexpected"),
            ("status", url, 204, "application/json", "", "unexpected"),
            ("content_type", url, 200, "text/plain", "", "application/json"),
            ("encoding", url, 200, "application/json", "gzip", "encoding"),
        )
        for name, location, status, content_type, encoding, message in cases:
            with self.subTest(name=name):
                response = MagicMock()
                response.__enter__.return_value = response
                response.status = status
                response.geturl.return_value = location
                response.headers = Message()
                response.headers["Content-Type"] = content_type
                response.headers["Content-Encoding"] = encoding
                with patch("intake.urllib.request.build_opener") as build:
                    build.return_value.open.return_value = response
                    with self.assertRaisesRegex(intake.IntakeError, message):
                        intake.read_json(url)
                response.read.assert_not_called()

    def test_cli_fixture_exit_and_json(self):
        p = subprocess.run([sys.executable, str(ROOT / "intake.py"), MODEL, REV,
                            "--fixture", str(FIXTURE)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(json.loads(p.stdout)["source"], "local_fixture_unverified")

    def test_cli_invalid_input_emits_incomplete_without_network(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), patch("intake.read_json") as fetch:
            self.assertEqual(intake.cli([MODEL, "main"]), 2)
        fetch.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())["disposition"], "INCOMPLETE")


    def test_cli_default_matches_explicit_json_and_original_contract(self):
        args = [sys.executable, str(ROOT / "intake.py"), MODEL, REV, "--fixture", str(FIXTURE)]
        default = subprocess.run(args, capture_output=True, text=True)
        explicit = subprocess.run(args + ["--format", "json"], capture_output=True, text=True)
        self.assertEqual((default.returncode, default.stdout), (explicit.returncode, explicit.stdout))
        expected = self.inspect()
        expected["source"] = "local_fixture_unverified"
        self.assertEqual(default.stdout, json.dumps(expected, indent=2, sort_keys=True) + "\n")

    def test_markdown_cli_matches_generated_fixture_example(self):
        args = [sys.executable, str(ROOT / "intake.py"), MODEL, REV, "--fixture", str(FIXTURE),
                "--format", "markdown"]
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, (ROOT / "results" / "offline-example.md").read_text(encoding="utf-8"))
        self.assertIn("Automatic approval: **No**", result.stdout)
        self.assertIn("Do not enable remote code.", result.stdout)
        self.assertIn("Local offline fixture", result.stdout)

    def test_markdown_untrusted_values_stay_in_single_code_span(self):
        punct = "<sample> [label](https://example.invalid)\n" + chr(96) + "\u202e\u001b"
        span = intake.md_value(punct)
        self.assertEqual(span.count(chr(96)), 2)
        self.assertTrue(span.isascii())
        self.assertFalse(any(c in span for c in "<>[]():\n\x1b"))
        self.assertIn(r"\u{003c}sample\u{003e}", span)
        self.assertIn(r"\u{0060}\u{202e}\u{001b}", span)
        self.assertIn(r"https\u{003a}//example.invalid", span)
        escaped = intake.render_markdown({
            "model": punct, "revision": punct, "disposition": "INCOMPLETE", "error": punct
        })
        self.assertNotIn("https://", escaped)
        self.assertNotIn("<sample>", escaped)
        self.assertIn("Keep intake on hold.", escaped)

    def test_markdown_bounds_lists_and_fields(self):
        r = self.inspect()
        r["flagged_paths"] = [{"path": "x" * 200 + "UNSHOWN", "classification": "unclassified_file"}] * 35
        r["custom_code_metadata_markers"] = ["marker"] * 33
        rendered = intake.render_markdown(r)
        self.assertNotIn("UNSHOWN", rendered)
        self.assertIn("5 more flagged paths; see JSON.", rendered)
        self.assertIn("3 more metadata hints; see JSON.", rendered)

    def test_markdown_no_listed_flags_requires_manual_review(self):
        self.tree = self.tree[:3]
        self.info["siblings"] = self.info["siblings"][:3]
        self.info["config"] = {"model_type": "inert"}
        rendered = intake.render_markdown(self.inspect())
        self.assertIn("NO_LISTED_FLAGS_MANUAL_REVIEW", rendered)
        self.assertIn("confirm publisher provenance", rendered)
        self.assertIn("Automatic approval: **No**", rendered)


if __name__ == "__main__":
    unittest.main()
