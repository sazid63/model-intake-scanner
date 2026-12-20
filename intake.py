"""Read-only Hugging Face model intake: API JSON only; no artifact loading."""
import argparse
import datetime as dt
import http.client
import json
import re
import sys
import urllib.request
from pathlib import Path, PurePosixPath
from urllib.parse import quote

ORIGIN = "https://huggingface.co"
MAX_BYTES = 4 * 1024 * 1024
SLUG = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?")
SHA = re.compile(r"[0-9a-f]{40}")
ARCHIVE = {".zip", ".tar", ".gz", ".7z", ".rar", ".bz2", ".xz", ".tgz"}
PICKLE = {".pt", ".pth", ".pkl", ".pickle", ".joblib", ".ckpt", ".dill"}
CODE = {".py", ".pyw", ".pyc", ".pyo", ".sh", ".ps1", ".bat", ".cmd", ".js",
        ".ts", ".ipynb", ".exe", ".dll", ".so", ".dylib", ".wasm", ".msi", ".jar"}
OTHER_MODELS = {".onnx", ".h5", ".hdf5", ".pb", ".tflite", ".msgpack", ".ot",
                ".gguf", ".keras", ".mlmodel", ".npz", ".npy"}
TEXT = {".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".tsv", ".rst"}
MARKERS = {"auto_map", "custom_pipelines"}

class IntakeError(ValueError):
    pass

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None

def model_urls(model, revision):
    parts = model.split("/")
    if len(parts) != 2 or any(not SLUG.fullmatch(p) or ".." in p or "--" in p for p in parts):
        raise IntakeError("model must be a canonical namespace/name; URLs and aliases are not accepted")
    if not SHA.fullmatch(revision):
        raise IntakeError("revision must be a full lowercase 40-character commit SHA")
    base = ORIGIN + "/api/models/" + "/".join(quote(p, safe="") for p in parts)
    return (base + "/revision/" + revision,
            base + "/tree/" + revision + "?recursive=true&expand=false")

def unique_object(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise IntakeError("duplicate JSON object key")
        obj[k] = v
    return obj

def invalid_constant(value):
    raise IntakeError("non-standard JSON constant")

def parse_json(raw):
    if len(raw) > MAX_BYTES:
        raise IntakeError("JSON response exceeded local byte limit")
    try:
        return json.loads(raw, object_pairs_hook=unique_object, parse_constant=invalid_constant)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise IntakeError("invalid or deeply nested JSON") from exc

def read_json(url):
    # Explicitly no ambient proxy, .netrc lookup, token, or redirect.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    request = urllib.request.Request(url, headers={
        "Accept": "application/json", "Accept-Encoding": "identity",
        "User-Agent": "ModelIntakeMetadata/1.0",
    })
    with opener.open(request, timeout=15) as response:
        if response.geturl() != url or response.status != 200:
            raise IntakeError("endpoint returned unexpected location or status")
        if response.headers.get_content_type() != "application/json":
            raise IntakeError("endpoint did not return application/json")
        if response.headers.get("Content-Encoding", "").lower() not in {"", "identity"}:
            raise IntakeError("endpoint returned unsupported response encoding")
        if response.headers.get("Link"):
            raise IntakeError("pagination indicated; this scanner does not classify partial inventories")
        return parse_json(response.read(MAX_BYTES + 1))

def valid_path(path):
    if not isinstance(path, str) or not path or "\\" in path:
        return False
    return all(p not in {"", ".", ".."} for p in path.split("/")) and not any(
        ord(c) < 32 or ord(c) == 127 for c in path
    )

def file_class(path):
    name = PurePosixPath(path).name.lower()
    ext = PurePosixPath(path).suffix.lower()
    if ext in CODE:
        return "code_or_executable_name"
    if ext in PICKLE or re.fullmatch(r"pytorch_model(?:-\d+-of-\d+)?\.bin", name):
        return "possible_pickle_or_unsafe_loader_format"
    if ext == ".safetensors":
        return "safetensors_extension_only"
    if ext in ARCHIVE:
        return "archive_not_inspected"
    if ext in OTHER_MODELS:
        return "other_model_format_not_inspected"
    if ext in TEXT or name in {"license", "copying", ".gitattributes", ".gitignore"}:
        return "text_like_name_only"
    return "unclassified_file"

def inspect(model, revision, info, tree):
    model_urls(model, revision)
    if not isinstance(info, dict) or info.get("id") != model or info.get("sha") != revision:
        raise IntakeError("metadata identity does not match exact requested model and revision")
    if any(info.get(k) is not False for k in ("private", "gated", "disabled")):
        raise IntakeError("model metadata did not confirm public, ungated, enabled access")
    if not isinstance(tree, list) or not tree:
        raise IntakeError("missing or empty repository tree")
    manifest = []
    all_paths = set()
    for row in tree:
        if not isinstance(row, dict):
            raise IntakeError("unrecognized tree row")
        path, size, kind = row.get("path"), row.get("size"), row.get("type")
        if not valid_path(path) or path in all_paths or kind not in ("file", "directory"):
            raise IntakeError("invalid, duplicate, or unsupported tree path")
        all_paths.add(path)
        if kind == "file":
            if type(size) is not int or size < 0:
                raise IntakeError("missing or invalid provider-reported file size")
            manifest.append({"path": path, "size_bytes": size, "classification": file_class(path)})
    paths = {row["path"] for row in manifest}
    siblings = info.get("siblings")
    if not isinstance(siblings, list):
        raise IntakeError("pinned model response did not expose sibling paths")
    names = [row.get("rfilename") if isinstance(row, dict) else None for row in siblings]
    if not paths or any(not valid_path(name) for name in names) or len(names) != len(paths) or set(names) != paths:
        raise IntakeError("tree and pinned model sibling inventory do not agree")
    summary = info.get("config")
    config_status = "hub_summary_only" if isinstance(summary, dict) and summary else "missing_or_empty_hub_summary"
    marker_paths = []
    # Traverse JSON metadata only; marker keys are hints, never imported or followed.
    stack = [("config", summary), ("transformersInfo", info.get("transformersInfo"))]
    while stack:
        key, value = stack.pop()
        if isinstance(value, dict):
            for name, item in value.items():
                label = key + "." + name
                if name in MARKERS and item not in (None, {}, [], ""):
                    marker_paths.append(label)
                if isinstance(item, (dict, list)):
                    stack.append((label, item))
        elif isinstance(value, list):
            stack.extend((f"{key}[{i}]", item) for i, item in enumerate(value)
                         if isinstance(item, (dict, list)))
    counts = {}
    manifest.sort(key=lambda row: row["path"])
    for row in manifest:
        k = row["classification"]
        counts[k] = counts.get(k, 0) + 1
    excluded_from_flags = {"text_like_name_only", "safetensors_extension_only"}
    findings = [row for row in manifest if row["classification"] not in excluded_from_flags]
    if findings or marker_paths:
        disposition = "REVIEW_REQUIRED"
    elif config_status == "missing_or_empty_hub_summary":
        disposition = "INCOMPLETE"
    else:
        disposition = "NO_LISTED_FLAGS_MANUAL_REVIEW"
    return {
        "schema_version": 1, "model": model, "revision": revision, "disposition": disposition,
        "automatic_approval": False, "file_count": len(manifest),
        "inventory_check": "tree_and_siblings_agree", "class_counts": counts,
        "config_visibility": config_status, "custom_code_metadata_markers": sorted(marker_paths),
        "flagged_paths": findings, "inventory": manifest,
        "unknowns": ["Artifact bytes, file magic, signatures, and behavior not verified.",
                     "Hub summary may omit custom-code metadata; raw model files not read.",
                     "Filename classification is not a safety verdict; manual review is mandatory."],
    }

def scan_live(model, revision):
    info_url, tree_url = model_urls(model, revision)
    output = inspect(model, revision, read_json(info_url), read_json(tree_url))
    output["source"] = "hugging_face_public_api"
    output["source_urls"] = [info_url, tree_url]
    output["observed_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return output


REVIEW_GUIDANCE = {
    "possible_pickle_or_unsafe_loader_format": (
        "Possible unsafe-loader format",
        "Keep these files out of the intake. Ask for a pinned release that does not require a legacy loader.",
    ),
    "code_or_executable_name": (
        "Code or executable filename",
        "Keep repository code untrusted. Route the file list to the owner of the code-review process.",
    ),
    "archive_not_inspected": (
        "Archive contents unknown",
        "Leave archives unopened and ask for a file-level manifest from the publisher.",
    ),
    "other_model_format_not_inspected": (
        "Uninspected model format",
        "Confirm which formats your intake policy allows. Treat unsupported formats as out of scope.",
    ),
    "unclassified_file": (
        "Unclassified filename",
        "Ask the publisher to identify the file and explain whether it is needed.",
    ),
}

MD_VALUE_CHAR = re.compile(r"[A-Za-z0-9 ./_-]")
MD_VALUE_LIMIT = 160
MD_LIST_LIMIT = 30

def md_value(value):
    """Render data in a code span, with delimiter/control/Unicode characters visible."""
    raw = str(value)
    escaped = "".join(c if MD_VALUE_CHAR.fullmatch(c) else "\\u{" + f"{ord(c):04x}" + "}"
                      for c in raw[:MD_VALUE_LIMIT])
    if len(raw) > MD_VALUE_LIMIT:
        escaped += " ... [truncated]"
    # Code spans disable Markdown formatting and GFM auto-links. Input cannot
    # contribute a backtick, HTML tag, line break, or control character.
    return chr(96) + (escaped if escaped.strip() else "(empty)") + chr(96)

def render_markdown(result):
    """Render a stable human summary; the default JSON remains the complete record."""
    disposition = result["disposition"]
    lines = [
        "# Model intake review", "",
        "- Model: " + md_value(result["model"]),
        "- Revision: " + md_value(result["revision"]),
        "- Disposition: **" + {
            "REVIEW_REQUIRED": "REVIEW_REQUIRED",
            "INCOMPLETE": "INCOMPLETE",
            "NO_LISTED_FLAGS_MANUAL_REVIEW": "NO_LISTED_FLAGS_MANUAL_REVIEW",
        }[disposition] + "**",
        "- Automatic approval: **No**",
    ]
    if result.get("source") == "local_fixture_unverified":
        lines.append("- Evidence: Local offline fixture (unverified; not a public observation).")
    elif result.get("source") == "hugging_face_public_api":
        lines.append("- Evidence: Public Hugging Face API metadata at the pinned revision.")
    if "file_count" in result:
        lines.append(f"- Inventory: {result['file_count']} files; pinned tree and sibling list agree.")

    lines += ["", "## Why this disposition", ""]
    if "error" in result:
        lines.append("The scanner could not verify the intake: " + md_value(result["error"]) + ".")
    elif disposition == "REVIEW_REQUIRED":
        lines.append("The inventory or exposed metadata contains signals that require review.")
    elif disposition == "INCOMPLETE":
        lines.append("The Hub config summary is missing or empty; metadata coverage is insufficient.")
    else:
        lines.append("No listed signals were found. Name-based checks and a partial metadata summary do not establish safety.")

    flags = result.get("flagged_paths", [])
    markers = result.get("custom_code_metadata_markers", [])
    counts = result.get("class_counts", {})
    if flags:
        lines += ["", "### Flagged paths", ""]
        for row in flags[:MD_LIST_LIMIT]:
            category = REVIEW_GUIDANCE.get(row["classification"], ("Unclassified finding", ""))[0]
            lines.append(f"- {md_value(row['path'])}: {category}.")
        if len(flags) > MD_LIST_LIMIT:
            lines.append(f"- {len(flags) - MD_LIST_LIMIT} more flagged paths; see JSON.")
    if markers:
        lines += ["", "### Custom-code metadata hints", ""]
        for marker in markers[:MD_LIST_LIMIT]:
            lines.append("- " + md_value(marker))
        if len(markers) > MD_LIST_LIMIT:
            lines.append(f"- {len(markers) - MD_LIST_LIMIT} more metadata hints; see JSON.")
    if counts.get("safetensors_extension_only", 0):
        lines += ["", "A safetensors filename does not validate the file or clear other findings."]

    lines += ["", "## Next steps", ""]
    if disposition == "INCOMPLETE":
        lines.append("- Keep intake on hold. Confirm the canonical public model ID and exact revision; if evidence is still incomplete, ask for a complete pinned manifest.")
    if result.get("config_visibility") == "missing_or_empty_hub_summary" and disposition != "INCOMPLETE":
        lines.append("- Ask for metadata that explains whether the pinned revision needs custom model code.")
    for code, (_, step) in REVIEW_GUIDANCE.items():
        if counts.get(code):
            lines.append("- " + step)
    if markers:
        lines.append("- Ask for a standard model or an explanation of its custom-code dependency. Do not enable remote code.")
    if disposition == "NO_LISTED_FLAGS_MANUAL_REVIEW":
        lines.append("- Ask a reviewer to confirm publisher provenance, allowed formats, and loader requirements for this exact revision.")
    lines += [
        "- Record the reviewer decision against this exact revision. Do not treat this report as approval.",
        "",
        "## Limits", "",
        "- This scanner does not fetch model artifacts, inspect bytes, verify signatures, deserialize files, or execute repository code.",
        "- The Hub summary can omit custom-code metadata. JSON retains the full inventory and machine-readable disposition.",
    ]
    return "\n".join(lines)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Canonical namespace/name")
    parser.add_argument("revision", help="Exact lowercase 40-character commit SHA")
    parser.add_argument("--fixture", type=Path, help="Offline JSON envelope containing info and tree")
    parser.add_argument("--format", choices=("json", "markdown"), default="json",
                        help="Output format (default: JSON)")
    args = parser.parse_args(argv)
    try:
        model_urls(args.model, args.revision)
        if args.fixture:
            with args.fixture.open("rb") as stream:
                fixture = parse_json(stream.read(MAX_BYTES + 1))
            if not isinstance(fixture, dict):
                raise IntakeError("fixture must be an object")
            result = inspect(args.model, args.revision, fixture.get("info"), fixture.get("tree"))
            result["source"] = "local_fixture_unverified"
        else:
            result = scan_live(args.model, args.revision)
    except (IntakeError, OSError, http.client.HTTPException) as exc:
        result = {
            "schema_version": 1, "model": args.model, "revision": args.revision,
            "disposition": "INCOMPLETE", "automatic_approval": False, "error": str(exc)
        }
    print(render_markdown(result) if args.format == "markdown" else json.dumps(result, indent=2, sort_keys=True))
    return {"INCOMPLETE": 2, "REVIEW_REQUIRED": 1, "NO_LISTED_FLAGS_MANUAL_REVIEW": 0}[result["disposition"]]

if __name__ == "__main__":
    sys.exit(cli())
