"""Byte-level scan of model artifacts for code that could run when the model loads.

Nothing here deserializes a file. Pickle streams are read with
``pickletools.genops``, which only decodes opcodes; no object is built and no
import happens. Zip archives are listed and their pickle members read as bytes.
Safetensors headers are parsed as JSON and checked against the file size.

    python artifact_scan.py path/to/model_dir --format markdown
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import pickletools
import struct
import sys
import zipfile
from pathlib import Path, PurePosixPath

MAX_FILE_BYTES = 2 * 1024**3
MAX_PICKLE_BYTES = 256 * 1024**2
MAX_ZIP_MEMBERS = 10_000
MAX_ZIP_RATIO = 200
MAX_SAFETENSORS_HEADER = 100 * 1024**2
SEVERITY = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

# Globals that standard PyTorch / NumPy / sklearn-style weight pickles use to
# rebuild tensors and containers. Loading them does not run arbitrary code.
SAFE_GLOBALS = {
    ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("torch._utils", "_rebuild_tensor"), ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor_v3"), ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_parameter_with_state"), ("torch._utils", "_rebuild_qtensor"),
    ("torch._tensor", "_rebuild_from_type_v2"), ("torch", "Size"), ("torch", "device"),
    ("torch.serialization", "_get_layout"), ("torch", "strided"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode"),
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "slice"),
    ("builtins", "complex"), ("builtins", "bytearray"), ("builtins", "range"),
    ("argparse", "Namespace"),
}
SAFE_TORCH_NAMES = {
    "FloatStorage", "DoubleStorage", "HalfStorage", "BFloat16Storage", "LongStorage",
    "IntStorage", "ShortStorage", "CharStorage", "ByteStorage", "BoolStorage",
    "UntypedStorage", "float32", "float16", "bfloat16", "float64", "int64", "int32",
    "int8", "uint8", "bool",
}
# Modules whose callables can execute code, spawn processes, touch files or the network.
DANGEROUS_MODULES = {
    "os", "posix", "nt", "subprocess", "sys", "runpy", "importlib", "shutil", "socket",
    "requests", "urllib", "urllib.request", "http", "http.client", "webbrowser", "pty",
    "code", "codeop", "ctypes", "marshal", "pickle", "_pickle", "dill", "types", "asyncio",
    "multiprocessing", "threading", "pip", "setuptools", "bdb", "pdb", "timeit", "cProfile",
    "profile", "trace", "platform", "commands", "popen2", "telnetlib", "ftplib", "smtplib",
    "__main__", "numpy.testing._private.utils", "torch.hub", "torch.load", "tempfile",
}
DANGEROUS_BUILTINS = {
    "eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "input", "breakpoint", "help", "exit", "quit",
}
DANGEROUS_PAIRS = {("operator", "attrgetter"), ("operator", "methodcaller"),
                   ("functools", "partial"), ("functools", "reduce")}
STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
              "SHORT_BINSTRING", "BINSTRING", "STRING"}
CALL_OPS = {"REDUCE", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX", "BUILD"}
SAFETENSORS_DTYPES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1, "I16": 2, "U16": 2,
    "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
}
MAGIC = (
    (b"PK\x03\x04", "zip"), (b"\x93NUMPY", "numpy"), (b"GGUF", "gguf"),
    (b"\x89HDF\r\n\x1a\n", "hdf5"), (b"\x7fELF", "elf_executable"), (b"MZ", "windows_executable"),
    (b"\xcf\xfa\xed\xfe", "macho_executable"), (b"#!", "script_shebang"),
)
EXTENSION_FORMAT = {
    ".safetensors": "safetensors", ".bin": "pickle_or_zip", ".pt": "pickle_or_zip",
    ".pth": "pickle_or_zip", ".ckpt": "pickle_or_zip", ".pkl": "pickle", ".pickle": "pickle",
    ".joblib": "pickle", ".dat": "unknown", ".npy": "numpy", ".npz": "zip", ".gguf": "gguf",
    ".h5": "hdf5", ".keras": "zip", ".onnx": "onnx", ".zip": "zip",
}
CODE_EXT = {".py", ".sh", ".ps1", ".bat", ".cmd", ".js", ".ipynb"}
TEXT_EXT = {".json", ".txt", ".md", ".yaml", ".yml", ".csv", ".model", ".gitattributes"}


def finding(severity: str, code: str, detail: str) -> dict:
    return {"severity": severity, "code": code, "detail": detail}


def classify_global(module: str, name: str) -> str:
    """Return CRITICAL, HIGH (unknown) or SAFE for one imported global."""
    if (module, name) in SAFE_GLOBALS or (module == "torch" and name in SAFE_TORCH_NAMES):
        return "SAFE"
    root = module.split(".")[0]
    if module in ("builtins", "__builtin__") and name in DANGEROUS_BUILTINS:
        return "CRITICAL"
    if module in DANGEROUS_MODULES or root in DANGEROUS_MODULES or (module, name) in DANGEROUS_PAIRS:
        return "CRITICAL"
    return "HIGH"


def scan_pickle_bytes(data: bytes, label: str = "stream") -> dict:
    """Decode every pickle in ``data`` (back to back) and list what it imports."""
    findings, imports, opcodes = [], [], {}
    pos, streams = 0, 0
    while pos < len(data):
        if data[pos:].strip(b"\x00\n\r\t ") == b"":
            break
        streams += 1
        strings: list[str] = []
        memo: dict[int, str] = {}
        last = None
        stopped = False
        try:
            for op, arg, at in pickletools.genops(io.BytesIO(data[pos:])):
                name = op.name
                opcodes[name] = opcodes.get(name, 0) + 1
                if name in STRING_OPS:
                    last = arg if isinstance(arg, str) else arg.decode("latin-1") if isinstance(arg, bytes) else str(arg)
                    strings.append(last)
                elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
                    if last is not None:
                        memo[int(arg)] = last
                elif name == "MEMOIZE":
                    if last is not None:
                        memo[len(memo)] = last
                elif name in ("BINGET", "LONG_BINGET", "GET"):
                    last = memo.get(int(arg))
                    if last is not None:
                        strings.append(last)
                elif name in ("GLOBAL", "INST"):
                    module, _, attr = str(arg).partition(" ")
                    imports.append((module, attr, name))
                    last = None
                elif name == "STACK_GLOBAL":
                    if len(strings) >= 2:
                        imports.append((strings[-2], strings[-1], name))
                    else:
                        findings.append(finding("HIGH", "unresolved_stack_global",
                                                f"{label}: STACK_GLOBAL operands could not be resolved"))
                    last = None
                else:
                    if name not in ("PROTO", "FRAME", "MARK"):
                        last = None
                if name == "STOP":
                    pos += at + 1
                    stopped = True
                    break
        except Exception as exc:  # malformed stream: pickletools raises ValueError and friends
            findings.append(finding("HIGH", "pickle_parse_error",
                                    f"{label}: stream {streams} could not be fully decoded ({type(exc).__name__})"))
            break
        if not stopped:
            findings.append(finding("HIGH", "pickle_no_stop", f"{label}: stream {streams} has no STOP opcode"))
            break
    if streams > 1:
        findings.append(finding("MEDIUM", "multiple_pickle_streams", f"{label}: {streams} pickle streams back to back"))
    seen = []
    for module, attr, via in imports:
        verdict = classify_global(module, attr)
        seen.append({"module": module, "name": attr, "opcode": via, "classification": verdict})
        if verdict == "CRITICAL":
            findings.append(finding("CRITICAL", "dangerous_import", f"{label}: imports {module}.{attr}"))
        elif verdict == "HIGH":
            findings.append(finding("HIGH", "unknown_import", f"{label}: imports {module}.{attr} (not on the allowlist)"))
    calls = sum(opcodes.get(op, 0) for op in CALL_OPS)
    if not findings:
        if imports:
            findings.append(finding("LOW", "pickle_standard_globals_only",
                                    f"{label}: legacy pickle; only allowlisted tensor/container globals"))
        else:
            findings.append(finding("LOW", "pickle_plain_data", f"{label}: pickle with no imports (plain data)"))
    return {"streams": streams, "imports": seen, "call_opcodes": calls, "findings": findings}


def sniff(head: bytes) -> str:
    for magic, kind in MAGIC:
        if head.startswith(magic):
            return kind
    if head[:1] == b"\x80" and head[1:2] in (b"\x02", b"\x03", b"\x04", b"\x05"):
        return "pickle"
    if len(head) >= 9:
        (n,) = struct.unpack("<Q", head[:8])
        if 2 <= n <= MAX_SAFETENSORS_HEADER and head[8:9] == b"{":
            return "safetensors"
    if head[:1] in (b"(", b"c", b"]", b"}", b"I", b"S", b"N") and b"\n" in head[:256]:
        return "pickle_protocol0_candidate"
    try:
        head.decode("utf-8")
        return "text"
    except UnicodeDecodeError:
        return "unknown_binary"


def check_safetensors(data: bytes) -> list[dict]:
    if len(data) < 8:
        return [finding("HIGH", "safetensors_truncated", "file shorter than the 8-byte header length")]
    (n,) = struct.unpack("<Q", data[:8])
    if n > MAX_SAFETENSORS_HEADER or 8 + n > len(data):
        return [finding("HIGH", "safetensors_bad_header_length", "header length exceeds limit or file size")]
    try:
        pairs_seen = []
        header = json.loads(data[8:8 + n].decode("utf-8"),
                            object_pairs_hook=lambda p: pairs_seen.append(len(p) != len({k for k, _ in p})) or dict(p))
    except (UnicodeError, ValueError, RecursionError):
        return [finding("HIGH", "safetensors_bad_json", "header is not valid UTF-8 JSON")]
    if any(pairs_seen) or not isinstance(header, dict):
        return [finding("HIGH", "safetensors_bad_json", "header has duplicate keys or is not an object")]
    meta = header.pop("__metadata__", {})
    out = []
    if not isinstance(meta, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in meta.items()):
        out.append(finding("HIGH", "safetensors_bad_metadata", "__metadata__ must map strings to strings"))
    buffer = len(data) - 8 - n
    spans = []
    for key, info in header.items():
        if (not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}
                or info["dtype"] not in SAFETENSORS_DTYPES
                or not isinstance(info["shape"], list)
                or any(type(d) is not int or d < 0 for d in info["shape"])
                or not isinstance(info["data_offsets"], list) or len(info["data_offsets"]) != 2
                or any(type(o) is not int for o in info["data_offsets"])):
            out.append(finding("HIGH", "safetensors_bad_entry", f"tensor entry {key[:80]!r} is malformed"))
            continue
        begin, end = info["data_offsets"]
        count = 1
        for d in info["shape"]:
            count *= d
        if not 0 <= begin <= end <= buffer or end - begin != count * SAFETENSORS_DTYPES[info["dtype"]]:
            out.append(finding("HIGH", "safetensors_bad_offsets", f"tensor {key[:80]!r} offsets do not match its shape or the file"))
            continue
        spans.append((begin, end))
    spans.sort()
    cursor = 0
    for begin, end in spans:
        if begin != cursor:
            out.append(finding("HIGH", "safetensors_gap_or_overlap", "tensor data is not contiguous"))
            break
        cursor = end
    else:
        if spans and cursor != buffer:
            out.append(finding("HIGH", "safetensors_trailing_bytes", "bytes after the last tensor"))
    if not out:
        out.append(finding("INFO", "safetensors_valid", f"{len(header)} tensors; header and offsets are consistent"))
    return out


def check_numpy(data: bytes) -> tuple[list[dict], list[dict]]:
    try:
        major = data[6]
        if major == 1:
            (hlen,) = struct.unpack("<H", data[8:10]); start = 10
        else:
            (hlen,) = struct.unpack("<I", data[8:12]); start = 12
        header = ast.literal_eval(data[start:start + hlen].decode("latin-1"))
        descr = str(header["descr"])
    except (IndexError, struct.error, ValueError, SyntaxError, KeyError, TypeError, MemoryError):
        return [finding("HIGH", "numpy_bad_header", "NPY header could not be parsed")], []
    if "O" in descr:
        result = scan_pickle_bytes(data[start + hlen:], "object array payload")
        return ([finding("HIGH", "numpy_object_dtype", "object dtype needs allow_pickle=True to load")]
                + result["findings"]), result["imports"]
    return [finding("INFO", "numpy_plain_dtype", f"dtype {descr[:20]}; no pickle needed")], []


def check_zip(data: bytes) -> tuple[list[dict], list[dict]]:
    out, imports = [], []
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        members = archive.infolist()
    except (zipfile.BadZipFile, ValueError, OSError):
        return [finding("HIGH", "zip_unreadable", "zip directory could not be read")], []
    if len(members) > MAX_ZIP_MEMBERS:
        return [finding("HIGH", "zip_too_many_members", f"{len(members)} members")], []
    total = sum(m.file_size for m in members)
    if total > MAX_ZIP_RATIO * max(1, len(data)):
        out.append(finding("HIGH", "zip_bomb_ratio", "uncompressed size is far larger than the archive"))
    pickles = 0
    for m in members:
        p = PurePosixPath(m.filename.replace("\\", "/"))
        if p.is_absolute() or ".." in p.parts or m.filename.startswith(("/", "\\")) or ":" in p.parts[0]:
            out.append(finding("CRITICAL", "zip_path_traversal", f"member {m.filename[:120]!r} escapes the archive"))
            continue
        if m.file_size > MAX_PICKLE_BYTES and p.suffix == ".pkl":
            out.append(finding("HIGH", "zip_member_too_large", f"{m.filename[:120]!r} exceeds scan limit"))
            continue
        if p.suffix in (".pkl", ".pickle") or p.name == "data.pkl":
            pickles += 1
            result = scan_pickle_bytes(archive.read(m), m.filename[:120])
            out.extend(result["findings"]); imports.extend(result["imports"])
        elif p.suffix in (".py", ".sh", ".exe", ".dll", ".so"):
            out.append(finding("HIGH", "zip_code_member", f"archive contains code file {m.filename[:120]!r}"))
    if not pickles and not out:
        out.append(finding("INFO", "zip_no_pickles", f"{len(members)} members, no pickle streams"))
    return out, imports


def scan_file(path: Path, display: str | None = None) -> dict:
    display = display or path.name
    size = path.stat().st_size
    ext = path.suffix.lower()
    claimed = EXTENSION_FORMAT.get(ext, "text" if ext in TEXT_EXT or path.name in ("LICENSE", ".gitattributes") else "unknown")
    if size > MAX_FILE_BYTES:
        return {"path": display, "size_bytes": size, "detected_format": "not_scanned", "extension_format": claimed,
                "imports": [], "findings": [finding("HIGH", "file_too_large", "over the scan limit")]}
    data = path.read_bytes()
    kind = sniff(data[:512])
    findings, imports = [], []
    if kind in ("pickle", "pickle_protocol0_candidate"):
        result = scan_pickle_bytes(data, display)
        if kind == "pickle_protocol0_candidate" and any(f["code"] == "pickle_parse_error" for f in result["findings"]):
            kind, result = "text" if claimed == "text" else "unknown_binary", None
        if result is not None:
            kind = "pickle"
            findings += result["findings"]; imports = result["imports"]
    if kind == "zip":
        z, imports = check_zip(data); findings += z
    elif kind == "safetensors":
        findings += check_safetensors(data)
    elif kind == "numpy":
        z, imports = check_numpy(data); findings += z
    elif kind in ("elf_executable", "windows_executable", "macho_executable", "script_shebang"):
        findings.append(finding("CRITICAL" if claimed not in ("unknown", "text") else "HIGH", "executable_content",
                                f"{kind} bytes inside a model repository"))
    elif kind == "gguf":
        findings.append(finding("INFO", "gguf_not_executable", "GGUF stores tensors; not deserialized as code"))
    elif kind == "hdf5":
        findings.append(finding("MEDIUM", "hdf5_not_inspected", "Keras HDF5 can contain Lambda layers; not inspected"))
    elif kind == "unknown_binary":
        if claimed == "onnx":
            findings.append(finding("MEDIUM", "onnx_not_inspected", "ONNX graph not inspected (custom ops possible)"))
        else:
            findings.append(finding("MEDIUM", "unknown_binary", "binary content of an unrecognized type"))
    elif kind == "text" and claimed not in ("text", "unknown"):
        findings.append(finding("HIGH", "format_mismatch", f"extension says {claimed}, content is text"))
    if kind == "text" and ext in CODE_EXT:
        findings.append(finding("MEDIUM", "code_file", "source code; runs only if someone executes or trusts it"))
    if kind == "text" and not findings:
        findings.append(finding("INFO", "text", "text file"))
    if claimed == "safetensors" and kind != "safetensors":
        findings.append(finding("HIGH", "format_mismatch", f".safetensors file actually contains {kind}"))
    worst = max((f["severity"] for f in findings), key=SEVERITY.get, default="INFO")
    return {"path": display, "size_bytes": size, "detected_format": kind, "extension_format": claimed,
            "imports": imports, "max_severity": worst, "findings": findings}


def verdict(files: list[dict]) -> str:
    worst = max((SEVERITY[f["max_severity"]] for f in files), default=0)
    return "UNSAFE" if worst >= SEVERITY["CRITICAL"] else "NEEDS_REVIEW" if worst >= SEVERITY["MEDIUM"] else "SAFE_FOR_TESTED_RISKS"


def scan_directory(root: Path) -> dict:
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        files.append(scan_file(path, path.relative_to(root).as_posix()))
    v = verdict(files)
    weights = {"safetensors", "gguf", "numpy", "pickle", "zip"}
    return {
        "schema_version": 2, "verdict": v, "automatic_approval": False, "file_count": len(files),
        "weights_without_code_risk": [f["path"] for f in files if f["detected_format"] in weights
                                      and SEVERITY[f["max_severity"]] <= SEVERITY["LOW"]],
        "files_by_max_severity": {s: sum(f["max_severity"] == s for f in files) for s in SEVERITY},
        "files": files,
        "tested_risks": [
            "pickle imports that can run code (os, subprocess, builtins.eval/exec, ...)",
            "unknown pickle imports, unresolved STACK_GLOBAL, broken or stacked pickle streams",
            "pickles hidden in zip checkpoints, NumPy object arrays and misnamed files",
            "zip path traversal and decompression ratio",
            "safetensors header, dtype and offset consistency",
            "executable or script bytes",
        ],
        "not_tested": [
            "backdoors or poisoned weights", "Keras Lambda layers, ONNX custom ops, TensorFlow graphs",
            "custom Python code a repo asks you to trust_remote_code", "publisher identity or signatures",
        ],
    }


def render_markdown(report: dict, title: str) -> str:
    label = {"UNSAFE": "UNSAFE: do not load", "NEEDS_REVIEW": "NEEDS REVIEW",
             "SAFE_FOR_TESTED_RISKS": "SAFE FOR THE TESTED RISKS"}[report["verdict"]]
    lines = [f"# Safety report: {title}", "", f"**Verdict: {label}**", "",
             f"{report['file_count']} files scanned without loading or executing them. Automatic approval: no.", "",
             "| File | Detected format | Worst finding | Why |", "| --- | --- | --- | --- |"]
    for f in report["files"]:
        worst = [x for x in f["findings"] if x["severity"] == f["max_severity"]]
        why = "; ".join(sorted({x["code"] for x in worst}))
        lines.append(f"| `{f['path']}` | {f['detected_format']} | {f['max_severity']} | {why} |")
    if report.get("weights_without_code_risk") and report["verdict"] != "SAFE_FOR_TESTED_RISKS":
        lines += ["", "Weight files with no code-execution finding: "
                  + ", ".join(f"`{p}`" for p in report["weights_without_code_risk"][:20])
                  + ". Loading only these (for example safetensors) avoids the flagged files."]
    dangerous = [(f["path"], i) for f in report["files"] for i in f["imports"] if i["classification"] != "SAFE"]
    if dangerous:
        lines += ["", "## Imports that block loading", ""]
        lines += [f"- `{p}` imports `{i['module']}.{i['name']}` ({i['classification']})" for p, i in dangerous[:50]]
    lines += ["", "## Checked", ""] + [f"- {r}" for r in report["tested_risks"]]
    lines += ["", "## Not checked", ""] + [f"- {r}" for r in report["not_tested"]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="model file or directory")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args(argv)
    if args.path.is_dir():
        report = scan_directory(args.path)
    else:
        f = scan_file(args.path)
        report = {"schema_version": 2, "verdict": verdict([f]), "automatic_approval": False, "file_count": 1,
                  "files": [f], "tested_risks": [], "not_tested": []}
    print(render_markdown(report, args.path.name) if args.format == "markdown" else json.dumps(report, indent=2))
    return {"SAFE_FOR_TESTED_RISKS": 0, "NEEDS_REVIEW": 1, "UNSAFE": 3}[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
