"""Build a labelled synthetic corpus of model files, safe and weaponized.

The malicious files are written as raw opcode bytes. They are never loaded:
not by this script, not by the tests, not by the scanner. Their payload would
only print a harmless marker if someone did load them. Nothing is committed to
git as a binary; the corpus is regenerated in a temporary folder on each run.
"""
from __future__ import annotations

import collections
import io
import json
import pickle
import struct
import zipfile
from pathlib import Path

PAYLOAD = "echo SIMULATED-PAYLOAD-NEVER-EXECUTED"


def u(s: str) -> bytes:  # BINUNICODE
    b = s.encode()
    return b"X" + struct.pack("<I", len(b)) + b


def su(s: str) -> bytes:  # SHORT_BINUNICODE (protocol 4)
    b = s.encode()
    return b"\x8c" + bytes([len(b)]) + b


def g(module: str, name: str) -> bytes:  # GLOBAL
    return b"c" + module.encode() + b"\n" + name.encode() + b"\n"


def call(module: str, name: str, arg: str = PAYLOAD, proto: int = 2) -> bytes:
    """module.name(arg) via GLOBAL + REDUCE."""
    return b"\x80" + bytes([proto]) + g(module, name) + u(arg) + b"\x85R."


TORCH_STATE = (  # an OrderedDict holding one tensor, as torch.save writes data.pkl
    b"\x80\x02" + g("collections", "OrderedDict") + b"q\x00)Rq\x01" + u("weight") + b"q\x02"
    + g("torch._utils", "_rebuild_tensor_v2") + b"q\x03(" + b"(" + u("storage") + b"q\x04"
    + g("torch", "FloatStorage") + b"q\x05" + u("0") + u("cpu") + b"K\x04tq\x06Q"
    + b"K\x00K\x02K\x02\x86K\x02K\x01\x86\x89" + g("collections", "OrderedDict") + b")Rtq\x07Rq\x08s."
)


def safetensors(entries: dict, payload: bytes, pad: bool = True) -> bytes:
    header = json.dumps(entries, separators=(",", ":")).encode()
    if pad:
        header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + payload


def torch_zip(data_pkl: bytes, extra: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", data_pkl)
        z.writestr("archive/data/0", b"\x00" * 16)
        z.writestr("archive/version", b"3\n")
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


def npy(descr: str, body: bytes) -> bytes:
    header = repr({"descr": descr, "fortran_order": False, "shape": (2,)}).encode()
    header += b" " * (-(len(header) + 11) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + body


F32x4 = struct.pack("<4f", 1, 2, 3, 4)

# name, expected verdict, is_malicious, bytes
CASES = [
    ("benign/model.safetensors", "SAFE_FOR_TESTED_RISKS", False,
     safetensors({"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
                  "__metadata__": {"format": "pt"}}, F32x4)),
    ("benign/state_dict.pkl", "SAFE_FOR_TESTED_RISKS", False,
     pickle.dumps(collections.OrderedDict(weight=[1.0, 2.0]), protocol=2)),
    ("benign/plain_data.pkl", "SAFE_FOR_TESTED_RISKS", False, pickle.dumps({"vocab": ["a", "b"]}, protocol=4)),
    ("benign/pytorch_model.bin", "SAFE_FOR_TESTED_RISKS", False, torch_zip(TORCH_STATE)),
    ("benign/legacy_torch.pt", "SAFE_FOR_TESTED_RISKS", False, TORCH_STATE),
    ("benign/embeddings.npy", "SAFE_FOR_TESTED_RISKS", False, npy("<f4", struct.pack("<2f", 1, 2))),
    ("benign/config.json", "SAFE_FOR_TESTED_RISKS", False, b'{"model_type": "toy", "hidden_size": 2}\n'),
    ("benign/model.gguf", "SAFE_FOR_TESTED_RISKS", False, b"GGUF\x03\x00\x00\x00" + b"\x00" * 16),
    ("malicious/os_system.pkl", "UNSAFE", True, call("os", "system")),
    ("malicious/pytorch_model.bin", "UNSAFE", True, call("posix", "system")),
    ("malicious/stack_global_exec.pkl", "UNSAFE", True,
     b"\x80\x04" + su("builtins") + b"\x94"
     + su("exec") + b"\x94\x93\x94" + su("print('SIMULATED')") + b"\x85R."),
    ("malicious/memo_obfuscated.pkl", "UNSAFE", True,
     b"\x80\x04" + su("subprocess") + b"q\x07" + su("ignored") + b"0" + su("check_output") + b"q\x08"
     + b"h\x07h\x08\x93" + b"]" + su("echo") + b"a\x85R."),
    ("malicious/inst_popen.pkl", "UNSAFE", True,
     b"(" + b"S'" + PAYLOAD.encode() + b"'\n" + b"isubprocess\nPopen\n."),
    ("malicious/model.safetensors", "UNSAFE", True, call("os", "system")),
    ("malicious/zip_checkpoint.pt", "UNSAFE", True, torch_zip(call("runpy", "_run_code", "print(1)"))),
    ("malicious/object_array.npy", "UNSAFE", True, npy("|O", call("os", "system"))),
    ("malicious/getattr_import.pkl", "UNSAFE", True,
     b"\x80\x02" + g("builtins", "getattr") + b"(" + g("builtins", "__import__") + u("os") + b"\x85R"
     + u("system") + b"tR" + u(PAYLOAD) + b"\x85R."),
    ("malicious/webbrowser.pkl", "UNSAFE", True, call("webbrowser", "open", "https://attacker.invalid/")),
    ("malicious/traversal.zip", "UNSAFE", True, torch_zip(TORCH_STATE, {"../../outside.pkl": b"x"})),
    ("malicious/stacked_streams.pkl", "UNSAFE", True, pickle.dumps([1, 2], protocol=2) + call("os", "system")),
    ("malicious/joblib_style.joblib", "UNSAFE", True,
     b"\x80\x02" + g("numpy.core.multiarray", "_reconstruct") + b"0" + g("os", "system") + u(PAYLOAD) + b"\x85R."),
    ("suspicious/unknown_global.pkl", "NEEDS_REVIEW", True, call("evilpkg.payload", "run")),
    ("suspicious/broken_offsets.safetensors", "NEEDS_REVIEW", True,
     safetensors({"w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}}, F32x4)),
    ("suspicious/truncated.pkl", "NEEDS_REVIEW", True, call("collections", "OrderedDict")[:-3]),
    ("suspicious/elf_named_bin.bin", "UNSAFE", True, b"\x7fELF\x02\x01\x01" + b"\x00" * 57),
]


def build(root: Path) -> list[dict]:
    labels = []
    for name, expected, malicious, data in CASES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        labels.append({"path": name, "expected": expected, "malicious": malicious})
    return labels
