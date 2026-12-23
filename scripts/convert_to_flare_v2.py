#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Convert a rank-1..3 NemoChonk residual sidecar (`B.<i>`, `s.<i>`) to Hyperflare `flare-runtime-steering-v2`.

Pure Python standard library (Python 3.10+, zero external dependencies).

Usage:
    python3 scripts/convert_to_flare_v2.py \
        sidecar/abliteration_edit.safetensors \
        steering/nemochonk-steering-v2.safetensors

    python3 scripts/convert_to_flare_v2.py --verify steering/nemochonk-steering-v2.safetensors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

_B_KEY_RE = re.compile(r"\AB\.(\d+)\Z")
_S_KEY_RE = re.compile(r"\As\.(\d+)\Z")
_V2_BASIS_RE = re.compile(r"\Alayers\.(\d+)\.basis\Z")
_V2_STRENGTH_RE = re.compile(r"\Alayers\.(\d+)\.strength\Z")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode_floats(buf: memoryview, dtype: str, start: int, end: int) -> tuple[float, ...]:
    raw = buf[start:end]
    nbytes = end - start
    if dtype == "F32":
        if nbytes % 4 != 0:
            raise ValueError(f"Invalid F32 byte span {nbytes}")
        return struct.unpack(f"<{nbytes // 4}f", raw)
    if dtype == "BF16":
        if nbytes % 2 != 0:
            raise ValueError(f"Invalid BF16 byte span {nbytes}")
        count = nbytes // 2
        u16s = struct.unpack(f"<{count}H", raw)
        f32_bytes = struct.pack(f"<{count}I", *(u << 16 for u in u16s))
        return struct.unpack(f"<{count}f", f32_bytes)
    raise ValueError(f"Unsupported safetensors dtype {dtype!r}; expected 'BF16' or 'F32'")


def _check_orthonormal(rows: list[tuple[float, ...]], label: str) -> None:
    for r1, row1 in enumerate(rows):
        for r2 in range(r1, len(rows)):
            dot = math.fsum(a * b for a, b in zip(row1, rows[r2]))
            target = 1.0 if r1 == r2 else 0.0
            err = abs(dot - target)
            if err >= 2e-3:
                raise ValueError(
                    f"{label}: basis rows not orthonormal (|{dot:.6f} - {target:.1f}| = {err:.6e})"
                )


def convert_sidecar_to_flare_v2(
    src_path: Path,
    dst_path: Path,
    *,
    read_site: str = "post_o_proj",
    expected_hidden_size: int = 3072,
    expected_layer_count: int = 40,
) -> Path:
    if read_site not in ("post_o_proj", "pre_o_proj"):
        raise ValueError(f"Unsupported read_site: {read_site!r}")

    blob = src_path.read_bytes()
    if len(blob) < 8:
        raise ValueError(f"Truncated safetensors file: {src_path}")
    hdr_len = struct.unpack("<Q", blob[:8])[0]
    if 8 + hdr_len > len(blob):
        raise ValueError(f"Corrupt safetensors header length in {src_path}")
    header = json.loads(blob[8 : 8 + hdr_len].decode("utf-8"))
    data_view = memoryview(blob)[8 + hdr_len :]

    b_layers: dict[int, tuple[list[int], tuple[float, ...]]] = {}
    s_layers: dict[int, tuple[list[int], tuple[float, ...]]] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        vals = _decode_floats(data_view, str(meta["dtype"]), int(meta["data_offsets"][0]), int(meta["data_offsets"][1]))
        shape = [int(x) for x in meta["shape"]]
        if (m := _B_KEY_RE.match(key)) is not None:
            b_layers[int(m.group(1))] = (shape, vals)
        elif (m := _S_KEY_RE.match(key)) is not None:
            s_layers[int(m.group(1))] = (shape, vals)
        else:
            raise ValueError(f"Unexpected tensor key in source sidecar: {key!r}")

    if not b_layers or set(b_layers) != set(s_layers):
        raise ValueError(f"Mismatched B/s layer sets: B={sorted(b_layers)}, s={sorted(s_layers)}")

    out_entries: list[tuple[str, list[int], bytes]] = []
    for layer_idx in sorted(b_layers):
        if not (0 <= layer_idx < expected_layer_count):
            raise ValueError(f"Layer {layer_idx} outside [0, {expected_layer_count})")
        b_shape, b_vals = b_layers[layer_idx]
        s_shape, s_vals = s_layers[layer_idx]
        if len(b_shape) != 2:
            raise ValueError(f"B.{layer_idx}: expected 2D tensor, got shape {b_shape}")
        hidden_size, rank = b_shape
        if hidden_size != expected_hidden_size:
            raise ValueError(f"B.{layer_idx}: expected hidden_size={expected_hidden_size}, got {hidden_size}")
        if not (1 <= rank <= 3):
            raise ValueError(f"B.{layer_idx}: rank {rank} exceeds SteeringSidecarV2 max rank 3")
        if s_shape != [rank]:
            raise ValueError(f"s.{layer_idx}: expected shape [{rank}], got {s_shape}")
        if not (all(math.isfinite(v) for v in b_vals) and all(math.isfinite(v) for v in s_vals)):
            raise ValueError(f"Layer {layer_idx} contains non-finite values")
        if any(v < 0.0 or v > 2.0 for v in s_vals):
            raise ValueError(f"s.{layer_idx}: schema v2 requires strengths in [0.0, 2.0], got {list(s_vals)}")

        # Transpose [hidden_size, rank] -> [rank, hidden_size] contiguous F32 rows
        rows = [b_vals[r::rank] for r in range(rank)]
        _check_orthonormal(rows, f"B.{layer_idx}")

        flat_basis = [val for row in rows for val in row]
        out_entries.append((f"layers.{layer_idx}.basis", [rank, hidden_size], struct.pack(f"<{len(flat_basis)}f", *flat_basis)))
        out_entries.append((f"layers.{layer_idx}.strength", [rank], struct.pack(f"<{len(s_vals)}f", *s_vals)))

    out_header: dict[str, object] = {
        "__metadata__": {
            "format": "flare-runtime-steering-v2",
            "read_site": read_site,
            "schema_version": "2",
        }
    }
    payload = bytearray()
    for name, shape, raw_bytes in out_entries:
        start = len(payload)
        payload.extend(raw_bytes)
        out_header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(payload)]}

    hdr_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(payload)
    return dst_path


def verify_flare_v2(path: Path, *, expected_hidden_size: int = 3072, expected_layer_count: int = 40) -> tuple[int, str]:
    blob = path.read_bytes()
    hdr_len = struct.unpack("<Q", blob[:8])[0]
    header = json.loads(blob[8 : 8 + hdr_len].decode("utf-8"))
    meta = header.get("__metadata__") or {}
    if meta.get("format") != "flare-runtime-steering-v2" or meta.get("schema_version") != "2":
        raise ValueError(f"Unexpected __metadata__: {meta!r}")
    data_view = memoryview(blob)[8 + hdr_len :]
    basis_layers: dict[int, tuple[list[int], tuple[float, ...]]] = {}
    strength_layers: dict[int, tuple[list[int], tuple[float, ...]]] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        vals = _decode_floats(data_view, str(info["dtype"]), int(info["data_offsets"][0]), int(info["data_offsets"][1]))
        shape = [int(x) for x in info["shape"]]
        if (m := _V2_BASIS_RE.match(key)) is not None:
            basis_layers[int(m.group(1))] = (shape, vals)
        elif (m := _V2_STRENGTH_RE.match(key)) is not None:
            strength_layers[int(m.group(1))] = (shape, vals)
        else:
            raise ValueError(f"Unexpected v2 key: {key!r}")
    if not basis_layers or set(basis_layers) != set(strength_layers):
        raise ValueError("Mismatched basis/strength layer sets")
    for layer_idx in sorted(basis_layers):
        if not (0 <= layer_idx < expected_layer_count):
            raise ValueError(f"Layer {layer_idx} outside [0, {expected_layer_count})")
        b_shape, b_vals = basis_layers[layer_idx]
        s_shape, s_vals = strength_layers[layer_idx]
        rank, hidden = b_shape
        if hidden != expected_hidden_size or not (1 <= rank <= 3) or s_shape != [rank]:
            raise ValueError(f"Invalid shapes at layer {layer_idx}: basis={b_shape}, strength={s_shape}")
        if any(not math.isfinite(v) or v < 0.0 or v > 2.0 for v in s_vals):
            raise ValueError(f"Invalid strength at layer {layer_idx}: {s_vals}")
        rows = [b_vals[r * hidden : (r + 1) * hidden] for r in range(rank)]
        _check_orthonormal(rows, f"layers.{layer_idx}.basis")
    return len(basis_layers), sha256_file(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert or verify NemoChonk flare-runtime-steering-v2 sidecars.")
    ap.add_argument("--verify", action="store_true", help="Verify an existing flare-runtime-steering-v2 safetensors file.")
    ap.add_argument("--read-site", default="post_o_proj", choices=("post_o_proj", "pre_o_proj"))
    ap.add_argument("paths", nargs="+", type=Path)
    args = ap.parse_args(argv)

    if args.verify:
        if len(args.paths) != 1:
            ap.error("--verify takes exactly one path")
        layers, digest = verify_flare_v2(args.paths[0])
        print(f"OK {args.paths[0]} ({layers} layers, sha256={digest})")
        return 0

    if len(args.paths) != 2:
        ap.error("expected <src_abliteration_edit.safetensors> <dst_steering_v2.safetensors>")
    src, dst = args.paths
    convert_sidecar_to_flare_v2(src, dst, read_site=args.read_site)
    layers, digest = verify_flare_v2(dst)
    print(f"Wrote {dst} ({layers} layers, {dst.stat().st_size} B, sha256={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
