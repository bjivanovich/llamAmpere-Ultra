#!/usr/bin/env python3
"""Windows-native ATX-AI+ GGUF encoder driver for Qwen4-35B-A3B (qwen4exp) and MoE/dense models.

Reads a BF16/F16/F32/Q8_0 source GGUF and an optional llama-imatrix GGUF file, invokes
ai4-v3-encode.exe on CUDA (or CPU) to encode selected tensors across the sm_86 AI+ format
ladder (default recipe for Qwen4-35B-A3B: AIT4_U for 3-D MoE experts, AI65NL for output.weight,
all dense attention/GDN/shared-expert/HC/indexer/embedding weights preserved as-is), optionally
omits per_layer_token_embd.weight so an external BF16 PLE table can be mounted via
LLAMA_PLE_GGUF, emits mandatory AIT v2 GGUF metadata, and verifies every encoded slab via
ggml-base.dll before atomic rename.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


TYPE_ID: Dict[str, int] = {
    "F32":          0,
    "F16":          1,
    "Q8_0":         8,
    "Q6_K":         14,
    "BF16":         30,
    "AIT5_U":       114,
    "AIT2_U":       115,
    "AIT3_U":       116,
    "AIT4_U":       117,
    "AIT2_U2":      122,
    "AIT3_U2":      123,
    "AIT4_U2":      124,
    "AIT2_U2_512":  128,
    "AIT3_U2_512":  129,
    "AIT4_U2_512":  130,
    "AI65NL":       131,
    "AIF25_V3":     155,
    "AIF25_V3_128": 156,
}
TYPE_ID_TO_NAME: Dict[int, str] = {v: k for k, v in TYPE_ID.items()}

V3_CLI_FMT: Dict[str, str] = {
    "AIT2_U":       "ait2_u",
    "AIT3_U":       "ait3_u",
    "AIT4_U":       "ait4_u",
    "AIT5_U":       "ait5_u",
    "AIT2_U2":      "ait2_u2",
    "AIT2_U2_512":  "ait2_u2_512",
    "AIT3_U2":      "ait3_u2",
    "AIT3_U2_512":  "ait3_u2_512",
    "AIT4_U2":      "ait4_u2",
    "AIT4_U2_512":  "ait4_u2_512",
    "AIF25_V3":     "aif25_v3",
    "AIF25_V3_128": "aif25_v3_128",
    "AI65NL":       "ai65nl",
    "Q8_0":         "q8_0",
    "Q6_K":         "q6_k",
}

SLAB16_TYPES: Set[int] = {114, 115, 116, 117, 122, 123, 124, 128, 129, 130, 131, 155, 156}
U2_TYPES: Set[int] = {122, 123, 124, 128, 129, 130}

FMT_K_DIV: Dict[str, int] = {
    "AIT2_U":       128,
    "AIT3_U":       128,
    "AIT4_U":       128,
    "AIT5_U":       128,
    "AIT2_U2":      640,
    "AIT3_U2":      640,
    "AIT4_U2":      640,
    "AIT2_U2_512":  512,
    "AIT3_U2_512":  512,
    "AIT4_U2_512":  512,
    "AIF25_V3":     256,
    "AIF25_V3_128": 128,
    "AI65NL":       128,
    "Q8_0":         32,
    "Q6_K":         256,
}

# Format-2 AIT tier multipliers (ggml/src/ggml-ait.h, src/llama-ait-format.h)
AIT_FORMAT_VERSION: int = 2
AIT_MUL_FOR_TYPE: Dict[int, int] = {
    114: 0xAA73876B,  # AIT5_U
    115: 0xC3CCD12D,  # AIT2_U
    116: 0x87D8D12D,  # AIT3_U
    117: 0xAA73876B,  # AIT4_U
}

MIN_COS_FLOOR: Dict[str, float] = {
    "Q8_0":         0.9990,
    "AI65NL":       0.9970,
    "Q6_K":         0.9950,
    "AIT5_U":       0.9900,
    "AIT4_U":       0.9750,
    "AIT3_U":       0.9500,
    "AIF25_V3":     0.9350,
    "AIF25_V3_128": 0.9350,
    "AIT2_U":       0.9100,
}

GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_gguf_val(f, vtype: int) -> None:
    if vtype in GGUF_SCALAR_SIZES:
        f.seek(GGUF_SCALAR_SIZES[vtype], 1)
    elif vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in GGUF_SCALAR_SIZES:
            f.seek(GGUF_SCALAR_SIZES[et] * cnt, 1)
        else:
            for _ in range(cnt):
                _skip_gguf_val(f, et)
    else:
        raise ValueError(f"Unsupported GGUF KV value type {vtype}")


def pack_gguf_kv_u32(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, int(val) & 0xFFFFFFFF)


def read_gguf_header(path: str) -> dict:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path} (magic={magic!r})")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        align = 32
        arch = ""
        kv_entries: List[Tuple[str, bytes]] = []
        for _ in range(n_kv):
            entry_start = f.tell()
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8")
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 4:
                align = struct.unpack("<I", f.read(4))[0]
            elif key == "general.architecture" and vtype == 8:
                slen = struct.unpack("<Q", f.read(8))[0]
                arch = f.read(slen).decode("utf-8")
            else:
                _skip_gguf_val(f, vtype)
            entry_end = f.tell()
            f.seek(entry_start)
            kv_entries.append((key, f.read(entry_end - entry_start)))

        tensors = []
        for _ in range(n_tensors):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype, off))

        pos = f.tell()
        data_start = (pos + align - 1) // align * align
        file_size = os.path.getsize(path)

    by_off = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    spans = {}
    for idx_i, i in enumerate(by_off):
        off0 = tensors[i][3]
        off1 = tensors[by_off[idx_i + 1]][3] if idx_i + 1 < len(by_off) else (file_size - data_start)
        spans[tensors[i][0]] = off1 - off0

    return {
        "path": path,
        "ver": ver,
        "nkv": n_kv,
        "align": align,
        "arch": arch,
        "kv_entries": kv_entries,
        "tensors": tensors,
        "data_start": data_start,
        "spans": spans,
    }


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def dequant_q8_0_rows(raw_u8: np.ndarray, n_rows: int, K: int) -> np.ndarray:
    """Vectorized exact Q8_0 -> F32 dequantizer (34 bytes per 32-element block: fp16 d + int8[32] qs)."""
    if K % 32 != 0:
        raise ValueError(f"Q8_0 requires K % 32 == 0, got K={K}")
    nb = K // 32
    blocks = raw_u8.reshape(n_rows, nb, 34)
    # float16 scale (first 2 bytes of each 34-byte block)
    d = np.ascontiguousarray(blocks[:, :, :2]).view(np.float16).astype(np.float32)
    qs = blocks[:, :, 2:].view(np.int8).astype(np.float32)
    return (d * qs).reshape(n_rows, K)


def read_tensor_rows_f32(
    f,
    data_start: int,
    off: int,
    ttype: int,
    K: int,
    row0: int,
    n_rows: int,
) -> np.ndarray:
    """Stream [row0 : row0 + n_rows] rows of a GGUF tensor directly into contiguous float32 [n_rows, K]."""
    if ttype == 0:  # F32
        row_bytes = K * 4
        f.seek(data_start + off + row0 * row_bytes)
        arr = np.fromfile(f, dtype=np.float32, count=n_rows * K)
        return arr.reshape(n_rows, K)
    if ttype == 1:  # F16
        row_bytes = K * 2
        f.seek(data_start + off + row0 * row_bytes)
        arr = np.fromfile(f, dtype=np.float16, count=n_rows * K)
        return np.ascontiguousarray(arr, dtype=np.float32).reshape(n_rows, K)
    if ttype == 30:  # BF16
        row_bytes = K * 2
        f.seek(data_start + off + row0 * row_bytes)
        arr = np.fromfile(f, dtype=np.uint16, count=n_rows * K)
        return bf16_u16_to_f32(arr).reshape(n_rows, K)
    if ttype == 8:  # Q8_0
        row_bytes = (K // 32) * 34
        f.seek(data_start + off + row0 * row_bytes)
        raw = np.fromfile(f, dtype=np.uint8, count=n_rows * row_bytes)
        return dequant_q8_0_rows(raw, n_rows, K)
    raise ValueError(f"Unsupported source tensor dtype {ttype} (expected F32/F16/BF16/Q8_0)")


def setup_ggml_lib(dll_path: str) -> ctypes.CDLL:
    dll_abs = os.path.abspath(dll_path)
    dll_dir = os.path.dirname(dll_abs)
    if hasattr(os, "add_dll_directory") and os.path.isdir(dll_dir):
        os.add_dll_directory(dll_dir)
    lib = ctypes.CDLL(dll_abs)
    lib.ggml_ai4_slab_nbytes.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_ai4_slab_nbytes.restype = ctypes.c_size_t
    lib.ggml_ai4_dequantize_slab.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)
    ]
    lib.ggml_ai4_dequantize_slab.restype = ctypes.c_bool
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_row_size.restype = ctypes.c_size_t
    return lib


def tensor_nbytes_exact(lib: ctypes.CDLL, ttype: int, dims: List[int]) -> int:
    K = int(dims[0])
    M_total = 1
    for d in dims[1:]:
        M_total *= int(d)
    if ttype in SLAB16_TYPES:
        if M_total % 16 != 0:
            raise ValueError(f"Slab16 tensor has M={M_total} % 16 != 0")
        sb = int(lib.ggml_ai4_slab_nbytes(ttype, K))
        if sb <= 0:
            raise ValueError(f"ggml_ai4_slab_nbytes returned 0 for type={ttype} K={K}")
        return (M_total // 16) * sb
    rs = int(lib.ggml_row_size(ttype, K))
    if rs <= 0:
        raise ValueError(f"ggml_row_size returned 0 for type={ttype} K={K}")
    return int(M_total * rs)


def load_imatrix_gguf(imatrix_path: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load llama-imatrix GGUF into map: base_tensor_name -> (in_sum2[nmat, K] f64, counts[nmat] f64)."""
    hdr = read_gguf_header(imatrix_path)
    tmap = {name: (dims, tt, off) for name, dims, tt, off in hdr["tensors"]}
    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with open(imatrix_path, "rb") as f:
        for name, (dims, tt, off) in tmap.items():
            if not name.endswith(".in_sum2"):
                continue
            base = name[: -len(".in_sum2")]
            if tt != 0:
                raise ValueError(f"Unexpected imatrix dtype {tt} on {name} (expected F32)")
            K = int(dims[0])
            nmat = int(dims[1]) if len(dims) >= 2 else 1
            f.seek(hdr["data_start"] + off)
            s2 = np.fromfile(f, dtype=np.float32, count=nmat * K).reshape(nmat, K).astype(np.float64)

            cname = base + ".counts"
            if cname in tmap:
                cdims, ctt, coff = tmap[cname]
                if ctt != 0:
                    raise ValueError(f"Unexpected counts dtype {ctt} on {cname}")
                cn = 1
                for d in cdims:
                    cn *= int(d)
                f.seek(hdr["data_start"] + coff)
                cnt = np.fromfile(f, dtype=np.float32, count=cn).astype(np.float64)
                if cnt.size == 1 and nmat > 1:
                    cnt = np.full(nmat, float(cnt[0]), dtype=np.float64)
            else:
                cnt = np.ones(nmat, dtype=np.float64)
            result[base] = (s2, cnt)
    return result


def resolve_imatrix_for_tensor(
    name: str,
    imatrix: Dict[str, Tuple[np.ndarray, np.ndarray]],
    K: int,
    n_experts: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Resolve imatrix (in_sum2[nmat, K], counts[nmat]) for a GGUF tensor name."""
    candidates = [name]
    # Handle merged/unmerged MoE naming differences if present
    if ".ffn_gate_exps." in name:
        candidates.append(name.replace(".ffn_gate_exps.", ".ffn_up_exps."))
        candidates.append(name.replace(".ffn_gate_exps.", ".ffn_gate_up_exps."))
    elif ".ffn_up_exps." in name:
        candidates.append(name.replace(".ffn_up_exps.", ".ffn_gate_exps."))
        candidates.append(name.replace(".ffn_up_exps.", ".ffn_gate_up_exps."))
    elif ".ffn_gate_up_exps." in name:
        candidates.append(name.replace(".ffn_gate_up_exps.", ".ffn_up_exps."))
        candidates.append(name.replace(".ffn_gate_up_exps.", ".ffn_gate_exps."))

    for cand in candidates:
        if cand in imatrix:
            s2, cnt = imatrix[cand]
            if s2.shape[1] == K:
                return s2, cnt
    return None


def compute_pooled_diag(s2: np.ndarray, cnt: np.ndarray) -> Optional[np.ndarray]:
    total_c = float(np.sum(np.maximum(cnt, 0.0)))
    if total_c <= 0.0:
        return None
    diag = np.sum(s2, axis=0) / total_c
    if not np.isfinite(diag).all() or float(np.max(diag)) <= 0.0:
        return None
    return np.maximum(diag, 1e-12).astype(np.float64)


def compute_shrunk_expert_diag(
    s2: np.ndarray,
    cnt: np.ndarray,
    expert_idx: int,
    pooled: Optional[np.ndarray],
    shrink_tau: float,
) -> Optional[np.ndarray]:
    """Empirical-Bayes shrinkage of per-expert diagonal toward layer-pooled diagonal."""
    if expert_idx >= s2.shape[0]:
        return pooled
    c_e = float(cnt[expert_idx])
    if c_e <= 0.0 or not np.isfinite(s2[expert_idx]).all() or float(np.max(s2[expert_idx])) <= 0.0:
        return pooled
    d_e = s2[expert_idx] / c_e
    if pooled is not None and shrink_tau > 0.0:
        w = c_e / (c_e + shrink_tau)
        d = w * d_e + (1.0 - w) * pooled
    else:
        d = d_e
    if not np.isfinite(d).all() or float(np.max(d)) <= 0.0:
        return pooled
    return np.maximum(d, 1e-12).astype(np.float64)


def build_default_recipe(
    src_hdr: dict,
    expert_fmt: str,
    output_fmt: str,
    encode_shexp: bool,
    drop_ple: bool,
) -> Tuple[Dict[str, str], Set[str]]:
    """Build ATX-AI+ recipe for Qwen4-35B-A3B (qwen4exp) or compatible MoE GGUF."""
    recipe: Dict[str, str] = {}
    dropped: Set[str] = set()
    for name, dims, ttype, _ in src_hdr["tensors"]:
        if drop_ple and name == "per_layer_token_embd.weight":
            dropped.add(name)
            continue
        if len(dims) == 3 and re.search(r"\.ffn_(gate|up|down|gate_up)_exps\.weight$", name):
            recipe[name] = expert_fmt
        elif name == "output.weight" and output_fmt != "KEEP":
            recipe[name] = output_fmt
        elif encode_shexp and re.search(r"\.ffn_(gate|up|down)_shexp\.weight$", name):
            recipe[name] = expert_fmt
    return recipe, dropped


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_cli_summary(stdout_text: str, default_htag: str = "unwt") -> Tuple[str, float]:
    htag = default_htag
    damp = 0.0
    m = re.search(r"\b(fullH|diagH|unwt)\b", stdout_text)
    if m:
        htag = m.group(1)
    md = re.search(r"damp=([0-9.]+)", stdout_text)
    if md:
        damp = float(md.group(1))
    return htag, damp


def wait_for_part_range(state_path: str, byte_start: int, byte_end_inclusive: int, label: str) -> None:
    """Block until all chunks covering [byte_start, byte_end_inclusive] are marked done in .part.json."""
    if not state_path:
        return
    waited = False
    while True:
        try:
            st = json.loads(Path(state_path).read_text(encoding="utf-8"))
            cs = int(st["chunk_size"])
            done = set(st["done"])
            c0 = byte_start // cs
            c1 = byte_end_inclusive // cs
            if all(c in done for c in range(c0, c1 + 1)):
                if waited:
                    print(f"  [wait] Ready: {label} (chunks {c0}..{c1})", flush=True)
                return
            if not waited:
                print(f"  [wait] Waiting for download of {label} (chunks {c0}..{c1}) ...", flush=True)
                waited = True
        except Exception:
            pass
        time.sleep(2.0)


def wait_for_part_complete(state_path: str, src_hdr: dict, dropped: Set[str]) -> None:
    """Block until every non-dropped tensor's chunks are complete in .part.json."""
    if not state_path:
        return
    ds = src_hdr["data_start"]
    for name, _, _, src_off in src_hdr["tensors"]:
        if name in dropped:
            continue
        sp = src_hdr["spans"][name]
        if sp > 0:
            wait_for_part_range(state_path, ds + src_off, ds + src_off + sp - 1, name)


def verify_encoded_gguf(
    out_gguf: str,
    src_hdr: dict,
    lib: ctypes.CDLL,
    recipe: Dict[str, str],
    workers: int,
) -> None:
    """Verify every encoded slab via ggml_ai4_dequantize_slab against the source tensor."""
    out_hdr = read_gguf_header(out_gguf)
    src_map = {n: (d, t, o) for n, d, t, o in src_hdr["tensors"]}
    align = out_hdr["align"]
    t0 = time.time()
    n_slabs_total = 0
    n_rows_total = 0
    stats_by_fmt: Dict[str, List[float]] = {}

    def verify_slab_range(
        tt: int,
        K: int,
        sb: int,
        raw_bytes: bytes,
        W_ref: np.ndarray,
        g0: int,
        g1: int,
        floor: float,
        name: str,
        fmt: str,
    ) -> Tuple[float, float]:
        out_slab = np.empty((16, K), dtype=np.float32)
        out_ptr = out_slab.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
        base_ptr = int(raw_u8.ctypes.data)
        min_slab_cos = 1.0
        max_rmse = 0.0
        for g in range(g0, g1):
            ok = lib.ggml_ai4_dequantize_slab(tt, ctypes.c_void_p(base_ptr + g * sb), K, 0, out_ptr)
            if not ok:
                raise AssertionError(f"ggml_ai4_dequantize_slab failed on {name} slab {g}")
            if not np.isfinite(out_slab).all():
                raise AssertionError(f"NaN/Inf in {name} slab {g}")
            ref = W_ref[g * 16 : (g + 1) * 16]
            n_ref = float(np.linalg.norm(ref)) + 1e-12
            n_out = float(np.linalg.norm(out_slab)) + 1e-12
            cos = float(np.sum(out_slab * ref) / (n_ref * n_out))
            rmse = float(np.linalg.norm(out_slab - ref) / n_ref)
            if n_ref >= 1e-6 and cos < floor:
                raise AssertionError(
                    f"CORRUPTED SLAB {name} ({fmt}) slab={g}: cos={cos:.5f} < floor={floor:.4f}"
                )
            if cos < min_slab_cos:
                min_slab_cos = cos
            if rmse > max_rmse:
                max_rmse = rmse
        return min_slab_cos, max_rmse

    with open(src_hdr["path"], "rb") as fsrc, open(out_gguf, "rb") as fout, \
         concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for name, dims, tt, off in out_hdr["tensors"]:
            if off % align != 0:
                raise AssertionError(f"Unaligned tensor {name}: off={off}")
            if name not in recipe:
                continue
            fmt = recipe[name]
            s_dims, s_tt, s_off = src_map[name]
            if dims != s_dims:
                raise AssertionError(f"Shape mismatch on {name}: {dims} vs {s_dims}")
            K = int(dims[0])
            M_total = 1
            for d in dims[1:]:
                M_total *= int(d)
            exp_nb = tensor_nbytes_exact(lib, tt, dims)
            if out_hdr["spans"][name] < exp_nb:
                raise AssertionError(f"Truncated tensor {name}: {out_hdr['spans'][name]} < {exp_nb}")
            sb = int(lib.ggml_ai4_slab_nbytes(tt, K))
            floor = MIN_COS_FLOOR.get(fmt, 0.93)

            # Verify in 65536-row chunks so peak RAM stays modest even for 524K-row expert tensors
            chunk_rows = 65536
            tensor_min_cos = 1.0
            for row0 in range(0, M_total, chunk_rows):
                m_cur = min(chunk_rows, M_total - row0)
                n_slabs = m_cur // 16
                W_ref = read_tensor_rows_f32(fsrc, src_hdr["data_start"], s_off, s_tt, K, row0, m_cur)
                fout.seek(out_hdr["data_start"] + off + (row0 // 16) * sb)
                raw = fout.read(n_slabs * sb)
                if len(raw) != n_slabs * sb:
                    raise AssertionError(f"Short read on {name} at row0={row0}")
                step = max(16, (n_slabs + workers - 1) // max(1, workers))
                futs = [
                    pool.submit(verify_slab_range, tt, K, sb, raw, W_ref, g0, min(n_slabs, g0 + step), floor, name, fmt)
                    for g0 in range(0, n_slabs, step)
                ]
                for fut in futs:
                    c_min, _ = fut.result()
                    if c_min < tensor_min_cos:
                        tensor_min_cos = c_min
                n_slabs_total += n_slabs
                n_rows_total += m_cur
            stats_by_fmt.setdefault(fmt, []).append(tensor_min_cos)

    dt = time.time() - t0
    print(f"[verify] PASS: {len(recipe)} tensors, {n_slabs_total:,} slabs ({n_rows_total:,} rows) verified in {dt:.1f}s")
    for fmt, mins in sorted(stats_by_fmt.items()):
        print(f"  {fmt:12s}: tensors={len(mins):4d}  worst_slab_cos={min(mins):.5f}  median_min_cos={float(np.median(mins)):.5f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Windows-native ATX-AI+ encoder for Qwen4-35B-A3B")
    ap.add_argument("--src-gguf", required=True, help="Source GGUF (Q8_0, BF16, F16, or F32)")
    ap.add_argument("--out-gguf", required=True, help="Output ATX-AI+ GGUF path")
    ap.add_argument("--imatrix", default="", help="Optional llama-imatrix GGUF file (e.g. imatrix_unsloth.gguf_file)")
    repo = Path(__file__).resolve().parents[1]
    build_bin = repo / "build-sm86-v094" / "bin"
    if not build_bin.is_dir():
        build_bin = repo.parent / "build-sm86-v094" / "bin"
    if (build_bin / "Release" / "ai4-v3-encode.exe").is_file():
        build_bin /= "Release"
    ap.add_argument("--enc-bin", default=str(build_bin / "ai4-v3-encode.exe"), help="Path to ai4-v3-encode.exe")
    ap.add_argument("--ggml-dll", default=None, help="Path to ggml-base.dll (defaults to beside the encoder)")
    ap.add_argument("--work-dir", default="", help="Resumable shard work dir (default: <out-gguf>.work)")
    ap.add_argument("--expert-fmt", default="AIT4_U", choices=["AIT4_U", "AIT3_U", "AIT2_U", "AIF25_V3", "AIF25_V3_128"],
                    help="Target format for 3-D MoE expert tensors (default: AIT4_U)")
    ap.add_argument("--output-fmt", default="AI65NL", choices=["AI65NL", "Q8_0", "Q6_K", "KEEP"],
                    help="Target format for output.weight (default: AI65NL)")
    ap.add_argument("--encode-shexp", action="store_true", help="Also encode shared experts (default: keep Q8_0/BF16)")
    ap.add_argument("--keep-ple", action="store_true", help="Keep per_layer_token_embd.weight in output (default: drop for external LLAMA_PLE_GGUF)")
    ap.add_argument("--per-expert-imatrix", action="store_true",
                    help="Use per-expert imatrix diagonal when available (slower subprocess count; default uses pooled layer diag)")
    ap.add_argument("--expert-shrink-tau", type=float, default=4096.0,
                    help="Empirical-Bayes shrinkage tau toward layer-pooled diag when --per-expert-imatrix is active")
    ap.add_argument("--chunk-rows", type=int, default=32768, help="Max rows per ai4-v3-encode call when pooled (multiple of 16)")
    ap.add_argument("--ldlq-mode", default="blk128", choices=["auto", "blk128", "blk8", "auto_blk8", "mm"])
    ap.add_argument("--mm-iters", type=int, default=0)
    ap.add_argument("--refine-passes", type=int, default=1)
    ap.add_argument("--damp", type=float, default=0.05)
    ap.add_argument("--cos-guard", type=float, default=0.95)
    ap.add_argument("--min-cos", type=float, default=0.92)
    ap.add_argument("--cpu-only", action="store_true", help="Pass --cpu-only to ai4-v3-encode.exe")
    ap.add_argument("--verify-workers", type=int, default=8)
    ap.add_argument("--skip-verify", action="store_true", help="Skip post-assembly slab dequant check")
    ap.add_argument("--clean-work", action="store_true", help="Remove shard cache directory after successful verified write")
    ap.add_argument("--wait-part-state", default="", help="Optional .part.json state file to stream-encode while downloading")
    ap.add_argument("--dry-run", action="store_true", help="Print recipe, imatrix coverage, and projected output size only")
    args = ap.parse_args()

    if args.chunk_rows <= 0 or args.chunk_rows % 16 != 0:
        raise SystemExit("--chunk-rows must be positive and divisible by 16")

    enc_bin = os.path.abspath(args.enc_bin)
    ggml_dll = os.path.abspath(args.ggml_dll or Path(enc_bin).with_name("ggml-base.dll"))
    if not os.path.isfile(enc_bin):
        raise SystemExit(f"Encoder binary not found: {enc_bin}")
    if not os.path.isfile(ggml_dll):
        raise SystemExit(f"ggml-base.dll not found: {ggml_dll}")

    lib = setup_ggml_lib(ggml_dll)
    src_hdr = read_gguf_header(args.src_gguf)
    drop_ple = not args.keep_ple
    recipe, dropped = build_default_recipe(src_hdr, args.expert_fmt, args.output_fmt, args.encode_shexp, drop_ple)

    imatrix: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if args.imatrix:
        print(f"[encode_qwen4] Loading imatrix: {args.imatrix}", flush=True)
        imatrix = load_imatrix_gguf(args.imatrix)
        print(f"[encode_qwen4] Loaded {len(imatrix)} imatrix tensor entries", flush=True)

    # Preflight validation + projected size
    align = src_hdr["align"]
    cur_off = 0
    im_hits = 0
    im_misses = 0
    im_per_exp_avail = 0
    fmt_counts: Dict[str, int] = {}

    for name, dims, ttype, _ in src_hdr["tensors"]:
        if name in dropped:
            continue
        if name in recipe:
            fmt = recipe[name]
            dst_tt = TYPE_ID[fmt]
            K = int(dims[0])
            M_total = 1
            for d in dims[1:]:
                M_total *= int(d)
            if len(dims) >= 3 and dst_tt in U2_TYPES:
                raise SystemExit(f"Format {fmt} is not supported on 3-D MoE tensor {name}")
            if K % FMT_K_DIV[fmt] != 0:
                raise SystemExit(f"Geometry error on {name}: K={K} not divisible by {FMT_K_DIV[fmt]} for {fmt}")
            if dst_tt in SLAB16_TYPES and M_total % 16 != 0:
                raise SystemExit(f"Geometry error on {name}: M={M_total} not divisible by 16 for {fmt}")
            if ttype not in (0, 1, 8, 30):
                raise SystemExit(f"Unsupported source dtype {ttype} on {name} (expected F32/F16/Q8_0/BF16)")
            nb = tensor_nbytes_exact(lib, dst_tt, dims)
            fmt_counts[fmt] = fmt_counts.get(fmt, 0) + 1
            n_exp = int(dims[2]) if len(dims) >= 3 else 1
            im_entry = resolve_imatrix_for_tensor(name, imatrix, K, n_exp) if imatrix else None
            if im_entry is not None:
                im_hits += 1
                if n_exp > 1 and im_entry[0].shape[0] == n_exp:
                    im_per_exp_avail += 1
            else:
                im_misses += 1
        else:
            nb = tensor_nbytes_exact(lib, ttype, dims)
        cur_off += (nb + align - 1) // align * align

    proj_gib = (cur_off + src_hdr["data_start"]) / (1024 ** 3)
    print(
        f"[encode_qwen4] PREFLIGHT PASS | arch={src_hdr['arch']} | "
        f"encode={len(recipe)} tensors ({fmt_counts}) | dropped={sorted(dropped)} | "
        f"imatrix_hits={im_hits}/{len(recipe)} (per_expert_avail={im_per_exp_avail}) | "
        f"projected_out={proj_gib:.2f} GiB",
        flush=True,
    )
    if args.dry_run:
        return 0

    out_path = Path(args.out_gguf).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else Path(str(out_path) + ".work")
    shards_dir = work_dir / "shards"
    scratch_dir = work_dir / "scratch"
    shards_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    enc_sha = sha256_file(Path(enc_bin))[:16]
    im_sha = sha256_file(Path(args.imatrix))[:16] if args.imatrix else "none"

    env = os.environ.copy()
    env["PATH"] = os.path.dirname(ggml_dll) + os.pathsep + env.get("PATH", "")

    encoded_shards: Dict[str, Tuple[int, Path, int]] = {}
    t_all = time.time()
    n_done = 0
    n_resumed = 0

    try:
        with open(args.src_gguf, "rb") as fsrc:
            for name, dims, ttype, src_off in src_hdr["tensors"]:
                if name not in recipe:
                    continue
                fmt = recipe[name]
                dst_tt = TYPE_ID[fmt]
                K = int(dims[0])
                M_exp = int(dims[1])
                n_exp = int(dims[2]) if len(dims) >= 3 else 1
                M_total = M_exp * n_exp
                exp_nb = tensor_nbytes_exact(lib, dst_tt, dims)

                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
                shard_bin = shards_dir / f"{safe_name}.bin"
                shard_meta = shards_dir / f"{safe_name}.json"

                fp = {
                    "v": 1,
                    "name": name,
                    "fmt": fmt,
                    "dims": dims,
                    "src_tt": ttype,
                    "nbytes": exp_nb,
                    "enc_sha": enc_sha,
                    "im_sha": im_sha,
                    "per_exp_im": bool(args.per_expert_imatrix),
                    "tau": float(args.expert_shrink_tau),
                    "ldlq": args.ldlq_mode,
                    "mm": args.mm_iters,
                    "ref": args.refine_passes,
                    "damp": args.damp,
                    "cos_guard": args.cos_guard,
                }

                if shard_bin.is_file() and shard_meta.is_file():
                    try:
                        m = json.loads(shard_meta.read_text(encoding="utf-8"))
                        if all(m.get(k) == v for k, v in fp.items()) and shard_bin.stat().st_size == exp_nb:
                            encoded_shards[name] = (dst_tt, shard_bin, exp_nb)
                            n_done += 1
                            n_resumed += 1
                            print(f"  [{n_done}/{len(recipe)}] RESUME {name} ({fmt}, {exp_nb / (1024**2):.1f} MiB)", flush=True)
                            continue
                    except Exception:
                        pass

                if args.wait_part_state:
                    sp = src_hdr["spans"][name]
                    wait_for_part_range(
                        args.wait_part_state,
                        src_hdr["data_start"] + src_off,
                        src_hdr["data_start"] + src_off + sp - 1,
                        name,
                    )

                im_entry = resolve_imatrix_for_tensor(name, imatrix, K, n_exp) if imatrix else None
                pooled_diag = compute_pooled_diag(im_entry[0], im_entry[1]) if im_entry is not None else None
                use_per_exp = (
                    args.per_expert_imatrix
                    and im_entry is not None
                    and n_exp > 1
                    and im_entry[0].shape[0] == n_exp
                )

                t_ten = time.time()
                in_bin = scratch_dir / "in.f32"
                out_bin = scratch_dir / "out.bin"
                diag_bin = scratch_dir / "diag.f64"
                shard_tmp = shards_dir / f"{safe_name}.bin.tmp"

                htags: Set[str] = set()
                written = 0

                with open(shard_tmp, "wb") as fsh:
                    if use_per_exp:
                        exp_per_batch = max(1, args.chunk_rows // M_exp)
                        for e0 in range(0, n_exp, exp_per_batch):
                            e1 = min(n_exp, e0 + exp_per_batch)
                            n_cur = e1 - e0
                            m_cur = n_cur * M_exp
                            W_b = read_tensor_rows_f32(fsrc, src_hdr["data_start"], src_off, ttype, K, e0 * M_exp, m_cur)
                            np.ascontiguousarray(W_b, dtype=np.float32).tofile(in_bin)
                            diags = []
                            for e in range(e0, e1):
                                d_e = compute_shrunk_expert_diag(im_entry[0], im_entry[1], e, pooled_diag, args.expert_shrink_tau)
                                if d_e is None:
                                    d_e = np.ones(K, dtype=np.float64)
                                diags.append(d_e)
                            np.ascontiguousarray(np.stack(diags, axis=0), dtype=np.float64).tofile(diag_bin)
                            cmd = [
                                enc_bin,
                                "--in", str(in_bin),
                                "--out", str(out_bin),
                                "--M", str(m_cur),
                                "--K", str(K),
                                "--fmt", V3_CLI_FMT[fmt],
                                "--damp", str(args.damp),
                                "--min-cos", str(args.min_cos),
                                "--refine-passes", str(args.refine_passes),
                                "--no-verify",
                                "--imatrix-diag", str(diag_bin),
                                "--imatrix-diag-rows", str(M_exp),
                                "--ldlq-mode", args.ldlq_mode,
                                "--mm-iters", str(args.mm_iters),
                                "--cos-guard", str(args.cos_guard),
                            ]
                            if args.cpu_only:
                                cmd.append("--cpu-only")
                            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
                            if proc.returncode != 0:
                                print(proc.stdout, flush=True)
                                print(proc.stderr, file=sys.stderr, flush=True)
                                raise RuntimeError(f"ai4-v3-encode failed on {name} experts {e0}..{e1-1} rc={proc.returncode}")
                            htag, _ = parse_cli_summary(proc.stdout, "diagH_exp")
                            htags.add(htag)
                            cb = out_bin.read_bytes()
                            fsh.write(cb)
                            written += len(cb)
                    else:
                        if pooled_diag is not None:
                            pooled_diag.tofile(diag_bin)
                        for row0 in range(0, M_total, args.chunk_rows):
                            m_cur = min(args.chunk_rows, M_total - row0)
                            W_c = read_tensor_rows_f32(fsrc, src_hdr["data_start"], src_off, ttype, K, row0, m_cur)
                            np.ascontiguousarray(W_c, dtype=np.float32).tofile(in_bin)
                            cmd = [
                                enc_bin,
                                "--in", str(in_bin),
                                "--out", str(out_bin),
                                "--M", str(m_cur),
                                "--K", str(K),
                                "--fmt", V3_CLI_FMT[fmt],
                                "--damp", str(args.damp),
                                "--min-cos", str(args.min_cos),
                                "--refine-passes", str(args.refine_passes),
                                "--no-verify",
                            ]
                            if args.cpu_only:
                                cmd.append("--cpu-only")
                            if pooled_diag is not None:
                                cmd += [
                                    "--imatrix-diag", str(diag_bin),
                                    "--ldlq-mode", args.ldlq_mode,
                                    "--mm-iters", str(args.mm_iters),
                                    "--cos-guard", str(args.cos_guard),
                                ]
                            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
                            if proc.returncode != 0:
                                print(proc.stdout, flush=True)
                                print(proc.stderr, file=sys.stderr, flush=True)
                                raise RuntimeError(f"ai4-v3-encode failed on {name} row0={row0} m={m_cur} rc={proc.returncode}")
                            htag, _ = parse_cli_summary(proc.stdout, "diagH" if pooled_diag is not None else "unwt")
                            htags.add(htag)
                            cb = out_bin.read_bytes()
                            fsh.write(cb)
                            written += len(cb)
                    fsh.flush()
                    os.fsync(fsh.fileno())

                if written != exp_nb:
                    raise RuntimeError(f"Byte mismatch on {name}: wrote {written}, expected {exp_nb}")
                os.replace(shard_tmp, shard_bin)
                meta_out = dict(fp)
                meta_out["htags"] = sorted(htags)
                meta_tmp = shards_dir / f"{safe_name}.json.tmp"
                meta_tmp.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
                os.replace(meta_tmp, shard_meta)

                encoded_shards[name] = (dst_tt, shard_bin, exp_nb)
                n_done += 1
                dt_ten = time.time() - t_ten
                eta_min = ((time.time() - t_all) / max(1, n_done - n_resumed)) * (len(recipe) - n_done) / 60.0
                print(
                    f"  [{n_done}/{len(recipe)}] ENCODED {name} ({fmt}, {exp_nb / (1024**2):.1f} MiB, "
                    f"im={','.join(sorted(htags))}, {dt_ten:.1f}s, eta={eta_min:.1f}m)",
                    flush=True,
                )
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)

    # Wait until every kept tensor is present on disk before assembling final GGUF
    if args.wait_part_state:
        wait_for_part_complete(args.wait_part_state, src_hdr, dropped)

    # Assemble output GGUF with updated AIT v2 metadata
    entries = []
    cur_off = 0
    present_types: Set[int] = set()
    for name, dims, ttype, src_off in src_hdr["tensors"]:
        if name in dropped:
            continue
        if name in encoded_shards:
            ntt, shard_p, nb = encoded_shards[name]
            src_kind = ("shard", shard_p)
        else:
            ntt = ttype
            nb = tensor_nbytes_exact(lib, ttype, dims)
            src_kind = ("src", src_off)
        present_types.add(ntt)
        entries.append((name, dims, ntt, cur_off, nb, src_kind))
        cur_off += (nb + align - 1) // align * align

    kv_updates: Dict[str, bytes] = {}
    kv_updates["general.file_type"] = pack_gguf_kv_u32("general.file_type", 52)  # LLAMA_FTYPE_MOSTLY_AI4
    ait_types = sorted(t for t in present_types if t in AIT_MUL_FOR_TYPE)
    if ait_types:
        kv_updates["ait.format_version"] = pack_gguf_kv_u32("ait.format_version", AIT_FORMAT_VERSION)
        for t in ait_types:
            k_mul = f"ait.multiplier.{t}"
            kv_updates[k_mul] = pack_gguf_kv_u32(k_mul, AIT_MUL_FOR_TYPE[t])

    final_kv_blobs: List[bytes] = []
    replaced: Set[str] = set()
    for k, raw_blob in src_hdr["kv_entries"]:
        if k in kv_updates:
            final_kv_blobs.append(kv_updates[k])
            replaced.add(k)
        else:
            final_kv_blobs.append(raw_blob)
    for k in sorted(kv_updates):
        if k not in replaced:
            final_kv_blobs.append(kv_updates[k])

    tmp_out = str(out_path) + ".tmp"
    print(f"[encode_qwen4] Assembling {len(entries)} tensors into {tmp_out} ...", flush=True)
    with open(args.src_gguf, "rb") as fsrc, open(tmp_out, "wb") as fdst:
        fdst.write(b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(final_kv_blobs)))
        for blob in final_kv_blobs:
            fdst.write(blob)
        for name, dims, ntt, off, _, _ in entries:
            nb_name = name.encode("utf-8")
            fdst.write(struct.pack("<Q", len(nb_name)) + nb_name)
            fdst.write(struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims))
            fdst.write(struct.pack("<IQ", ntt, off))
        fdst.write(b"\0" * ((-fdst.tell()) % align))
        for name, dims, ntt, off, nb, (kind, ref) in entries:
            if kind == "shard":
                rem = nb
                with open(ref, "rb") as fsh:
                    while rem > 0:
                        chunk = fsh.read(min(rem, 16 * 1024 * 1024))
                        if not chunk:
                            raise EOFError(f"Short read on shard {ref}")
                        fdst.write(chunk)
                        rem -= len(chunk)
            else:
                fsrc.seek(src_hdr["data_start"] + ref)
                rem = nb
                while rem > 0:
                    chunk = fsrc.read(min(rem, 16 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(f"Short read on source tensor {name}")
                    fdst.write(chunk)
                    rem -= len(chunk)
            fdst.write(b"\0" * ((-nb) % align))
        fdst.flush()
        os.fsync(fdst.fileno())

    if not args.skip_verify:
        verify_encoded_gguf(tmp_out, src_hdr, lib, recipe, args.verify_workers)

    os.replace(tmp_out, out_path)
    if args.clean_work:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(
        f"[encode_qwen4] DONE: {out_path} ({out_path.stat().st_size / (1024**3):.2f} GiB) | "
        f"encoded={n_done - n_resumed} resumed={n_resumed} ait_types={ait_types} | "
        f"total={(time.time() - t_all) / 60.0:.1f} min",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
