"""Benchmark CPU overhead of full-buffer p21_hash_host_bytes across grid sizes."""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MEMPOOL_CU = REPO_ROOT / "src" / "py21cmfast" / "src" / "cuda" / "cuda_mempool.cu"


def _compile_hash_bench(build_dir: Path) -> ctypes.CDLL:
    text = MEMPOOL_CU.read_text()
    m1 = re.search(r"static inline uint64_t splitmix64.*?\n\}", text, flags=re.DOTALL)
    m2 = re.search(r"static inline uint64_t read_u64_unaligned.*?\n\}", text, flags=re.DOTALL)
    m3 = re.search(r"uint64_t p21_hash_host_bytes.*?\n\}", text, flags=re.DOTALL)
    if not (m1 and m2 and m3):
        raise RuntimeError("Failed to extract p21_hash_host_bytes from cuda_mempool.cu")
    c_src = build_dir / "hash_bench.c"
    c_src.write_text(
        "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n"
        + m1.group(0) + "\n" + m2.group(0) + "\n"
        + m3.group(0).replace("uint64_t p21_hash_host_bytes", "uint64_t bench_hash")
        + "\n"
    )
    so_path = build_dir / "libhash_bench.so"
    subprocess.run(["gcc", "-Ofast", "-shared", "-fPIC", str(c_src), "-o", str(so_path)], check=True)
    lib_h = ctypes.CDLL(str(so_path))
    lib_h.bench_hash.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib_h.bench_hash.restype = ctypes.c_uint64
    return lib_h


def main() -> None:
    out_path = Path(
        os.environ.get(
            "P21_HASH_BENCH_OUT",
            "reports/upstream-validation/memory/fingerprint_overhead.json",
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="p21_hash_") as td:
        lib_h = _compile_hash_bench(Path(td))
        rows: list[dict[str, Any]] = []
        for dim in (64, 128, 192, 256, 384, 512, 768):
            for dtype_name, itemsize in (("float32", 4), ("float64", 8)):
                nbytes = (dim**3) * itemsize
                # Skip >4 GiB single allocation if needed, 768^3 * 8 = 3.62 GB fits in 251 GiB RAM
                buf = np.ones(dim**3, dtype=np.float32 if itemsize == 4 else np.float64)
                ptr = ctypes.c_void_p(buf.ctypes.data)
                # Warmup
                _ = lib_h.bench_hash(ptr, nbytes)
                reps = 20 if nbytes <= 64 * 1024**2 else (10 if nbytes <= 512 * 1024**2 else 3)
                times = []
                for _ in range(reps):
                    t0 = perf_counter()
                    h = lib_h.bench_hash(ptr, nbytes)
                    times.append(perf_counter() - t0)
                med_s = float(np.median(times))
                gbps = (nbytes / 1e9) / med_s if med_s > 0 else 0.0
                rows.append(
                    {
                        "dim": dim,
                        "dtype": dtype_name,
                        "nbytes": int(nbytes),
                        "MiB": float(nbytes / (1024**2)),
                        "reps": reps,
                        "median_ms": med_s * 1e3,
                        "min_ms": float(np.min(times) * 1e3),
                        "throughput_GB_s": gbps,
                        "hash_sample": hex(int(h)),
                    }
                )
                del buf

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "function": "p21_hash_host_bytes (4-lane 64-bit unaligned scan)",
        "compiler": "gcc -Ofast",
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"FINGERPRINT_BENCH_DONE wrote {out_path}")


if __name__ == "__main__":
    main()
