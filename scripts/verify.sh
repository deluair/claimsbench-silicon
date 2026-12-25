#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [ -x ".venv/bin/python" ]; then
    PY_RUN=(".venv/bin/python")
elif python3 -c "import sys, pytest, numpy, pandas, matplotlib; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >/dev/null 2>&1; then
    PY_RUN=(python3)
elif command -v uv >/dev/null 2>&1; then
    PY_RUN=(uv run --no-project --python ">=3.11" --with pytest --with numpy --with pandas --with matplotlib --with pillow python3)
else
    echo "ERROR: Python >=3.11 environment missing pytest/numpy/pandas/matplotlib and uv not found"
    exit 1
fi

echo "=== Gate 1: Pinned Dataset Integrity (READ-ONLY) ==="
"${PY_RUN[@]}" scripts/fetch_data.py --verify

echo "=== Gate 2: Build Raw ARM64+NEON Binary & Matched C Baselines ==="
PYTHONPATH=. "${PY_RUN[@]}" silicon/build_claimsbench.py
mkdir -p build
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror baselines/c/claimsbench_c.c -lm -o build/claimsbench_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/claimsbench_c_simd.c -lm -o build/claimsbench_c_simd
nm -u dist/claimsbench_arm64
codesign -vvv dist/claimsbench_arm64

echo "=== Gate 3: Binary Hygiene, Disassembly Safety & Leak Audit ==="
PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_binary_hygiene.py

echo "=== Gate 4: Strict FP64 Parity & Adversarial Exit-Code Suite ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_parity.py

echo "=== Gate 5: Linter & Local CI Hygiene Guard ==="
if [ -x ".venv/bin/ruff" ]; then
    .venv/bin/ruff check .
elif command -v ruff >/dev/null 2>&1; then
    ruff check .
elif command -v uvx >/dev/null 2>&1; then
    uvx ruff check .
else
    echo "ERROR: ruff (or uvx ruff) is required for Gate 5 lint"
    exit 1
fi
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist (CI Local rule)"
    exit 1
fi

echo "=== Gate 6: Benchmark JSON, Binary Receipt & Visual Consistency Check ==="
"${PY_RUN[@]}" - <<'PY'
import hashlib, json, pathlib, struct

b = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
arm_bin = pathlib.Path("dist/claimsbench_arm64")
actual_sha = hashlib.sha256(arm_bin.read_bytes()).hexdigest()
actual_sz = arm_bin.stat().st_size
assert actual_sz <= 65536, f"Binary size {actual_sz} exceeds 65,536 B cap"
assert b["binary"]["sha256"] == actual_sha, (
    f"benchmark_results.json binary sha256 mismatch: {b['binary']['sha256']} != {actual_sha}"
)
assert b["binary"]["total_bytes"] == actual_sz, (
    f"benchmark_results.json binary size mismatch: {b['binary']['total_bytes']} != {actual_sz}"
)

png = pathlib.Path("assets/claimsbench_benchmark.png")
assert png.exists() and png.stat().st_size > 20000, "Missing or tiny benchmark PNG"
raw_png = png.read_bytes()
assert raw_png[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic"
w, h = struct.unpack(">II", raw_png[16:24])
assert w >= 2000 and h >= 1000, f"Unexpected PNG dimensions: {w}x{h}"

jpg = pathlib.Path("assets/header.jpg")
assert jpg.exists() and jpg.stat().st_size > 10000, "Missing or tiny header JPG"
assert jpg.read_bytes()[:2] == b"\xff\xd8", "Invalid JPEG magic"

p = b["parity"]
assert p["arm64_vs_oracle_max_rel_err"] < 1e-12
assert p["arm64_vs_oracle_rel_class"] in {"A", "B"}
assert p["arm64_vs_oracle_max_ratio_abs_err"] < 1e-13
assert p["arm64_vs_oracle_ratio_class"] == "A"
assert p["arm64_vs_neon_c_byte_identical"] is True
assert p["arm64_vs_neon_c_class"] == "A"
assert p["bennet_service_identity_class"] == "A"
assert p["bennet_group_identity_class"] == "A"

# Cross-check README & chart receipt consistency against data/benchmark_results.json
readme = pathlib.Path("README.md").read_text(encoding="utf-8")
wl = b["workload"]
tm = b["timings"]
nat = b["empirical"]["national"]
cw_pci = b["empirical"]["bennet_crosswalk_adjusted"]["pci_fy2024_crosswalk"]
for needle in [
    f"{actual_sz:,}",
    actual_sha[:12],
    f"{wl['exact_output_f64_arrays']:,}",
    f"**{tm['arm64']['median_ms']:.3f}**",
    f"**{tm['neon_c']['median_ms']:.3f}**",
    f"**{tm['scalar_c']['median_ms']:.3f}**",
    f"${nat['total_allowed_2023']/1e9:.2f}B",
    f"${nat['total_allowed_2024']/1e9:.2f}B",
    f"+${cw_pci['price_effect']/1e9:.2f}B",
    f"-${abs(cw_pci['volume_effect'])/1e9:.2f}B",
]:
    assert needle in readme, f"README.md missing live receipt value: {needle!r}"
assert "67,000+" not in readme, "Stale '67,000+' output count must not appear in README.md"
assert png.stat().st_mtime >= pathlib.Path("data/benchmark_results.json").stat().st_mtime - 5.0, (
    "Chart PNG appears older than data/benchmark_results.json; regenerate with scripts/plot_benchmark.py"
)

print(
    f"  OK binary={actual_sz:,} B sha256={actual_sha[:12]}... | {png.name} ({w}x{h}, {png.stat().st_size:,} B) | "
    f"ARM64={tm['arm64']['median_ms']:.3f} ms | "
    f"BitIdentical(NEON-C)={p['arm64_vs_neon_c_byte_identical']} | "
    f"Parity Ratio={p['arm64_vs_oracle_ratio_class']} Rel={p['arm64_vs_oracle_rel_class']} "
    f"Bennet={p['bennet_service_identity_class']}"
)
PY

echo "=== ALL 6 GATES PASSED ==="
