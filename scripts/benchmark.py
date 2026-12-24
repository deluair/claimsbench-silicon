#!/usr/bin/env python3
"""Interleaved multi-rep benchmark & empirical Medicare 2023-2024 receipt generator.

Produces `data/benchmark_results.json` with:
  - Hardware & toolchain provenance (chip, macOS, clang, Python, live CNTFRQ_EL0 per binary)
  - Binary SHA-256, byte size, instruction count, and NEON `.2d` opcode counts
  - Interleaved compute-only CNTVCT_EL0 latencies + subprocess wall-clock cross-checks
  - Dynamically verified FP64 parity & exact Bennet midpoint identity residuals
  - Full empirical CMS Medicare Inpatient 2023-2024 findings for charts and README
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.oracle import run_oracle  # noqa: E402
from silicon.protocol import unpack_input_binary, unpack_output_binary  # noqa: E402

CMS_BIN = ROOT / "data" / "cms_inpatient_2023_2024.bin"
META_JSON = ROOT / "data" / "cms_inpatient_metadata.json"
MANIFEST_JSON = ROOT / "data" / "manifest.json"
OUT_JSON = ROOT / "data" / "benchmark_results.json"


def _count_neon_2d(bin_path: pathlib.Path) -> tuple[int, int]:
    ot = subprocess.run(["otool", "-tvj", str(bin_path)], capture_output=True, text=True, check=True).stdout
    lines = [ln for ln in ot.splitlines() if ln.startswith("00000001") or "\t" in ln]
    insn_lines = [ln for ln in lines if len(ln) > 16 and ln[0:2] == "00"]
    neon_2d = sum(1 for ln in insn_lines if ".2d" in ln)
    return len(insn_lines), neon_2d


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def _parity_class(err: float) -> str:
    if err < 1e-13:
        return "A"
    if err < 1e-10:
        return "B"
    if err < 1e-6:
        return "C"
    return "FAIL"


def _compute_parity(a: dict, b: dict) -> dict[str, float]:
    max_rel = 0.0
    max_ratio_abs = 0.0
    max_hhi_rel = 0.0
    max_hhi_abs = 0.0
    ratio_keys = {
        "intensity", "acr", "mcr", "z_int", "z_acr", "z_hhi",
        "int_mean_1", "int_var_1", "int_p90_1", "int_p99_1",
        "acr_mean_1", "acr_var_1", "acr_p90_1", "acr_p99_1",
    }
    hhi_keys = {"hhi", "hhi_mean_1", "hhi_var_1", "hhi_p90_1", "hhi_p99_1"}
    for k in (
        "tot_c0", "tot_c1", "tot_vol_eff", "tot_price_eff", "tot_entry_exit",
        "nat_p90_acr_1", "nat_p99_acr_1", "nat_p90_int_1", "nat_p99_int_1",
        "nat_p90_hhi_1", "nat_p99_hhi_1", "tot_sub_0", "tot_sub_1", "tot_med_0", "tot_med_1",
    ):
        max_rel = max(max_rel, abs(a[k] - b[k]) / max(abs(b[k]), 1.0))
    for sec in ("p0", "p1", "svc", "grp"):
        for k in b[sec]:
            diff = np.abs(a[sec][k] - b[sec][k])
            rel = float(np.max(diff / np.maximum(np.abs(b[sec][k]), 1.0)))
            max_rel = max(max_rel, rel)
            if k in ratio_keys:
                max_ratio_abs = max(max_ratio_abs, float(np.max(diff)))
            if k in hhi_keys:
                max_hhi_rel = max(max_hhi_rel, rel)
                if k == "hhi":
                    max_hhi_abs = max(max_hhi_abs, float(np.max(diff)))
    return {
        "max_rel_err": max_rel,
        "max_ratio_abs_err": max_ratio_abs,
        "max_hhi_rel_err": max_hhi_rel,
        "max_hhi_abs_err": max_hhi_abs,
    }


def _bennet_crosswalk_summary(
    services_meta: list[dict], sv: dict[str, np.ndarray], remap: dict[str, str]
) -> dict:
    """Recompute exact Bennet decomposition after pooling CMS FY2024/FY2025 recoded MS-DRG families."""
    agg: dict[str, list[float]] = {}
    for s in services_meta:
        code = s["drg_cd"]
        sid = s["sid"]
        key = remap.get(code, code)
        acc = agg.get(key)
        if acc is None:
            agg[key] = [float(sv["Q0"][sid]), float(sv["C0"][sid]), float(sv["Q1"][sid]), float(sv["C1"][sid])]
        else:
            acc[0] += float(sv["Q0"][sid])
            acc[1] += float(sv["C0"][sid])
            acc[2] += float(sv["Q1"][sid])
            acc[3] += float(sv["C1"][sid])

    vol_tot = prc_tot = ee_tot = 0.0
    n_cont = n_in = n_out = 0
    for q0, c0, q1, c1 in agg.values():
        if q0 > 0.0 and q1 > 0.0:
            p0 = c0 / q0
            p1 = c1 / q1
            vol_tot += 0.5 * (p1 + p0) * (q1 - q0)
            prc_tot += 0.5 * (q1 + q0) * (p1 - p0)
            n_cont += 1
        else:
            ee_tot += c1 - c0
            if q1 > 0.0:
                n_in += 1
            elif q0 > 0.0:
                n_out += 1
    cont_delta = vol_tot + prc_tot
    return {
        "n_groups": len(agg),
        "n_continuing": n_cont,
        "n_entered": n_in,
        "n_exited": n_out,
        "price_effect": prc_tot,
        "volume_effect": vol_tot,
        "entry_exit_effect": ee_tot,
        "continuing_delta": cont_delta,
        "net_delta": cont_delta + ee_tot,
        "price_share_of_continuing_pct": (prc_tot / cont_delta * 100.0) if cont_delta != 0.0 else 0.0,
        "volume_share_of_continuing_pct": (vol_tot / cont_delta * 100.0) if cont_delta != 0.0 else 0.0,
    }


def _summarize_ms(vals: list[float], total_rows: int) -> dict:
    med = statistics.median(vals)
    k = min(5, len(vals))
    return {
        "reps": len(vals),
        "median_ms": round(med, 4),
        "mean_ms": round(statistics.mean(vals), 4),
        "stdev_ms": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "min_ms": round(min(vals), 4),
        "max_ms": round(max(vals), 4),
        "first_5_median_ms": round(statistics.median(vals[:k]), 4),
        "last_5_median_ms": round(statistics.median(vals[-k:]), 4),
        "throughput_mrows_per_sec": round((total_rows / (med / 1e3)) / 1e6, 2),
        "samples_ms": [round(v, 4) for v in vals],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run interleaved claimsbench-silicon benchmarks.")
    ap.add_argument("--native-reps", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--python-reps", type=int, default=5)
    args = ap.parse_args()

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

    arm_bin = ROOT / "dist" / "claimsbench_arm64"
    neon_c_bin = ROOT / "build" / "claimsbench_c_simd"
    scalar_c_bin = ROOT / "build" / "claimsbench_c"
    for p in (arm_bin, neon_c_bin, scalar_c_bin, CMS_BIN, META_JSON):
        if not p.is_file():
            raise FileNotFoundError(f"Required file missing: {p}")

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    cms_raw_bytes = CMS_BIN.read_bytes()
    actual_input_bin_bytes = len(cms_raw_bytes)
    actual_input_bin_sha256 = hashlib.sha256(cms_raw_bytes).hexdigest()
    pinned_bin = manifest["files"]["data/cms_inpatient_2023_2024.bin"]
    assert actual_input_bin_sha256 == pinned_bin["sha256"] and actual_input_bin_bytes == pinned_bin["bytes"], (
        "Benchmark input binary on disk does not match data/manifest.json!"
    )
    inp_unpacked = unpack_input_binary(cms_raw_bytes)
    total_rows = int(inp_unpacked["n_rows_0"] + inp_unpacked["n_rows_1"])
    exact_output_f64_arrays = int(
        9 * inp_unpacked["n_prov_0"]
        + 10 * inp_unpacked["n_prov_1"]
        + 10 * inp_unpacked["n_services"]
        + 21 * inp_unpacked["n_groups"]
    )

    arm_insns, arm_neon = _count_neon_2d(arm_bin)
    neonc_insns, neonc_neon = _count_neon_2d(neon_c_bin)
    scalarc_insns, scalarc_neon = _count_neon_2d(scalar_c_bin)

    native_engines = {
        "arm64": arm_bin,
        "neon_c": neon_c_bin,
        "scalar_c": scalar_c_bin,
    }
    order = ["arm64", "neon_c", "scalar_c"]

    compute_ms: dict[str, list[float]] = {k: [] for k in order}
    wall_ms: dict[str, list[float]] = {k: [] for k in order}
    cntfrq_hz: dict[str, int] = {}
    last_outputs: dict[str, dict] = {}
    last_raw_outputs: dict[str, bytes] = {}

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        # Warm-up passes
        for _ in range(args.warmup):
            for k in order:
                out_p = td_p / f"warm_{k}.bin"
                subprocess.run([str(native_engines[k]), str(CMS_BIN), str(out_p)], check=True)

        # Interleaved rotating measurement passes
        for rep in range(args.native_reps):
            rot = order[rep % len(order) :] + order[: rep % len(order)]
            for k in rot:
                out_p = td_p / f"out_{k}.bin"
                t0 = time.perf_counter()
                subprocess.run([str(native_engines[k]), str(CMS_BIN), str(out_p)], check=True)
                t1 = time.perf_counter()
                raw_out = out_p.read_bytes()
                parsed = unpack_output_binary(raw_out)
                compute_ms[k].append(parsed["compute_ns"] / 1e6)
                wall_ms[k].append((t1 - t0) * 1e3)
                cntfrq_hz[k] = int(parsed["cntfrq_hz"])
                last_outputs[k] = parsed
                last_raw_outputs[k] = raw_out

    # Python NumPy/Pandas oracle (warm-up + timed reps)
    _ = run_oracle(inp_unpacked)
    py_ms: list[float] = []
    ora = None
    for _ in range(args.python_reps):
        ora = run_oracle(inp_unpacked)
        py_ms.append(ora["compute_ns"] / 1e6)
    assert ora is not None

    arm_out = last_outputs["arm64"]
    neonc_out = last_outputs["neon_c"]
    scalarc_out = last_outputs["scalar_c"]

    p_arm_ora = _compute_parity(arm_out, ora)
    p_arm_neonc = _compute_parity(arm_out, neonc_out)
    p_arm_scalarc = _compute_parity(arm_out, scalarc_out)
    arm_neonc_byte_identical = (
        last_raw_outputs["arm64"][:40] + last_raw_outputs["arm64"][64:]
        == last_raw_outputs["neon_c"][:40] + last_raw_outputs["neon_c"][64:]
    )

    # Exact Bennet identity residuals on ARM64 output
    sv = arm_out["svc"]
    bennet_svc_rel = float(
        np.max(
            np.abs((sv["vol_eff"] + sv["price_eff"] + sv["entry_exit"]) - sv["dC"])
            / np.maximum(np.abs(sv["C0"]) + np.abs(sv["C1"]), 1.0)
        )
    )
    gr = arm_out["grp"]
    bennet_grp_rel = float(
        np.max(
            np.abs((gr["vol_eff"] + gr["price_eff"] + gr["entry_exit"]) - gr["dC"])
            / np.maximum(np.abs(gr["C0"]) + np.abs(gr["C1"]), 1.0)
        )
    )
    bennet_nat_rel = float(
        abs(
            (arm_out["tot_vol_eff"] + arm_out["tot_price_eff"] + arm_out["tot_entry_exit"])
            - (arm_out["tot_c1"] - arm_out["tot_c0"])
        )
        / max(abs(arm_out["tot_c1"]), 1.0)
    )

    # Build empirical Medicare 2023-2024 analytics directly from verified ARM64 output
    services_meta = meta["services"]
    groups_meta = meta["groups"]
    provs_2024 = meta["providers_2024"]

    # Top 12 continuing MS-DRGs by absolute |dC|
    common_mask = (sv["Q0"] > 0.0) & (sv["Q1"] > 0.0)
    common_idx = np.where(common_mask)[0]
    top_dc_idx = common_idx[np.argsort(-np.abs(sv["dC"][common_idx]))[:12]]
    top_drgs_by_abs_dc = []
    for i in top_dc_idx:
        ii = int(i)
        top_drgs_by_abs_dc.append(
            {
                "drg_cd": services_meta[ii]["drg_cd"],
                "drg_desc": services_meta[ii]["drg_desc"],
                "Q_2023": float(sv["Q0"][ii]),
                "Q_2024": float(sv["Q1"][ii]),
                "C_2023": float(sv["C0"][ii]),
                "C_2024": float(sv["C1"][ii]),
                "p_2023": float(sv["p0"][ii]),
                "p_2024": float(sv["p1"][ii]),
                "dC": float(sv["dC"][ii]),
                "vol_eff": float(sv["vol_eff"][ii]),
                "price_eff": float(sv["price_eff"][ii]),
            }
        )

    # Top 10 MS-DRGs by 2024 total spending
    top_c1_idx = np.argsort(-sv["C1"])[:10]
    top_drgs_by_spend_2024 = [
        {
            "drg_cd": services_meta[int(i)]["drg_cd"],
            "drg_desc": services_meta[int(i)]["drg_desc"],
            "Q_2024": float(sv["Q1"][int(i)]),
            "C_2024": float(sv["C1"][int(i)]),
            "p_2024": float(sv["p1"][int(i)]),
            "dC": float(sv["dC"][int(i)]),
            "vol_eff": float(sv["vol_eff"][int(i)]),
            "price_eff": float(sv["price_eff"][int(i)]),
            "entry_exit": float(sv["entry_exit"][int(i)]),
        }
        for i in top_c1_idx
    ]

    # All 51 state peer-group summaries (2024)
    state_summaries = []
    for gi, st in enumerate(groups_meta):
        state_summaries.append(
            {
                "state": st,
                "n_hospitals_2024": int(round(gr["count_1"][gi])),
                "Q_2023": float(gr["Q0"][gi]),
                "C_2023": float(gr["C0"][gi]),
                "Q_2024": float(gr["Q1"][gi]),
                "C_2024": float(gr["C1"][gi]),
                "dC": float(gr["dC"][gi]),
                "vol_eff": float(gr["vol_eff"][gi]),
                "price_eff": float(gr["price_eff"][gi]),
                "int_mean": float(gr["int_mean_1"][gi]),
                "int_sd": float(np.sqrt(gr["int_var_1"][gi])),
                "int_p90": float(gr["int_p90_1"][gi]),
                "int_p99": float(gr["int_p99_1"][gi]),
                "acr_mean": float(gr["acr_mean_1"][gi]),
                "acr_sd": float(np.sqrt(gr["acr_var_1"][gi])),
                "acr_p90": float(gr["acr_p90_1"][gi]),
                "acr_p99": float(gr["acr_p99_1"][gi]),
                "hhi_mean": float(gr["hhi_mean_1"][gi]),
                "hhi_p90": float(gr["hhi_p90_1"][gi]),
                "hhi_p99": float(gr["hhi_p99_1"][gi]),
            }
        )

    # Crosswalk-adjusted Bennet decompositions (FY2024 PCI recoding & FY2025 spinal fusion recoding)
    pci_remap = {"246": "PCI_MCC", "321": "PCI_MCC", "247": "PCI_NOMCC", "322": "PCI_NOMCC"}
    pci_spinal_remap = dict(pci_remap)
    for _cd in ("453", "454", "455", "459", "460", "402", "426", "427", "428", "430", "448", "451"):
        pci_spinal_remap[_cd] = "SPINAL_FUSION_FY25"
    code_to_sid = {s["drg_cd"]: s["sid"] for s in services_meta}

    def _family_totals(codes: list[str]) -> dict:
        q0 = float(sum(sv["Q0"][code_to_sid[c]] for c in codes if c in code_to_sid))
        q1 = float(sum(sv["Q1"][code_to_sid[c]] for c in codes if c in code_to_sid))
        c0 = float(sum(sv["C0"][code_to_sid[c]] for c in codes if c in code_to_sid))
        c1 = float(sum(sv["C1"][code_to_sid[c]] for c in codes if c in code_to_sid))
        p0, p1 = c0 / q0, c1 / q1
        return {
            "codes": codes,
            "Q_2023": q0,
            "Q_2024": q1,
            "C_2023": c0,
            "C_2024": c1,
            "dC": c1 - c0,
            "vol_eff": 0.5 * (p1 + p0) * (q1 - q0),
            "price_eff": 0.5 * (q1 + q0) * (p1 - p0),
        }

    bennet_crosswalk_adjusted = {
        "pci_fy2024_crosswalk": _bennet_crosswalk_summary(services_meta, sv, pci_remap),
        "pci_and_spinal_fy2025_crosswalk": _bennet_crosswalk_summary(services_meta, sv, pci_spinal_remap),
        "pci_pooled_246_247_321_322": _family_totals(["246", "247", "321", "322"]),
        "spinal_fusion_pooled_fy2025": _family_totals(
            ["453", "454", "455", "459", "460", "402", "426", "427", "428", "430", "448", "451"]
        ),
    }

    # Top intensity & HHI hospital examples (2024, >= 500 discharges to exclude tiny specialty artifacts for intensity)
    p1 = arm_out["p1"]
    big_mask = p1["Q"] >= 500.0
    big_idx = np.where(big_mask)[0]
    top_int_idx = big_idx[np.argsort(-p1["intensity"][big_idx])[:8]]
    top_intensity_hospitals_2024 = [
        {
            "ccn": provs_2024[int(i)]["ccn"],
            "name": provs_2024[int(i)]["name"],
            "city": provs_2024[int(i)]["city"],
            "state": provs_2024[int(i)]["state"],
            "n_drgs": provs_2024[int(i)]["n_drgs"],
            "Q_2024": float(p1["Q"][int(i)]),
            "C_2024": float(p1["C"][int(i)]),
            "C_std_2024": float(p1["C_std"][int(i)]),
            "intensity": float(p1["intensity"][int(i)]),
            "z_int_state": float(p1["z_int"][int(i)]),
            "acr": float(p1["acr"][int(i)]),
            "hhi": float(p1["hhi"][int(i)]),
        }
        for i in top_int_idx
    ]

    # Highest-volume specialized hospitals (HHI >= 2500 & Q >= 200)
    spec_idx = np.where((p1["hhi"] >= 2500.0) & (p1["Q"] >= 200.0))[0]
    top_spec_idx = spec_idx[np.argsort(-p1["C"][spec_idx])[:8]]
    top_concentrated_hospitals_2024 = [
        {
            "ccn": provs_2024[int(i)]["ccn"],
            "name": provs_2024[int(i)]["name"],
            "city": provs_2024[int(i)]["city"],
            "state": provs_2024[int(i)]["state"],
            "n_drgs": provs_2024[int(i)]["n_drgs"],
            "Q_2024": float(p1["Q"][int(i)]),
            "C_2024": float(p1["C"][int(i)]),
            "intensity": float(p1["intensity"][int(i)]),
            "acr": float(p1["acr"][int(i)]),
            "hhi": float(p1["hhi"][int(i)]),
        }
        for i in top_spec_idx
    ]

    arm_med = statistics.median(compute_ms["arm64"])
    neonc_med = statistics.median(compute_ms["neon_c"])
    scalarc_med = statistics.median(compute_ms["scalar_c"])
    py_med = statistics.median(py_ms)

    arm_raw = arm_bin.read_bytes()
    neonc_raw = neon_c_bin.read_bytes()
    scalarc_raw = scalar_c_bin.read_bytes()

    receipt = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "cpu_brand": _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "ncpu": int(_cmd_out(["sysctl", "-n", "hw.ncpu"])),
            "ram_gb": round(int(_cmd_out(["sysctl", "-n", "hw.memsize"])) / (1024**3), 1),
            "macos_version": _cmd_out(["sw_vers", "-productVersion"]),
            "clang_version": _cmd_out(["clang", "--version"]).splitlines()[0],
            "python_version": platform.python_version(),
        },
        "workload": {
            "dataset": "CMS Medicare Inpatient Hospitals - by Provider and Service (DY23 & DY24)",
            "years": [2023, 2024],
            "n_rows_2023": int(inp_unpacked["n_rows_0"]),
            "n_rows_2024": int(inp_unpacked["n_rows_1"]),
            "n_rows_total": total_rows,
            "n_providers_2023": int(inp_unpacked["n_prov_0"]),
            "n_providers_2024": int(inp_unpacked["n_prov_1"]),
            "n_services_union": int(inp_unpacked["n_services"]),
            "n_services_common": int(arm_out["n_common_svc"]),
            "n_services_exited_2023": int(np.sum((sv["Q0"] > 0.0) & (sv["Q1"] == 0.0))),
            "n_services_entered_2024": int(np.sum((sv["Q0"] == 0.0) & (sv["Q1"] > 0.0))),
            "n_groups_states": int(inp_unpacked["n_groups"]),
            "exact_output_f64_arrays": exact_output_f64_arrays,
            "exact_header_f64_scalars": 15,
            "exact_output_f64_total": exact_output_f64_arrays + 15,
            "input_bin_bytes": actual_input_bin_bytes,
            "input_bin_sha256": actual_input_bin_sha256,
        },
        "binary": {
            "path": "dist/claimsbench_arm64",
            "total_bytes": len(arm_raw),
            "sha256": hashlib.sha256(arm_raw).hexdigest(),
            "instruction_count": arm_insns,
            "neon_2d_opcode_count": arm_neon,
            "cntfrq_hz": cntfrq_hz["arm64"],
        },
        "baselines_meta": {
            "neon_c": {
                "path": "build/claimsbench_c_simd",
                "total_bytes": len(neonc_raw),
                "sha256": hashlib.sha256(neonc_raw).hexdigest(),
                "instruction_count": neonc_insns,
                "neon_2d_opcode_count": neonc_neon,
                "cntfrq_hz": cntfrq_hz["neon_c"],
            },
            "scalar_c": {
                "path": "build/claimsbench_c",
                "total_bytes": len(scalarc_raw),
                "sha256": hashlib.sha256(scalarc_raw).hexdigest(),
                "instruction_count": scalarc_insns,
                "neon_2d_opcode_count": scalarc_neon,
                "cntfrq_hz": cntfrq_hz["scalar_c"],
            },
        },
        "timings": {
            "protocol": {
                "native_reps": args.native_reps,
                "warmup_passes": args.warmup,
                "python_reps": args.python_reps,
                "interleaved_rotation": True,
                "single_thread_blas": True,
            },
            "arm64": _summarize_ms(compute_ms["arm64"], total_rows),
            "neon_c": _summarize_ms(compute_ms["neon_c"], total_rows),
            "scalar_c": _summarize_ms(compute_ms["scalar_c"], total_rows),
            "python_oracle": _summarize_ms(py_ms, total_rows),
            "wall_clock_ms": {
                "arm64_median_ms": round(statistics.median(wall_ms["arm64"]), 4),
                "neon_c_median_ms": round(statistics.median(wall_ms["neon_c"]), 4),
                "scalar_c_median_ms": round(statistics.median(wall_ms["scalar_c"]), 4),
            },
            "speedups_vs_arm64": {
                "neon_c_over_arm64": round(arm_med / neonc_med, 3),
                "scalar_c_over_arm64": round(arm_med / scalarc_med, 3),
                "arm64_over_python": round(py_med / arm_med, 2),
                "neon_c_over_python": round(py_med / neonc_med, 2),
            },
        },
        "parity": {
            "arm64_vs_oracle_max_rel_err": p_arm_ora["max_rel_err"],
            "arm64_vs_oracle_rel_class": _parity_class(p_arm_ora["max_rel_err"]),
            "arm64_vs_oracle_max_ratio_abs_err": p_arm_ora["max_ratio_abs_err"],
            "arm64_vs_oracle_ratio_class": _parity_class(p_arm_ora["max_ratio_abs_err"]),
            "arm64_vs_oracle_hhi_max_rel_err": p_arm_ora["max_hhi_rel_err"],
            "arm64_vs_oracle_hhi_max_abs_err": p_arm_ora["max_hhi_abs_err"],
            "arm64_vs_neon_c_byte_identical": arm_neonc_byte_identical,
            "arm64_vs_neon_c_max_rel_err": p_arm_neonc["max_rel_err"],
            "arm64_vs_neon_c_class": _parity_class(p_arm_neonc["max_rel_err"]),
            "arm64_vs_scalar_c_max_rel_err": p_arm_scalarc["max_rel_err"],
            "bennet_service_identity_max_rel_err": bennet_svc_rel,
            "bennet_service_identity_class": _parity_class(bennet_svc_rel),
            "bennet_group_identity_max_rel_err": bennet_grp_rel,
            "bennet_group_identity_class": _parity_class(bennet_grp_rel),
            "bennet_national_identity_rel_err": bennet_nat_rel,
        },
        "empirical": {
            "national": {
                "discharges_2023": float(np.sum(arm_out["p0"]["Q"])),
                "discharges_2024": float(np.sum(arm_out["p1"]["Q"])),
                "submitted_charges_2023": float(arm_out["tot_sub_0"]),
                "submitted_charges_2024": float(arm_out["tot_sub_1"]),
                "total_allowed_2023": float(arm_out["tot_c0"]),
                "total_allowed_2024": float(arm_out["tot_c1"]),
                "medicare_payment_2023": float(arm_out["tot_med_0"]),
                "medicare_payment_2024": float(arm_out["tot_med_1"]),
                "allowed_to_charge_2023": float(arm_out["tot_c0"] / arm_out["tot_sub_0"]),
                "allowed_to_charge_2024": float(arm_out["tot_c1"] / arm_out["tot_sub_1"]),
                "medicare_share_2023": float(arm_out["tot_med_0"] / arm_out["tot_c0"]),
                "medicare_share_2024": float(arm_out["tot_med_1"] / arm_out["tot_c1"]),
                "delta_total_allowed": float(arm_out["tot_c1"] - arm_out["tot_c0"]),
                "delta_pct": float((arm_out["tot_c1"] - arm_out["tot_c0"]) / arm_out["tot_c0"] * 100.0),
                "bennet_continuing_delta": float(arm_out["tot_vol_eff"] + arm_out["tot_price_eff"]),
                "bennet_price_effect": float(arm_out["tot_price_eff"]),
                "bennet_volume_effect": float(arm_out["tot_vol_eff"]),
                "bennet_entry_exit_effect": float(arm_out["tot_entry_exit"]),
                "bennet_price_share_of_continuing_pct": float(
                    arm_out["tot_price_eff"] / (arm_out["tot_vol_eff"] + arm_out["tot_price_eff"]) * 100.0
                ),
                "bennet_volume_share_of_continuing_pct": float(
                    arm_out["tot_vol_eff"] / (arm_out["tot_vol_eff"] + arm_out["tot_price_eff"]) * 100.0
                ),
                "p1_intensity_median": float(np.median(p1["intensity"])),
                "p1_intensity_p90": float(arm_out["nat_p90_int_1"]),
                "p1_intensity_p99": float(arm_out["nat_p99_int_1"]),
                "p1_acr_median": float(np.median(p1["acr"])),
                "p1_acr_p90": float(arm_out["nat_p90_acr_1"]),
                "p1_acr_p99": float(arm_out["nat_p99_acr_1"]),
                "p1_hhi_median": float(np.median(p1["hhi"])),
                "p1_hhi_p90": float(arm_out["nat_p90_hhi_1"]),
                "p1_hhi_p99": float(arm_out["nat_p99_hhi_1"]),
                "n_hospitals_z_int_gt_2_2024": int(np.sum(p1["z_int"] > 2.0)),
                "n_hospitals_hhi_gt_2500_2024": int(np.sum(p1["hhi"] >= 2500.0)),
            },
            "bennet_crosswalk_adjusted": bennet_crosswalk_adjusted,
            "top_drgs_by_abs_dc": top_drgs_by_abs_dc,
            "top_drgs_by_spend_2024": top_drgs_by_spend_2024,
            "state_summaries_2024": state_summaries,
            "top_intensity_hospitals_2024": top_intensity_hospitals_2024,
            "top_concentrated_hospitals_2024": top_concentrated_hospitals_2024,
        },
    }

    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(
        f"  ARM64: {arm_med:.3f} ms ({receipt['timings']['arm64']['throughput_mrows_per_sec']} M rows/s) | "
        f"NEON-C: {neonc_med:.3f} ms | Scalar-C: {scalarc_med:.3f} ms | Python: {py_med:.3f} ms"
    )
    print(
        f"  CMS 2023->2024: ${arm_out['tot_c0']/1e9:.2f}B -> ${arm_out['tot_c1']/1e9:.2f}B "
        f"(dC=${(arm_out['tot_c1']-arm_out['tot_c0'])/1e9:+.3f}B: Price=${arm_out['tot_price_eff']/1e9:+.3f}B, "
        f"Vol=${arm_out['tot_vol_eff']/1e9:+.3f}B, Entry/Exit=${arm_out['tot_entry_exit']/1e9:+.3f}B)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
