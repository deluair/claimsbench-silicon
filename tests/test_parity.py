"""Strict FP64 parity, Bennet identity, and deterministic adversarial safety test suite."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import os
import pathlib
import resource
import signal
import struct
import subprocess

import numpy as np
import pytest

from baselines.oracle import run_oracle, run_oracle_from_file
from silicon.arm64 import Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.protocol import (
    EXIT_ALLOC_ERROR,
    EXIT_BAD_ARGC,
    EXIT_BAD_INPUT,
    EXIT_IO_ERROR,
    EXIT_NUMERICAL_DEGENERACY,
    EXIT_OK,
    EXIT_OUT_OPEN_OR_ALIAS,
    EXIT_OUT_WRITE_ERROR,
    IN_HEADER_BYTES,
    MAX_ROWS,
    pack_input_binary,
    unpack_input_binary,
    unpack_output_binary,
)
from silicon.runtime_helpers import emit_exit, emit_mmap_anon

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CMS_BIN = REPO_ROOT / "data" / "cms_inpatient_2023_2024.bin"

NATIVE_BINS = [
    ("arm64", REPO_ROOT / "dist" / "claimsbench_arm64"),
    ("neon_c", REPO_ROOT / "build" / "claimsbench_c_simd"),
    ("scalar_c", REPO_ROOT / "build" / "claimsbench_c"),
]


def _make_valid_synthetic_input(
    *,
    p0_q: list[float] | None = None,
    p0_alw: list[float] | None = None,
    p0_sub: list[float] | None = None,
    p0_med: list[float] | None = None,
    p0_svc: list[int] | None = None,
    p0_off: list[int] | None = None,
    p0_grp: list[int] | None = None,
    p1_q: list[float] | None = None,
    p1_alw: list[float] | None = None,
    p1_sub: list[float] | None = None,
    p1_med: list[float] | None = None,
    p1_svc: list[int] | None = None,
    p1_off: list[int] | None = None,
    p1_grp: list[int] | None = None,
    n_services: int = 5,
    n_groups: int = 3,
) -> bytes:
    # Default: 2 providers in period 0 (rows: 3, 2), 3 providers in period 1 (rows: 5, 1, 2)
    # Exercises NEON 4-wide, 2-wide, 1-tail, entering service, exiting service, and empty group!
    return pack_input_binary(
        p0_offsets=np.array(p0_off if p0_off is not None else [0, 3, 5], dtype="<u4"),
        p0_groups=np.array(p0_grp if p0_grp is not None else [0, 1], dtype="<u4"),
        p0_svc_id=np.array(p0_svc if p0_svc is not None else [0, 1, 3, 1, 2], dtype="<u4"),
        p0_q=np.array(p0_q if p0_q is not None else [12.0, 25.0, 11.0, 18.0, 30.0], dtype="<f8"),
        p0_p_alw=np.array(
            p0_alw if p0_alw is not None else [10000.0, 15000.0, 22000.0, 14000.0, 8000.0], dtype="<f8"
        ),
        p0_p_sub=np.array(
            p0_sub if p0_sub is not None else [45000.0, 60000.0, 95000.0, 52000.0, 31000.0], dtype="<f8"
        ),
        p0_p_med=np.array(
            p0_med if p0_med is not None else [8500.0, 12500.0, 19000.0, 11800.0, 0.0], dtype="<f8"
        ),
        p1_offsets=np.array(p1_off if p1_off is not None else [0, 5, 6, 8], dtype="<u4"),
        p1_groups=np.array(p1_grp if p1_grp is not None else [0, 0, 1], dtype="<u4"),
        p1_svc_id=np.array(p1_svc if p1_svc is not None else [0, 1, 2, 3, 4, 1, 0, 4], dtype="<u4"),
        p1_q=np.array(
            p1_q if p1_q is not None else [15.0, 20.0, 11.0, 14.0, 13.0, 22.0, 17.0, 19.0], dtype="<f8"
        ),
        p1_p_alw=np.array(
            p1_alw
            if p1_alw is not None
            else [10500.0, 16000.0, 8500.0, 21000.0, 12000.0, 15500.0, 9800.0, 13000.0],
            dtype="<f8",
        ),
        p1_p_sub=np.array(
            p1_sub
            if p1_sub is not None
            else [48000.0, 65000.0, 35000.0, 92000.0, 50000.0, 62000.0, 41000.0, 55000.0],
            dtype="<f8",
        ),
        p1_p_med=np.array(
            p1_med
            if p1_med is not None
            else [9000.0, 13500.0, 7000.0, 18000.0, 10200.0, 13000.0, 8200.0, 11000.0],
            dtype="<f8",
        ),
        n_services=n_services,
        n_groups=n_groups,
    )


def _assert_outputs_match(a: dict, b: dict, *, tol_rel: float = 1e-12, tol_ratio_abs: float = 1e-12) -> None:
    assert a["n_prov_0"] == b["n_prov_0"]
    assert a["n_prov_1"] == b["n_prov_1"]
    assert a["n_services"] == b["n_services"]
    assert a["n_groups"] == b["n_groups"]
    assert a["n_common_svc"] == b["n_common_svc"]

    for k in (
        "tot_c0",
        "tot_c1",
        "tot_vol_eff",
        "tot_price_eff",
        "tot_entry_exit",
        "nat_p90_acr_1",
        "nat_p99_acr_1",
        "nat_p90_int_1",
        "nat_p99_int_1",
        "nat_p90_hhi_1",
        "nat_p99_hhi_1",
        "tot_sub_0",
        "tot_sub_1",
        "tot_med_0",
        "tot_med_1",
    ):
        err = abs(a[k] - b[k]) / max(abs(b[k]), 1.0)
        assert err < tol_rel, f"Header {k} mismatch: {a[k]} vs {b[k]} (rel={err:.3e})"

    ratio_keys = {
        "intensity",
        "acr",
        "mcr",
        "hhi",
        "z_int",
        "z_acr",
        "z_hhi",
        "int_mean_1",
        "int_var_1",
        "int_p90_1",
        "int_p99_1",
        "acr_mean_1",
        "acr_var_1",
        "acr_p90_1",
        "acr_p99_1",
        "hhi_mean_1",
        "hhi_p90_1",
        "hhi_p99_1",
    }
    for sec in ("p0", "p1", "svc", "grp"):
        for k in b[sec]:
            av, bv = a[sec][k], b[sec][k]
            assert np.isfinite(av).all(), f"Non-finite values in {sec}.{k}"
            diff = np.abs(av - bv)
            rel = float(np.max(diff / np.maximum(np.abs(bv), 1.0)))
            assert rel < tol_rel, f"{sec}.{k} rel err {rel:.3e} >= {tol_rel:.3e}"
            if k in ratio_keys:
                scale = 10000.0 if k.startswith("hhi") else 1.0
                mabs = float(np.max(diff)) / scale
                assert mabs < tol_ratio_abs, f"{sec}.{k} scaled abs err {mabs:.3e} >= {tol_ratio_abs:.3e}"


def test_cms_full_dataset_parity_and_bennet_identity(tmp_path: pathlib.Path) -> None:
    ora = run_oracle_from_file(CMS_BIN)
    results = {}
    raw_outputs = {}
    for name, bin_path in NATIVE_BINS:
        out_p = tmp_path / f"out_{name}.bin"
        proc = subprocess.run([str(bin_path), str(CMS_BIN), str(out_p)], capture_output=True)
        assert proc.returncode == EXIT_OK, f"{name} failed with rc={proc.returncode}"
        raw_bytes = out_p.read_bytes()
        raw_outputs[name] = raw_bytes
        out = unpack_output_binary(raw_bytes)
        assert out["cntfrq_hz"] > 0 and out["compute_ns"] > 0
        _assert_outputs_match(out, ora, tol_rel=1e-12, tol_ratio_abs=1e-12)

        # Verify exact Bennet midpoint price-volume identity across EVERY MS-DRG and EVERY State
        for sec in ("svc", "grp"):
            d = out[sec]
            lhs = d["vol_eff"] + d["price_eff"] + d["entry_exit"]
            rhs = d["dC"]
            scale = np.maximum(np.abs(d["C0"]) + np.abs(d["C1"]), 1.0)
            rel_id = float(np.max(np.abs(lhs - rhs) / scale))
            assert rel_id < 1e-14, f"{name} {sec} Bennet identity residual {rel_id:.3e}"

        # National total identity: tot_c1 - tot_c0 == tot_vol_eff + tot_price_eff + tot_entry_exit
        nat_res = abs(
            (out["tot_vol_eff"] + out["tot_price_eff"] + out["tot_entry_exit"])
            - (out["tot_c1"] - out["tot_c0"])
        ) / max(abs(out["tot_c1"]), 1.0)
        assert nat_res < 1e-14, f"{name} national Bennet residual {nat_res:.3e}"

        # HHI bounds check: 0 < HHI_p <= 10,000 (+1e-9 FP tolerance)
        assert float(np.min(out["p1"]["hhi"])) > 0.0
        assert float(np.max(out["p1"]["hhi"])) <= 10000.0 + 1e-9
        results[name] = out

    # Require exact BITWISE IDENTITY between ARM64 and NEON-C (all bytes outside timer fields [40:64])
    arm_payload = raw_outputs["arm64"][:40] + raw_outputs["arm64"][64:]
    neonc_payload = raw_outputs["neon_c"][:40] + raw_outputs["neon_c"][64:]
    assert arm_payload == neonc_payload, "ARM64 and NEON-C outputs are NOT bit-for-bit identical!"


def test_raw_csv_cross_check_and_suppression_rules() -> None:
    """Independently cross-check raw CMS .csv.gz files against the binary dataset and oracle."""
    ora = run_oracle_from_file(CMS_BIN)
    for rel, key_tot, key_sub, key_med in [
        ("data/raw/MUP_INP_RY25_P03_V10_DY23_PrvSvc.csv.gz", "tot_c0", "tot_sub_0", "tot_med_0"),
        ("data/raw/MUP_INP_RY26_P03_V10_DY24_PrvSvc.csv.gz", "tot_c1", "tot_sub_1", "tot_med_1"),
    ]:
        raw_text = gzip.decompress((REPO_ROOT / rel).read_bytes()).decode("cp1252")
        tot_alw = tot_sub = tot_med = 0.0
        min_q = float("inf")
        for row in csv.DictReader(io.StringIO(raw_text)):
            q = float(row["Tot_Dschrgs"])
            min_q = min(min_q, q)
            tot_alw += q * float(row["Avg_Tot_Pymt_Amt"])
            tot_sub += q * float(row["Avg_Submtd_Cvrd_Chrg"])
            tot_med += q * float(row["Avg_Mdcr_Pymt_Amt"])
        assert min_q == 11.0, f"CMS <11 suppression floor violated in {rel}: {min_q}"
        assert abs(ora[key_tot] - tot_alw) / tot_alw < 1e-14
        assert abs(ora[key_sub] - tot_sub) / tot_sub < 1e-14
        assert abs(ora[key_med] - tot_med) / tot_med < 1e-14


@pytest.mark.parametrize("name,bin_path", NATIVE_BINS)
def test_edge_cases_valid(name: str, bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    # 1. Mixed edge case: empty group 2, entering svc 4, p_med=0, row counts 1, 2, 3, 5
    blob = _make_valid_synthetic_input()
    inp = tmp_path / "edge.bin"
    out = tmp_path / f"edge_out_{name}.bin"
    inp.write_bytes(blob)
    proc = subprocess.run([str(bin_path), str(inp), str(out)], capture_output=True)
    assert proc.returncode == EXIT_OK
    _assert_outputs_match(unpack_output_binary(out.read_bytes()), run_oracle(unpack_input_binary(blob)))

    # 2. Minimal 1x1x1x1 universe (HHI = 10000, Intensity = 1, Z = 0)
    blob1 = _make_valid_synthetic_input(
        p0_off=[0, 1], p0_grp=[0], p0_svc=[0], p0_q=[11.0], p0_alw=[1000.0], p0_sub=[4000.0], p0_med=[0.0],
        p1_off=[0, 1], p1_grp=[0], p1_svc=[0], p1_q=[13.0], p1_alw=[1200.0], p1_sub=[5000.0], p1_med=[900.0],
        n_services=1, n_groups=1,
    )
    inp1 = tmp_path / "min1.bin"
    out1 = tmp_path / f"min1_out_{name}.bin"
    inp1.write_bytes(blob1)
    proc1 = subprocess.run([str(bin_path), str(inp1), str(out1)], capture_output=True)
    assert proc1.returncode == EXIT_OK
    res1 = unpack_output_binary(out1.read_bytes())
    assert abs(res1["p1"]["hhi"][0] - 10000.0) < 1e-12
    assert abs(res1["p1"]["intensity"][0] - 1.0) < 1e-15
    assert res1["p1"]["z_int"][0] == 0.0
    assert res1["p0"]["mcr"][0] == 0.0
    _assert_outputs_match(res1, run_oracle(unpack_input_binary(blob1)))


@pytest.mark.parametrize("name,bin_path", NATIVE_BINS)
def test_deterministic_exit_codes_adversarial(
    name: str, bin_path: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    valid_blob = _make_valid_synthetic_input()
    valid_in = tmp_path / "valid.bin"
    valid_in.write_bytes(valid_blob)
    orig_sha = hashlib.sha256(valid_blob).hexdigest()
    dummy_out = tmp_path / f"dummy_{name}.bin"

    # EXIT_BAD_ARGC (1)
    for argv in ([str(bin_path)], [str(bin_path), str(valid_in)], [str(bin_path), "a", "b", "c"]):
        assert subprocess.run(argv, capture_output=True).returncode == EXIT_BAD_ARGC

    # EXIT_IO_ERROR (2): missing input, short < 128 B input
    assert (
        subprocess.run([str(bin_path), str(tmp_path / "nope.bin"), str(dummy_out)], capture_output=True).returncode
        == EXIT_IO_ERROR
    )
    short_in = tmp_path / "short.bin"
    short_in.write_bytes(b"\x00" * 64)
    assert (
        subprocess.run([str(bin_path), str(short_in), str(dummy_out)], capture_output=True).returncode
        == EXIT_IO_ERROR
    )

    # EXIT_OUT_OPEN_OR_ALIAS (4): exact path, symlink, hardlink, unwritable dir
    assert subprocess.run([str(bin_path), str(valid_in), str(valid_in)], capture_output=True).returncode == EXIT_OUT_OPEN_OR_ALIAS
    sym_out = tmp_path / f"sym_{name}.bin"
    sym_out.symlink_to(valid_in)
    assert subprocess.run([str(bin_path), str(valid_in), str(sym_out)], capture_output=True).returncode == EXIT_OUT_OPEN_OR_ALIAS
    hl_out = tmp_path / f"hl_{name}.bin"
    os.link(valid_in, hl_out)
    assert subprocess.run([str(bin_path), str(valid_in), str(hl_out)], capture_output=True).returncode == EXIT_OUT_OPEN_OR_ALIAS
    # Confirm aliasing guards NEVER truncated the input file!
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha
    assert (
        subprocess.run(
            [str(bin_path), str(valid_in), str(tmp_path / "no_such_dir" / "out.bin")], capture_output=True
        ).returncode
        == EXIT_OUT_OPEN_OR_ALIAS
    )

    # EXIT_BAD_INPUT (3): bad magic, bounds, truncated, trailing bytes, unsorted/dup keys, NaN, ±Inf, <=0
    bad_cases: list[tuple[str, bytes]] = []

    b_magic = bytearray(valid_blob)
    struct.pack_into("<Q", b_magic, 0, 0xDEADBEEF)
    bad_cases.append(("bad_magic", bytes(b_magic)))

    b_zero = bytearray(valid_blob)
    struct.pack_into("<Q", b_zero, 8, 0)
    bad_cases.append(("zero_rows", bytes(b_zero)))

    b_ovf = bytearray(valid_blob)
    struct.pack_into("<Q", b_ovf, 8, MAX_ROWS + 1)
    bad_cases.append(("rows_over_max", bytes(b_ovf)))

    b_pn = bytearray(valid_blob)
    struct.pack_into("<Q", b_pn, 24, 999)
    bad_cases.append(("n_prov_gt_n_rows", bytes(b_pn)))

    bad_cases.append(("truncated_payload", valid_blob[:-16]))
    bad_cases.append(("trailing_garbage", valid_blob + b"\x00" * 16))

    # Bad prov_offsets (offsets[0] != 0)
    b_off = bytearray(valid_blob)
    struct.pack_into("<I", b_off, IN_HEADER_BYTES, 1)
    bad_cases.append(("bad_offset0", bytes(b_off)))

    # Unsorted, duplicate, out-of-bounds keys in BOTH Period 0 and Period 1
    bad_cases.append(("p0_unsorted_svc", _make_valid_synthetic_input(p0_svc=[3, 1, 0, 1, 2])))
    bad_cases.append(("p0_dup_svc", _make_valid_synthetic_input(p0_svc=[0, 1, 1, 1, 2])))
    bad_cases.append(("p0_oob_svc", _make_valid_synthetic_input(p0_svc=[0, 1, 99, 1, 2])))
    bad_cases.append(("p0_oob_grp", _make_valid_synthetic_input(p0_grp=[0, 99])))
    bad_cases.append(("p1_bad_off", _make_valid_synthetic_input(p1_off=[0, 6, 5, 8])))
    bad_cases.append(("p1_unsorted_svc", _make_valid_synthetic_input(p1_svc=[0, 3, 2, 1, 4, 1, 0, 4])))
    bad_cases.append(("p1_dup_svc", _make_valid_synthetic_input(p1_svc=[0, 1, 1, 3, 4, 1, 0, 4])))
    bad_cases.append(("p1_oob_svc", _make_valid_synthetic_input(p1_svc=[0, 1, 2, 3, 99, 1, 0, 4])))
    bad_cases.append(("p1_oob_grp", _make_valid_synthetic_input(p1_grp=[0, 0, 99])))

    # Non-finite & non-positive floats: NaN, +Inf, -Inf, 0.0, -0.0, -5.0 in Period 0 AND Period 1
    for tag, bad_val in [
        ("nan", float("nan")),
        ("pos_inf", float("inf")),
        ("neg_inf", float("-inf")),
        ("zero", 0.0),
        ("neg_zero", -0.0),
        ("neg", -5.0),
    ]:
        bad_cases.append((f"p0_q_{tag}", _make_valid_synthetic_input(p0_q=[bad_val, 25.0, 11.0, 18.0, 30.0])))
        bad_cases.append((f"p0_alw_{tag}", _make_valid_synthetic_input(p0_alw=[bad_val, 15000.0, 22000.0, 14000.0, 8000.0])))
        bad_cases.append((f"p0_sub_{tag}", _make_valid_synthetic_input(p0_sub=[bad_val, 60000.0, 95000.0, 52000.0, 31000.0])))
        bad_cases.append((f"p1_q_{tag}", _make_valid_synthetic_input(p1_q=[bad_val, 20.0, 11.0, 14.0, 13.0, 22.0, 17.0, 19.0])))
        bad_cases.append((f"p1_alw_{tag}", _make_valid_synthetic_input(p1_alw=[bad_val, 16000.0, 8500.0, 21000.0, 12000.0, 15500.0, 9800.0, 13000.0])))
        bad_cases.append((f"p1_sub_{tag}", _make_valid_synthetic_input(p1_sub=[bad_val, 65000.0, 35000.0, 92000.0, 50000.0, 62000.0, 41000.0, 55000.0])))
    for tag, bad_val in [("nan", float("nan")), ("pos_inf", float("inf")), ("neg_inf", float("-inf")), ("neg", -1.0)]:
        bad_cases.append((f"p0_med_{tag}", _make_valid_synthetic_input(p0_med=[bad_val, 12500.0, 19000.0, 11800.0, 0.0])))
        bad_cases.append((f"p1_med_{tag}", _make_valid_synthetic_input(p1_med=[bad_val, 13500.0, 7000.0, 18000.0, 10200.0, 13000.0, 8200.0, 11000.0])))

    for tag, payload in bad_cases:
        p = tmp_path / f"bad_{tag}.bin"
        p.write_bytes(payload)
        rc = subprocess.run([str(bin_path), str(p), str(dummy_out)], capture_output=True).returncode
        assert rc == EXIT_BAD_INPUT, f"{name} case {tag}: expected rc={EXIT_BAD_INPUT}, got {rc}"

    # EXIT_OUT_WRITE_ERROR (5): enforce RLIMIT_FSIZE=16 with SIGXFSZ ignored so write() fails cleanly with EFBIG
    def _limit_fsize() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (16, 16))

    rc_w = subprocess.run(
        [str(bin_path), str(valid_in), str(tmp_path / f"fsize_{name}.bin")],
        preexec_fn=_limit_fsize,
        capture_output=True,
    ).returncode
    assert rc_w == EXIT_OUT_WRITE_ERROR, f"{name} write-limit test expected rc={EXIT_OUT_WRITE_ERROR}, got {rc_w}"

    # EXIT_NUMERICAL_DEGENERACY (11): provider underflow/overflow + national/service/Bennet aggregate overflow
    for tag, qv, pv in [("underflow_zero_denom", 1e-200, 1e-200), ("overflow_inf", 1e200, 1e200)]:
        blob_d = _make_valid_synthetic_input(
            p0_off=[0, 1], p0_grp=[0], p0_svc=[0], p0_q=[qv], p0_alw=[pv], p0_sub=[4000.0], p0_med=[0.0],
            p1_off=[0, 1], p1_grp=[0], p1_svc=[0], p1_q=[13.0], p1_alw=[1200.0], p1_sub=[5000.0], p1_med=[900.0],
            n_services=1, n_groups=1,
        )
        p = tmp_path / f"degen_{tag}.bin"
        p.write_bytes(blob_d)
        rc = subprocess.run([str(bin_path), str(p), str(dummy_out)], capture_output=True).returncode
        assert rc == EXIT_NUMERICAL_DEGENERACY, f"{name} case {tag}: expected rc={EXIT_NUMERICAL_DEGENERACY}, got {rc}"

    # Regression test (Astra audit #2): 5 providers with q=11 and submitted charges 4e306 ->
    # per-provider 4.4e307 is finite, but national tot_sub = 2.2e308 overflows to +Inf -> MUST exit 11!
    agg_sub_ovf = _make_valid_synthetic_input(
        p0_off=[0, 1, 2, 3, 4, 5],
        p0_grp=[0, 0, 0, 0, 0],
        p0_svc=[0, 0, 0, 0, 0],
        p0_q=[11.0] * 5,
        p0_alw=[1000.0] * 5,
        p0_sub=[4e306] * 5,
        p0_med=[800.0] * 5,
        p1_off=[0, 1],
        p1_grp=[0],
        p1_svc=[0],
        p1_q=[11.0],
        p1_alw=[1000.0],
        p1_sub=[4000.0],
        p1_med=[800.0],
        n_services=1,
        n_groups=1,
    )
    p_sub_ovf = tmp_path / f"degen_nat_sub_ovf_{name}.bin"
    p_sub_ovf.write_bytes(agg_sub_ovf)
    rc_sub = subprocess.run([str(bin_path), str(p_sub_ovf), str(dummy_out)], capture_output=True).returncode
    assert rc_sub == EXIT_NUMERICAL_DEGENERACY, f"{name} national sub overflow expected 11, got {rc_sub}"

    # Aggregate service/group allowed-spend overflow across 5 providers (each 4.4e307 finite -> svc_C = +Inf -> exit 11)
    agg_alw_ovf = _make_valid_synthetic_input(
        p0_off=[0, 1, 2, 3, 4, 5],
        p0_grp=[0, 0, 0, 0, 0],
        p0_svc=[0, 0, 0, 0, 0],
        p0_q=[11.0] * 5,
        p0_alw=[4e306] * 5,
        p0_sub=[4e306] * 5,
        p0_med=[1000.0] * 5,
        p1_off=[0, 1],
        p1_grp=[0],
        p1_svc=[0],
        p1_q=[11.0],
        p1_alw=[1000.0],
        p1_sub=[4000.0],
        p1_med=[800.0],
        n_services=1,
        n_groups=1,
    )
    p_alw_ovf = tmp_path / f"degen_svc_alw_ovf_{name}.bin"
    p_alw_ovf.write_bytes(agg_alw_ovf)
    rc_alw = subprocess.run([str(bin_path), str(p_alw_ovf), str(dummy_out)], capture_output=True).returncode
    assert rc_alw == EXIT_NUMERICAL_DEGENERACY, f"{name} service alw overflow expected 11, got {rc_alw}"


def test_alloc_failure_exit_6(tmp_path: pathlib.Path) -> None:
    """Directly exercise emit_mmap_anon's XNU ENOMEM carry-set path -> deterministic exit code 6."""
    asm = Arm64Asm()
    asm.label("_start")
    asm.mov_imm64(1, 1 << 62)  # unmappable size -> XNU SYS_mmap returns ENOMEM (carry set)
    emit_mmap_anon(asm, 1, 0, err_code=EXIT_ALLOC_ERROR)
    emit_exit(asm, 0)
    machine_bytes, code_len = asm.assemble()
    probe_bin = tmp_path / "mmap_err6_probe"
    emit_macho_arm64(machine_bytes, code_len, probe_bin, identifier="mmap_err6_probe")
    rc = subprocess.run([str(probe_bin)], capture_output=True).returncode
    assert rc == EXIT_ALLOC_ERROR, f"emit_mmap_anon ENOMEM probe expected rc={EXIT_ALLOC_ERROR}, got {rc}"
