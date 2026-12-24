"""Binary wire protocol for claimsbench-silicon (CBEN input v1 / CBOT output v1).

All payload sections are 16-byte aligned for 128-bit NEON FP64 vector loads (`ldp q`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

IN_MAGIC_VER = 0x000000014E454243  # "CBEN" + version 1
OUT_MAGIC_VER = 0x00000001544F4243  # "CBOT" + version 1

IN_HEADER_BYTES = 128
OUT_HEADER_BYTES = 192

MAX_ROWS = 10_000_000
MAX_PROVS = 1_000_000
MAX_SERVICES = 200_000
MAX_GROUPS = 10_000

# Deterministic exit codes shared identically across ARM64, Scalar-C, and NEON-C
EXIT_OK = 0
EXIT_BAD_ARGC = 1
EXIT_IO_ERROR = 2
EXIT_BAD_INPUT = 3
EXIT_OUT_OPEN_OR_ALIAS = 4
EXIT_OUT_WRITE_ERROR = 5
EXIT_ALLOC_ERROR = 6
EXIT_NUMERICAL_DEGENERACY = 11


def align16(n: int) -> int:
    return (n + 15) & ~15


@dataclass(frozen=True)
class PeriodOffsets:
    prov_offsets: int
    prov_group: int
    svc_id: int
    q: int
    p_alw: int
    p_sub: int
    p_med: int
    end: int


def compute_period_layout(base: int, n_prov: int, n_rows: int) -> PeriodOffsets:
    off = base
    prov_offsets = off
    off += align16((n_prov + 1) * 4)
    prov_group = off
    off += align16(n_prov * 4)
    svc_id = off
    off += align16(n_rows * 4)
    q = off
    off += align16(n_rows * 8)
    p_alw = off
    off += align16(n_rows * 8)
    p_sub = off
    off += align16(n_rows * 8)
    p_med = off
    off += align16(n_rows * 8)
    return PeriodOffsets(
        prov_offsets=prov_offsets,
        prov_group=prov_group,
        svc_id=svc_id,
        q=q,
        p_alw=p_alw,
        p_sub=p_sub,
        p_med=p_med,
        end=off,
    )


def compute_input_layout(
    n_prov_0: int, n_rows_0: int, n_prov_1: int, n_rows_1: int
) -> tuple[PeriodOffsets, PeriodOffsets, int]:
    p0 = compute_period_layout(IN_HEADER_BYTES, n_prov_0, n_rows_0)
    p1 = compute_period_layout(p0.end, n_prov_1, n_rows_1)
    return p0, p1, p1.end


def compute_output_size(n_prov_0: int, n_prov_1: int, n_services: int, n_groups: int) -> int:
    n_f64 = 9 * n_prov_0 + 10 * n_prov_1 + 10 * n_services + 21 * n_groups
    return OUT_HEADER_BYTES + n_f64 * 8


def _pad16(buf: bytes) -> bytes:
    rem = len(buf) & 15
    return buf if rem == 0 else buf + b"\x00" * (16 - rem)


def pack_input_binary(
    *,
    p0_offsets: np.ndarray,
    p0_groups: np.ndarray,
    p0_svc_id: np.ndarray,
    p0_q: np.ndarray,
    p0_p_alw: np.ndarray,
    p0_p_sub: np.ndarray,
    p0_p_med: np.ndarray,
    p1_offsets: np.ndarray,
    p1_groups: np.ndarray,
    p1_svc_id: np.ndarray,
    p1_q: np.ndarray,
    p1_p_alw: np.ndarray,
    p1_p_sub: np.ndarray,
    p1_p_med: np.ndarray,
    n_services: int,
    n_groups: int,
    year_0: int = 2023,
    year_1: int = 2024,
    flags: int = 0,
) -> bytes:
    n_prov_0 = int(len(p0_groups))
    n_prov_1 = int(len(p1_groups))
    n_rows_0 = int(len(p0_q))
    n_rows_1 = int(len(p1_q))

    hdr = struct.pack(
        "<16Q",
        IN_MAGIC_VER,
        n_rows_0,
        n_rows_1,
        n_prov_0,
        n_prov_1,
        n_services,
        n_groups,
        year_0,
        year_1,
        flags,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert len(hdr) == IN_HEADER_BYTES
    parts = [
        hdr,
        _pad16(np.ascontiguousarray(p0_offsets, dtype="<u4").tobytes()),
        _pad16(np.ascontiguousarray(p0_groups, dtype="<u4").tobytes()),
        _pad16(np.ascontiguousarray(p0_svc_id, dtype="<u4").tobytes()),
        _pad16(np.ascontiguousarray(p0_q, dtype="<f8").tobytes()),
        _pad16(np.ascontiguousarray(p0_p_alw, dtype="<f8").tobytes()),
        _pad16(np.ascontiguousarray(p0_p_sub, dtype="<f8").tobytes()),
        _pad16(np.ascontiguousarray(p0_p_med, dtype="<f8").tobytes()),
        _pad16(np.ascontiguousarray(p1_offsets, dtype="<u4").tobytes()),
        _pad16(np.ascontiguousarray(p1_groups, dtype="<u4").tobytes()),
        _pad16(np.ascontiguousarray(p1_svc_id, dtype="<u4").tobytes()),
        _pad16(np.ascontiguousarray(p1_q, dtype="<f8").tobytes()),
        _pad16(np.ascontiguousarray(p1_p_alw, dtype="<f8").tobytes()),
        _pad16(np.ascontiguousarray(p1_p_sub, dtype="<f8").tobytes()),
        _pad16(np.ascontiguousarray(p1_p_med, dtype="<f8").tobytes()),
    ]
    blob = b"".join(parts)
    _, _, expected = compute_input_layout(n_prov_0, n_rows_0, n_prov_1, n_rows_1)
    assert len(blob) == expected
    return blob


def unpack_input_binary(raw: bytes) -> dict:
    if len(raw) < IN_HEADER_BYTES:
        raise ValueError("Input file shorter than 128-byte header")
    fields = struct.unpack_from("<16Q", raw, 0)
    if fields[0] != IN_MAGIC_VER:
        raise ValueError(f"Bad input magic/version: {fields[0]:#x}")
    n_rows_0, n_rows_1, n_prov_0, n_prov_1, n_services, n_groups, year_0, year_1, flags = fields[1:10]
    p0_l, p1_l, expected = compute_input_layout(n_prov_0, n_rows_0, n_prov_1, n_rows_1)
    if len(raw) != expected:
        raise ValueError(f"Input file size mismatch: got {len(raw)}, expected {expected}")

    def _read_period(lay: PeriodOffsets, n_p: int, n_r: int) -> dict:
        return {
            "prov_offsets": np.frombuffer(raw, dtype="<u4", count=n_p + 1, offset=lay.prov_offsets).copy(),
            "prov_group": np.frombuffer(raw, dtype="<u4", count=n_p, offset=lay.prov_group).copy(),
            "svc_id": np.frombuffer(raw, dtype="<u4", count=n_r, offset=lay.svc_id).copy(),
            "q": np.frombuffer(raw, dtype="<f8", count=n_r, offset=lay.q).copy(),
            "p_alw": np.frombuffer(raw, dtype="<f8", count=n_r, offset=lay.p_alw).copy(),
            "p_sub": np.frombuffer(raw, dtype="<f8", count=n_r, offset=lay.p_sub).copy(),
            "p_med": np.frombuffer(raw, dtype="<f8", count=n_r, offset=lay.p_med).copy(),
        }

    return {
        "n_rows_0": n_rows_0,
        "n_rows_1": n_rows_1,
        "n_prov_0": n_prov_0,
        "n_prov_1": n_prov_1,
        "n_services": n_services,
        "n_groups": n_groups,
        "year_0": year_0,
        "year_1": year_1,
        "flags": flags,
        "p0": _read_period(p0_l, n_prov_0, n_rows_0),
        "p1": _read_period(p1_l, n_prov_1, n_rows_1),
    }


def unpack_output_binary(raw: bytes) -> dict:
    if len(raw) < OUT_HEADER_BYTES:
        raise ValueError("Output file shorter than 192-byte header")
    hdr_u64 = struct.unpack_from("<8Q", raw, 0)
    if hdr_u64[0] != OUT_MAGIC_VER:
        raise ValueError(f"Bad output magic/version: {hdr_u64[0]:#x}")
    n_prov_0, n_prov_1, n_services, n_groups, cntvct_ticks, cntfrq_hz, compute_ns = hdr_u64[1:8]
    hdr_f64 = struct.unpack_from("<15d", raw, 64)
    n_common_svc = struct.unpack_from("<Q", raw, 184)[0]

    expected = compute_output_size(n_prov_0, n_prov_1, n_services, n_groups)
    if len(raw) != expected:
        raise ValueError(f"Output file size mismatch: got {len(raw)}, expected {expected}")

    arr = np.frombuffer(raw, dtype="<f8", offset=OUT_HEADER_BYTES).copy()
    pos = 0

    def take(n: int) -> np.ndarray:
        nonlocal pos
        sl = arr[pos : pos + n]
        pos += n
        return sl

    p0_names = ["Q", "C", "C_std", "intensity", "hhi", "acr", "mcr", "z_int", "z_acr"]
    p0 = {name: take(n_prov_0) for name in p0_names}

    p1_names = ["Q", "C", "C_std", "intensity", "hhi", "acr", "mcr", "z_int", "z_acr", "z_hhi"]
    p1 = {name: take(n_prov_1) for name in p1_names}

    svc_names = ["Q0", "C0", "p0", "Q1", "C1", "p1", "dC", "vol_eff", "price_eff", "entry_exit"]
    svc = {name: take(n_services) for name in svc_names}

    grp_names = [
        "Q0",
        "C0",
        "Q1",
        "C1",
        "dC",
        "vol_eff",
        "price_eff",
        "entry_exit",
        "count_1",
        "int_mean_1",
        "int_var_1",
        "int_p90_1",
        "int_p99_1",
        "acr_mean_1",
        "acr_var_1",
        "acr_p90_1",
        "acr_p99_1",
        "hhi_mean_1",
        "hhi_var_1",
        "hhi_p90_1",
        "hhi_p99_1",
    ]
    grp = {name: take(n_groups) for name in grp_names}
    assert pos == len(arr)

    return {
        "n_prov_0": n_prov_0,
        "n_prov_1": n_prov_1,
        "n_services": n_services,
        "n_groups": n_groups,
        "cntvct_ticks": cntvct_ticks,
        "cntfrq_hz": cntfrq_hz,
        "compute_ns": compute_ns,
        "tot_c0": hdr_f64[0],
        "tot_c1": hdr_f64[1],
        "tot_vol_eff": hdr_f64[2],
        "tot_price_eff": hdr_f64[3],
        "tot_entry_exit": hdr_f64[4],
        "nat_p90_acr_1": hdr_f64[5],
        "nat_p99_acr_1": hdr_f64[6],
        "nat_p90_int_1": hdr_f64[7],
        "nat_p99_int_1": hdr_f64[8],
        "nat_p90_hhi_1": hdr_f64[9],
        "nat_p99_hhi_1": hdr_f64[10],
        "tot_sub_0": hdr_f64[11],
        "tot_sub_1": hdr_f64[12],
        "tot_med_0": hdr_f64[13],
        "tot_med_1": hdr_f64[14],
        "n_common_svc": n_common_svc,
        "p0": p0,
        "p1": p1,
        "svc": svc,
        "grp": grp,
    }
