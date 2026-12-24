"""Independent NumPy/Pandas reference oracle for claimsbench-silicon.

Computes all Medicare claims benchmarking metrics independently from the raw
binary payload using vectorized NumPy/Pandas operations (no shared math code
with the ARM64 or C kernels).
"""

from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd

from silicon.protocol import unpack_input_binary


def _compute_period_oracle(
    period: dict[str, np.ndarray],
    n_prov: int,
    n_services: int,
    n_groups: int,
    include_hhi_group_stats: bool,
) -> dict:
    offsets = period["prov_offsets"]
    groups = period["prov_group"]
    svc_id = period["svc_id"]
    q = period["q"]
    p_alw = period["p_alw"]
    p_sub = period["p_sub"]
    p_med = period["p_med"]

    row_c_alw = q * p_alw
    row_c_sub = q * p_sub
    row_c_med = q * p_med

    # Service-level aggregates (national benchmark price p_bar_k)
    svc_Q = np.bincount(svc_id, weights=q, minlength=n_services).astype(np.float64)
    svc_C = np.bincount(svc_id, weights=row_c_alw, minlength=n_services).astype(np.float64)
    svc_p = np.zeros(n_services, dtype=np.float64)
    active_svc = svc_Q > 0.0
    svc_p[active_svc] = svc_C[active_svc] / svc_Q[active_svc]

    row_c_std = q * svc_p[svc_id]

    # Provider-level aggregates via np.add.reduceat over CSR offsets
    starts = offsets[:-1]
    prov_Q = np.add.reduceat(q, starts)
    prov_C = np.add.reduceat(row_c_alw, starts)
    prov_C_std = np.add.reduceat(row_c_std, starts)
    prov_C_sub = np.add.reduceat(row_c_sub, starts)
    prov_C_med = np.add.reduceat(row_c_med, starts)

    prov_intensity = prov_C / prov_C_std
    prov_acr = prov_C / prov_C_sub
    prov_mcr = prov_C_med / prov_C

    # Provider HHI = 10,000 * sum_k (c_{pk} / C_p)^2
    row_counts = np.diff(offsets)
    row_prov_C = np.repeat(prov_C, row_counts)
    row_share = row_c_alw / row_prov_C
    prov_hhi = 10000.0 * np.add.reduceat(row_share * row_share, starts)

    # Peer-group benchmarking using pandas groupby + numpy linear percentiles
    df = pd.DataFrame(
        {
            "grp": groups,
            "Q": prov_Q,
            "C": prov_C,
            "intensity": prov_intensity,
            "acr": prov_acr,
            "hhi": prov_hhi,
        }
    )

    grp_Q = np.bincount(groups, weights=prov_Q, minlength=n_groups).astype(np.float64)
    grp_C = np.bincount(groups, weights=prov_C, minlength=n_groups).astype(np.float64)
    grp_count = np.bincount(groups, minlength=n_groups).astype(np.float64)

    int_mean = np.zeros(n_groups, dtype=np.float64)
    int_var = np.zeros(n_groups, dtype=np.float64)
    int_p90 = np.zeros(n_groups, dtype=np.float64)
    int_p99 = np.zeros(n_groups, dtype=np.float64)

    acr_mean = np.zeros(n_groups, dtype=np.float64)
    acr_var = np.zeros(n_groups, dtype=np.float64)
    acr_p90 = np.zeros(n_groups, dtype=np.float64)
    acr_p99 = np.zeros(n_groups, dtype=np.float64)

    hhi_mean = np.zeros(n_groups, dtype=np.float64)
    hhi_var = np.zeros(n_groups, dtype=np.float64)
    hhi_p90 = np.zeros(n_groups, dtype=np.float64)
    hhi_p99 = np.zeros(n_groups, dtype=np.float64)

    for g, sub in df.groupby("grp", sort=True):
        gi = int(g)
        iv = sub["intensity"].to_numpy(dtype=np.float64)
        av = sub["acr"].to_numpy(dtype=np.float64)
        int_mean[gi] = float(np.mean(iv))
        int_var[gi] = float(np.var(iv, ddof=0))
        acr_mean[gi] = float(np.mean(av))
        acr_var[gi] = float(np.var(av, ddof=0))
        if include_hhi_group_stats:
            hv = sub["hhi"].to_numpy(dtype=np.float64)
            int_p90[gi], int_p99[gi] = np.percentile(iv, [90.0, 99.0], method="linear")
            acr_p90[gi], acr_p99[gi] = np.percentile(av, [90.0, 99.0], method="linear")
            hhi_mean[gi] = float(np.mean(hv))
            hhi_var[gi] = float(np.var(hv, ddof=0))
            hhi_p90[gi], hhi_p99[gi] = np.percentile(hv, [90.0, 99.0], method="linear")

    int_sd = np.sqrt(int_var)
    acr_sd = np.sqrt(acr_var)
    int_sd_g = int_sd[groups]
    acr_sd_g = acr_sd[groups]
    z_int = np.where(int_sd_g > 0.0, (prov_intensity - int_mean[groups]) / np.where(int_sd_g > 0.0, int_sd_g, 1.0), 0.0)
    z_acr = np.where(acr_sd_g > 0.0, (prov_acr - acr_mean[groups]) / np.where(acr_sd_g > 0.0, acr_sd_g, 1.0), 0.0)

    out_prov = {
        "Q": prov_Q,
        "C": prov_C,
        "C_std": prov_C_std,
        "intensity": prov_intensity,
        "hhi": prov_hhi,
        "acr": prov_acr,
        "mcr": prov_mcr,
        "z_int": z_int,
        "z_acr": z_acr,
    }
    if include_hhi_group_stats:
        hhi_sd = np.sqrt(hhi_var)
        hhi_sd_g = hhi_sd[groups]
        z_hhi = np.where(hhi_sd_g > 0.0, (prov_hhi - hhi_mean[groups]) / np.where(hhi_sd_g > 0.0, hhi_sd_g, 1.0), 0.0)
        out_prov["z_hhi"] = z_hhi

    res = {
        "svc_Q": svc_Q,
        "svc_C": svc_C,
        "svc_p": svc_p,
        "grp_Q": grp_Q,
        "grp_C": grp_C,
        "grp_count": grp_count,
        "prov": out_prov,
        "tot_C": float(np.sum(prov_C)),
        "tot_sub": float(np.sum(prov_C_sub)),
        "tot_med": float(np.sum(prov_C_med)),
    }
    if include_hhi_group_stats:
        nat_p90_acr, nat_p99_acr = np.percentile(prov_acr, [90.0, 99.0], method="linear")
        nat_p90_int, nat_p99_int = np.percentile(prov_intensity, [90.0, 99.0], method="linear")
        nat_p90_hhi, nat_p99_hhi = np.percentile(prov_hhi, [90.0, 99.0], method="linear")
        res.update(
            {
                "int_mean": int_mean,
                "int_var": int_var,
                "int_p90": int_p90,
                "int_p99": int_p99,
                "acr_mean": acr_mean,
                "acr_var": acr_var,
                "acr_p90": acr_p90,
                "acr_p99": acr_p99,
                "hhi_mean": hhi_mean,
                "hhi_var": hhi_var,
                "hhi_p90": hhi_p90,
                "hhi_p99": hhi_p99,
                "nat_p90_acr": float(nat_p90_acr),
                "nat_p99_acr": float(nat_p99_acr),
                "nat_p90_int": float(nat_p90_int),
                "nat_p99_int": float(nat_p99_int),
                "nat_p90_hhi": float(nat_p90_hhi),
                "nat_p99_hhi": float(nat_p99_hhi),
            }
        )
    return res


def _bennet_decompose(
    Q0: np.ndarray, C0: np.ndarray, Q1: np.ndarray, C1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p0 = np.where(Q0 > 0.0, C0 / np.where(Q0 > 0.0, Q0, 1.0), 0.0)
    p1 = np.where(Q1 > 0.0, C1 / np.where(Q1 > 0.0, Q1, 1.0), 0.0)
    both = (Q0 > 0.0) & (Q1 > 0.0)
    dC = C1 - C0
    vol_eff = np.where(both, 0.5 * (p1 + p0) * (Q1 - Q0), 0.0)
    price_eff = np.where(both, 0.5 * (Q1 + Q0) * (p1 - p0), 0.0)
    entry_exit = np.where(both, 0.0, dC)
    return p0, p1, dC, vol_eff, price_eff, entry_exit


def run_oracle(input_data: dict) -> dict:
    """Run independent NumPy/Pandas reference computation on unpacked CBEN data."""
    t0 = time.perf_counter()
    n_prov_0 = int(input_data["n_prov_0"])
    n_prov_1 = int(input_data["n_prov_1"])
    n_services = int(input_data["n_services"])
    n_groups = int(input_data["n_groups"])

    r0 = _compute_period_oracle(
        input_data["p0"], n_prov_0, n_services, n_groups, include_hhi_group_stats=False
    )
    r1 = _compute_period_oracle(
        input_data["p1"], n_prov_1, n_services, n_groups, include_hhi_group_stats=True
    )

    p0_s, p1_s, dC_s, vol_s, price_s, ee_s = _bennet_decompose(
        r0["svc_Q"], r0["svc_C"], r1["svc_Q"], r1["svc_C"]
    )
    _, _, dC_g, vol_g, price_g, ee_g = _bennet_decompose(
        r0["grp_Q"], r0["grp_C"], r1["grp_Q"], r1["grp_C"]
    )

    n_common_svc = int(np.sum((r0["svc_Q"] > 0.0) & (r1["svc_Q"] > 0.0)))
    elapsed_ns = int(round((time.perf_counter() - t0) * 1e9))

    return {
        "n_prov_0": n_prov_0,
        "n_prov_1": n_prov_1,
        "n_services": n_services,
        "n_groups": n_groups,
        "compute_ns": elapsed_ns,
        "tot_c0": r0["tot_C"],
        "tot_c1": r1["tot_C"],
        "tot_vol_eff": float(np.sum(vol_s)),
        "tot_price_eff": float(np.sum(price_s)),
        "tot_entry_exit": float(np.sum(ee_s)),
        "nat_p90_acr_1": r1["nat_p90_acr"],
        "nat_p99_acr_1": r1["nat_p99_acr"],
        "nat_p90_int_1": r1["nat_p90_int"],
        "nat_p99_int_1": r1["nat_p99_int"],
        "nat_p90_hhi_1": r1["nat_p90_hhi"],
        "nat_p99_hhi_1": r1["nat_p99_hhi"],
        "tot_sub_0": r0["tot_sub"],
        "tot_sub_1": r1["tot_sub"],
        "tot_med_0": r0["tot_med"],
        "tot_med_1": r1["tot_med"],
        "n_common_svc": n_common_svc,
        "p0": r0["prov"],
        "p1": r1["prov"],
        "svc": {
            "Q0": r0["svc_Q"],
            "C0": r0["svc_C"],
            "p0": p0_s,
            "Q1": r1["svc_Q"],
            "C1": r1["svc_C"],
            "p1": p1_s,
            "dC": dC_s,
            "vol_eff": vol_s,
            "price_eff": price_s,
            "entry_exit": ee_s,
        },
        "grp": {
            "Q0": r0["grp_Q"],
            "C0": r0["grp_C"],
            "Q1": r1["grp_Q"],
            "C1": r1["grp_C"],
            "dC": dC_g,
            "vol_eff": vol_g,
            "price_eff": price_g,
            "entry_exit": ee_g,
            "count_1": r1["grp_count"],
            "int_mean_1": r1["int_mean"],
            "int_var_1": r1["int_var"],
            "int_p90_1": r1["int_p90"],
            "int_p99_1": r1["int_p99"],
            "acr_mean_1": r1["acr_mean"],
            "acr_var_1": r1["acr_var"],
            "acr_p90_1": r1["acr_p90"],
            "acr_p99_1": r1["acr_p99"],
            "hhi_mean_1": r1["hhi_mean"],
            "hhi_var_1": r1["hhi_var"],
            "hhi_p90_1": r1["hhi_p90"],
            "hhi_p99_1": r1["hhi_p99"],
        },
    }


def run_oracle_from_file(path: pathlib.Path) -> dict:
    return run_oracle(unpack_input_binary(path.read_bytes()))
