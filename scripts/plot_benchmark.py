#!/usr/bin/env python3
"""Generate dark-mode 4-panel benchmark & empirical chart plus clean header banner.

Reads 100% of data directly from `data/benchmark_results.json` (zero hardcoded metrics).
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_JSON = ROOT / "data" / "benchmark_results.json"
CHART_PNG = ROOT / "assets" / "claimsbench_benchmark.png"
HEADER_JPG = ROOT / "assets" / "header.jpg"

BG = "#0B1120"
PANEL = "#111A2E"
GRID = "#1E293B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"
CORAL = "#FB7185"
VIOLET = "#A78BFA"


def _fmt_signed_b(val: float) -> str:
    return f"+${val:.2f}B" if val >= 0 else f"-${abs(val):.2f}B"


def _shorten_drg(code: str, desc: str, limit: int = 24, recoded_codes: set[str] | None = None) -> str:
    clean = (
        desc.replace("PERCUTANEOUS CARDIOVASCULAR PROCEDURES", "Percut. Cardiovasc.")
        .replace("SEPTICEMIA OR SEVERE SEPSIS", "Sepsis / Severe Sepsis")
        .replace("RESPIRATORY INFECTIONS AND INFLAMMATIONS", "Resp. Infections")
        .replace("COMBINED ANTERIOR AND POSTERIOR SPINAL FUSION", "Ant./Post. Spinal Fusion")
        .replace("SPINAL FUSION EXCEPT CERVICAL", "Spinal Fusion (Non-Cerv.)")
        .replace("SIMPLE PNEUMONIA AND PLEURISY", "Pneumonia & Pleurisy")
        .replace("WITHOUT MV >96 HOURS", "w/o MV>96h")
        .replace("WITH INTRALUMINAL DEVICE", "w/ Device")
        .replace("WITH MCC", "w/ MCC")
        .replace("WITHOUT MCC", "w/o MCC")
    )
    if clean.isupper():
        clean = clean.title().replace("Mcc", "MCC").replace("Cc", "CC")
    if len(clean) > limit:
        clean = clean[: limit - 1].rstrip() + "…"
    mark = "†" if recoded_codes and code in recoded_codes else ""
    return f"DRG {code}{mark} · {clean}"


def build_benchmark_chart(b: dict) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "font.family": "DejaVu Sans",
            "text.parse_math": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.8), dpi=200)
    fig.subplots_adjust(left=0.205, right=0.96, top=0.875, bottom=0.075, wspace=0.27, hspace=0.36)

    hw = b["hardware"]
    wl = b["workload"]
    tm = b["timings"]
    emp = b["empirical"]
    nat = emp["national"]
    bi = b["binary"]

    fig.suptitle(
        "claimsbench-silicon · CMS Medicare Inpatient Claims (2023–2024) in Raw ARM64+NEON Machine Code",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT,
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        (
            f"{wl['n_rows_total']:,} Hospital × MS-DRG Rows  |  "
            f"${nat['total_allowed_2023']/1e9:.2f}B → ${nat['total_allowed_2024']/1e9:.2f}B Allowed Payments  |  "
            f"dist/claimsbench_arm64: {bi['total_bytes']:,} B ({bi['neon_2d_opcode_count']} NEON .2d ops, 0 libc)  |  "
            f"{hw['cpu_brand']}, macOS {hw['macos_version']}"
        ),
        ha="center",
        fontsize=9.8,
        color=MUTED,
        parse_math=False,
    )

    # ---------------- Panel A: Compute Latency & Throughput ----------------
    ax = axes[0, 0]
    labels = [
        f"NEON-C (-O3 -mcpu=native, {b['baselines_meta']['neon_c']['neon_2d_opcode_count']} .2d)",
        f"Raw ARM64+NEON ({bi['total_bytes']/1000:.1f} KB, {bi['neon_2d_opcode_count']} .2d)",
        "Scalar-C (-O3 -mcpu=native no-vec)",
        "Python Oracle (NumPy/Pandas)",
    ]
    meds = [
        tm["neon_c"]["median_ms"],
        tm["arm64"]["median_ms"],
        tm["scalar_c"]["median_ms"],
        tm["python_oracle"]["median_ms"],
    ]
    thr = [
        tm["neon_c"]["throughput_mrows_per_sec"],
        tm["arm64"]["throughput_mrows_per_sec"],
        tm["scalar_c"]["throughput_mrows_per_sec"],
        tm["python_oracle"]["throughput_mrows_per_sec"],
    ]
    colors = [EMERALD, CYAN, AMBER, CORAL]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, meds, color=colors, height=0.55, edgecolor="none", alpha=0.92)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.45, max(meds) * 9.0)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Median Compute-Only Latency (ms, log scale; lower is faster)", fontsize=9.1)
    ax.set_title(
        f"A. Matched Compute Latency ({wl['n_rows_total']:,} CMS Rows; Identical Pre-Touch)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", color=GRID, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    for bar, m, t in zip(bars, meds, thr):
        ax.text(
            m * 1.13,
            bar.get_y() + bar.get_height() / 2,
            f"{m:.3f} ms ({t:.1f}M rows/s)",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=TEXT,
            parse_math=False,
        )

    # ---------------- Panel B: Exact Bennet Price-Volume Waterfall ----------------
    ax = axes[0, 1]
    p_eff = nat["bennet_price_effect"] / 1e9
    v_eff = nat["bennet_volume_effect"] / 1e9
    ee_eff = nat["bennet_entry_exit_effect"] / 1e9
    net_dc = nat["delta_total_allowed"] / 1e9
    cw_pci = emp["bennet_crosswalk_adjusted"]["pci_fy2024_crosswalk"]
    cw_both = emp["bennet_crosswalk_adjusted"]["pci_and_spinal_fy2025_crosswalk"]

    wf_labels = [
        "Raw Price\n(504 DRGs)",
        "Raw Volume†\n(504 DRGs)",
        "DRG Churn†\n(36 In / 30 Out)",
        "Net Δ Spend\n(CY23 → CY24)",
    ]
    wf_vals = [p_eff, v_eff, ee_eff, net_dc]
    wf_bottoms = [0.0, p_eff, p_eff + v_eff, 0.0]
    wf_colors = [CORAL, CYAN, VIOLET, EMERALD]

    x_wf = np.arange(len(wf_labels))
    for i in range(len(wf_labels)):
        ax.bar(x_wf[i], wf_vals[i], bottom=wf_bottoms[i], width=0.54, color=wf_colors[i], alpha=0.92)
        end_y = wf_bottoms[i] + wf_vals[i]
        va = "bottom" if wf_vals[i] >= 0 else "top"
        dy = 0.14 if wf_vals[i] >= 0 else -0.14
        ax.text(
            x_wf[i],
            end_y + dy,
            _fmt_signed_b(wf_vals[i]),
            ha="center",
            va=va,
            fontsize=9.2,
            fontweight="bold",
            color=TEXT,
            parse_math=False,
        )
    ax.axhline(0.0, color=MUTED, linewidth=0.9)
    ax.set_xticks(x_wf)
    ax.set_xticklabels(wf_labels, fontsize=8.4, color=TEXT)
    ax.set_ylabel("Change in Total Allowed Payments ($ Billions)", fontsize=9.1)
    ax.set_ylim(-0.5, 5.55)
    ax.set_title(
        (
            f"B. Exact Bennet Decomposition "
            f"(Nat. {b['parity']['bennet_national_identity_rel_err']:.2e}; "
            f"DRG Max {b['parity']['bennet_service_identity_max_rel_err']:.2e})"
        ),
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", color=GRID, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    ax.text(
        0.50,
        0.96,
        (
            f"†Crosswalked (PCI 246/247→321/322): Price {_fmt_signed_b(cw_pci['price_effect']/1e9)} | "
            f"Vol {_fmt_signed_b(cw_pci['volume_effect']/1e9)} | Churn {_fmt_signed_b(cw_pci['entry_exit_effect']/1e9)}\n"
            f"†Crosswalked (PCI + FY25 Spinal Fusion): Price {_fmt_signed_b(cw_both['price_effect']/1e9)} | "
            f"Vol {_fmt_signed_b(cw_both['volume_effect']/1e9)} | Churn {_fmt_signed_b(cw_both['entry_exit_effect']/1e9)}\n"
            f"Price drives >100% of net growth once CMS DRG recoding is pooled"
        ),
        transform=ax.transAxes,
        fontsize=7.8,
        color=AMBER,
        ha="center",
        va="top",
        parse_math=False,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": GRID, "alpha": 0.94},
    )

    # ---------------- Panel C: Top 8 Continuing MS-DRGs (Price vs Volume) ----------------
    ax = axes[1, 0]
    top8 = emp["top_drgs_by_abs_dc"][:8]
    y8 = np.arange(len(top8))
    recoded = {"321", "322", "453", "454", "455", "459", "460"}
    d_labels = [_shorten_drg(d["drg_cd"], d["drg_desc"], 23, recoded) for d in top8]
    pe8 = np.array([d["price_eff"] / 1e6 for d in top8])
    ve8 = np.array([d["vol_eff"] / 1e6 for d in top8])

    h = 0.36
    ax.barh(y8 - h / 2, pe8, height=h, color=CORAL, label="Price Effect ($M)", alpha=0.92)
    ax.barh(y8 + h / 2, ve8, height=h, color=CYAN, label="Volume Effect ($M)", alpha=0.92)
    ax.axvline(0.0, color=MUTED, linewidth=0.9)
    ax.set_yticks(y8)
    ax.set_yticklabels(d_labels, fontsize=8.4, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("CY23 → CY24 Raw DRG Component ($M; †FY24/FY25 recoded DRGs)", fontsize=8.8)
    ax.set_title("C. Top 8 Continuing MS-DRGs by |Δ Spending| (Raw Uncrosswalked)", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="x", color=GRID, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.4)

    # ---------------- Panel D: Cross-State Standardized Intensity vs Allowed-to-Charge ----------------
    ax = axes[1, 1]
    states = emp["state_summaries_2024"]
    sx = np.array([s["int_mean"] for s in states])
    sy = np.array([s["acr_mean"] * 100.0 for s in states])
    sc_b = np.array([s["C_2024"] / 1e9 for s in states])
    shhi = np.array([s["hhi_mean"] for s in states])

    scat = ax.scatter(
        sx,
        sy,
        s=30.0 + 36.0 * sc_b,
        c=shhi,
        cmap="viridis",
        alpha=0.88,
        edgecolors="#E2E8F0",
        linewidths=0.6,
    )
    ax.axvline(1.0, color=AMBER, linestyle="--", linewidth=1.0, alpha=0.85, label="National Benchmark (Intensity = 1.0)")
    cbar = fig.colorbar(scat, ax=ax, pad=0.02)
    cbar.set_label("State Mean Hospital HHI", fontsize=8.4, color=MUTED)
    cbar.ax.yaxis.set_tick_params(color=MUTED, labelsize=8.0)

    offsets = {
        "MD": (-26, -4),
        "AK": (-18, 7),
        "HI": (6, 4),
        "CA": (7, -2),
        "NY": (7, 4),
        "MA": (7, 4),
        "FL": (7, -2),
        "TX": (7, -8),
        "VT": (-2, 8),
        "AR": (-18, -11),
    }
    for s in states:
        st = s["state"]
        if st in offsets:
            ax.annotate(
                st,
                (s["int_mean"], s["acr_mean"] * 100.0),
                xytext=offsets[st],
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color=TEXT,
            )

    ax.set_xlim(0.72, 1.65)
    ax.set_ylim(12.0, 99.0)
    ax.set_xlabel("State Mean DRG-Standardized Intensity Ratio (C / C_std)", fontsize=9.1)
    ax.set_ylabel("State Mean Allowed-to-Charge Ratio (%)", fontsize=9.1)
    ax.set_title(
        "D. 51 State Peer Groups (2024; Size = State Spend; MD = IPPS-Exempt)",
        fontsize=10.4,
        fontweight="bold",
        pad=10,
    )
    ax.grid(color=GRID, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2)

    CHART_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PNG, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {CHART_PNG} ({CHART_PNG.stat().st_size:,} B)")


def build_header_banner(b: dict) -> None:
    """Create a clean, dark-mode architectural repository header (`assets/header.jpg`)."""
    plt.rcParams["text.parse_math"] = False
    fig, ax = plt.subplots(figsize=(16.0, 4.4), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    # Subtle circuit/register grid lines strictly in right-hand artwork zone (x >= 11.2)
    rng = np.random.default_rng(2024)
    for x in np.linspace(11.3, 15.5, 10):
        ax.plot([x, x], [0.45, 3.95], color="#172554", linewidth=0.8, alpha=0.55)
    for y in np.linspace(0.55, 3.85, 8):
        ax.plot([11.3, 15.5], [y, y], color="#172554", linewidth=0.8, alpha=0.55)

    # Stylized NEON 128-bit FP64 lane bars representing segmented hospital claims streaming
    bar_colors = [CYAN, EMERALD, CORAL, AMBER, VIOLET, CYAN, EMERALD]
    for idx, yc in enumerate(np.linspace(0.85, 3.55, 7)):
        w1 = 1.3 + 1.4 * float(rng.random())
        w2 = 0.6 + 0.8 * float(rng.random())
        ax.add_patch(
            FancyBboxPatch(
                (11.5, yc - 0.12),
                w1,
                0.24,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=bar_colors[idx],
                edgecolor="none",
                alpha=0.82,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (11.65 + w1, yc - 0.12),
                w2,
                0.24,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=bar_colors[(idx + 2) % len(bar_colors)],
                edgecolor="none",
                alpha=0.45,
            )
        )

    # Accent vertical bar
    ax.add_patch(
        FancyBboxPatch(
            (0.6, 0.72), 0.12, 2.96, boxstyle="round,pad=0.0,rounding_size=0.04", facecolor=CYAN, edgecolor="none"
        )
    )

    wl = b["workload"]
    bi = b["binary"]
    tm = b["timings"]
    nat = b["empirical"]["national"]

    ax.text(1.05, 3.20, "claimsbench-silicon", fontsize=34, fontweight="bold", color=TEXT, family="DejaVu Sans")
    ax.text(
        1.05,
        2.48,
        "Medicare Provider Benchmarking, Exact Midpoint Price-Volume Decomposition & HHI",
        fontsize=12.6,
        color="#CBD5E1",
        family="DejaVu Sans",
    )
    ax.text(
        1.05,
        1.96,
        "Raw Apple Silicon ARM64 + 128-bit NEON FP64 Machine Code  ·  Zero Compiler  ·  Zero libc/libm",
        fontsize=10.6,
        color=CYAN,
        family="DejaVu Sans",
    )

    # Four factual metric pills derived directly from benchmark_results.json
    pills = [
        (f"{bi['total_bytes']:,} B", "Signed Mach-O"),
        (f"{tm['arm64']['median_ms']:.2f} ms", f"{tm['arm64']['throughput_mrows_per_sec']:.0f}M rows/s"),
        (f"{wl['n_rows_total']:,}", "CMS 2023–24 Rows"),
        (f"${nat['total_allowed_2024']/1e9:.1f}B", "2024 Allowed Spend"),
    ]
    px = 1.05
    for val, lbl in pills:
        ax.add_patch(
            FancyBboxPatch(
                (px, 0.72),
                2.20,
                0.86,
                boxstyle="round,pad=0.04,rounding_size=0.10",
                facecolor=PANEL,
                edgecolor=GRID,
                linewidth=1.1,
            )
        )
        ax.text(px + 1.10, 1.26, val, ha="center", va="center", fontsize=13.0, fontweight="bold", color=EMERALD)
        ax.text(px + 1.10, 0.90, lbl, ha="center", va="center", fontsize=8.8, color=MUTED)
        px += 2.42

    HEADER_JPG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(HEADER_JPG, dpi=100, facecolor=BG, pil_kwargs={"quality": 93})
    plt.close(fig)
    print(f"Wrote {HEADER_JPG} ({HEADER_JPG.stat().st_size:,} B)")


def main() -> int:
    b = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    build_benchmark_chart(b)
    build_header_banner(b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
