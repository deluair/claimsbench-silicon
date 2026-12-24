![claimsbench-silicon header](assets/header.jpg)

# `claimsbench-silicon`

**Medicare Provider Utilization, Case-Mix Standardized Spending Benchmarking, Exact Midpoint Price-Volume Decomposition (Bennet 1920), and Hospital Service Concentration (HHI) in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/claimsbench_arm64` is a **16,638-byte** standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64 + 128-bit NEON FP64 instruction words in Python (`silicon/build_claimsbench.py`) — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports** (`nm -u` exits 0 with empty output; direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`).

On the complete national **CMS Medicare Inpatient Hospitals — by Provider and Service** universe for two consecutive years (**2023 & 2024**, released May 2025 & April 2026: **`292,306`** hospital × MS-DRG rows, **`2,945` / `2,906`** acute-care IPPS hospitals across **51** US jurisdictions, **`570`** MS-DRG codes, **`$179.34B`** combined two-year total allowed payments), a single native invocation computes:
1. **National MS-DRG Benchmark Prices & Provider Case-Mix Standardized Spending:** Actual allowed spend $C_p = \sum_k q_{pk} p_{pk}$, case-mix standardized expected spend $C_p^{\text{std}} = \sum_k q_{pk} \bar{p}_k$, standardized payment intensity ratio $\text{Intensity}_p = C_p / C_p^{\text{std}}$, allowed-to-charge ratio $\text{ACR}_p = C_p / C_p^{\text{sub}}$, Medicare program share $\text{MCR}_p = C_p^{\text{med}} / C_p$, and hospital clinical service concentration $\text{HHI}_p = 10{,}000 \sum_k (q_{pk} p_{pk} / C_p)^2$ via 4-wide NEON `.2d` segmented multiply-accumulate across both periods.
2. **Exact Two-Period Midpoint Price-Volume Decomposition (Bennet 1920):** Decomposes 2023 → 2024 spending changes across all `570` MS-DRGs (`504` continuing, `30` exited, `36` entered) and all `51` state peer groups with exact algebraic closure ($\text{Price} + \text{Volume} + \text{Entry/Exit} = \Delta C$, max relative residual **`1.78e-16`** across MS-DRGs and **`9.89e-17`** across states, Parity Class A).
3. **Peer-Group Outlier Z-Scores & Tail Quantiles:** Two-pass centered mean, population variance, within-jurisdiction hospital outlier Z-scores, and exact Type-7 linear-interpolated **P90** and **P99** for `Intensity_p`, `ACR_p`, and `HHI_p` per state peer group and nationally via iterative in-place Heapsort — completing the full two-year pipeline in **1.632 ms** (**179.1M rows/sec**) on Apple M5 (**7.14x** faster than single-threaded NumPy/Pandas, bit-for-bit identical to matched NEON-C at **`0.0`** max relative error).

![claimsbench-silicon benchmark](assets/claimsbench_benchmark.png)

---

## Primary-Source Dataset & Provenance

- **Primary Sources (100% national US Medicare Fee-for-Service IPPS universe, zero sampling, zero mock data):**
  - **2023 (DY23 / RY25, released 2025-05-22):** CMS *Medicare Inpatient Hospitals — by Provider and Service* (`MUP_INP_RY25_P03_V10_DY23_PrvSvc.CSV`, `38,116,558 B`, `146,427` hospital × MS-DRG rows, `2,945` hospitals, raw CSV SHA-256 `2cbbf1516951d83c62ca4faafa7fe626fec3be9afb41e1e2129524c81c238632`).
  - **2024 (DY24 / RY26, released 2026-04-23):** CMS *Medicare Inpatient Hospitals — by Provider and Service* (`MUP_INP_RY26_P03_V10_DY24_PrvSvc.CSV`, `37,976,130 B`, `145,879` hospital × MS-DRG rows, `2,906` hospitals, raw CSV SHA-256 `2ab6da15be4cd47c4ecc05e0f54545e4493ee4eea58df626d1aa2e6b19b65e0d`).
- **CMS Privacy, Suppression & Accounting Rules Enforced Explicitly:**
  - **CMS `< 11` Suppression Floor:** CMS suppresses every `(CCN, MS-DRG)` cell with fewer than 11 Medicare FFS discharges prior to publication. `scripts/fetch_data.py` and `tests/test_parity.py` assert `min(Tot_Dschrgs) == 11` directly on both raw `.csv.gz` archives and never impute suppressed cells.
  - **Non-Additivity of Unique Beneficiaries:** `Tot_Dschrgs` counts inpatient discharge episodes, never unique patients; discharges summed across MS-DRGs represent total hospital discharges and are never reported as unique beneficiary counts (patients readmitted under multiple MS-DRGs appear in each).
  - **Strict Separation of Billing vs Payment Measures:** Submitted covered charges (`Avg_Submtd_Cvrd_Chrg`), total allowed payments (`Avg_Tot_Pymt_Amt`, encompassing Medicare program payments, beneficiary deductibles/coinsurance, and primary payers), and Medicare program payments (`Avg_Mdcr_Pymt_Amt`) are stored in separate aligned FP64 vectors and never conflated.
- **Pinned SHA-256 Checksums (`data/manifest.json`, verified read-only by `scripts/verify.sh` Gate 1):**
  - `data/raw/MUP_INP_RY25_P03_V10_DY23_PrvSvc.csv.gz` (`4,695,178 B`): `8966e96c29133647cc4057ffab652088368b67a8e5420a56b26ebe8e2496ffaa`
  - `data/raw/MUP_INP_RY26_P03_V10_DY24_PrvSvc.csv.gz` (`4,685,305 B`): `daa6d68c93a82315d10e678e3aea9f67b9833be6c6fb6ac368e1dd66f8de39df`
  - `data/cms_inpatient_2023_2024.bin` (`10,570,064 B`, 16-byte aligned `CBEN` v1 SoA): `9aafc6625180795c1913682bea69366f0063a23ab8b6bd4f086a96acea3e5c90`
  - `data/cms_inpatient_metadata.json` (`1,170,452 B`): `51f2686d2aac65f8a382fbb01d2fe19471548f11a5f6bca7e1e98c0d76f4dce7`

---

## Mathematical Specification

### 1. Provider-Level Standardized Spending, Intensity & Service HHI
Within each period $t \in \{2023, 2024\}$, let $q_{pk}$ be discharges for hospital $p$ in MS-DRG $k$, $p_{pk}$ be average total allowed payment (`Avg_Tot_Pymt_Amt`), $s_{pk}$ be average submitted charge (`Avg_Submtd_Cvrd_Chrg`), and $m_{pk}$ be average Medicare payment (`Avg_Mdcr_Pymt_Amt`). Defining national service-level volume and volume-weighted benchmark price $\bar{p}_k = (\sum_p q_{pk} p_{pk}) / (\sum_p q_{pk})$:

$$C_p = \sum_{k \in p} q_{pk} p_{pk}, \qquad C_p^{\text{std}} = \sum_{k \in p} q_{pk} \bar{p}_k, \qquad \text{Intensity}_p = \frac{C_p}{C_p^{\text{std}}}$$

$$\text{ACR}_p = \frac{C_p}{\sum_{k \in p} q_{pk} s_{pk}}, \qquad \text{MCR}_p = \frac{\sum_{k \in p} q_{pk} m_{pk}}{C_p}, \qquad \text{HHI}_p = 10{,}000 \sum_{k \in p} \left(\frac{q_{pk} p_{pk}}{C_p}\right)^2$$

Because $\text{Intensity}_p$ compares hospital $p$'s actual total allowed payments against what the national average hospital received for the exact same MS-DRG mix, $\text{Intensity}_p > 1$ isolates geographic wage-index adjustments, Indirect Medical Education (IME) teaching add-ons, Disproportionate Share Hospital (DSH) safety-net payments, and high-cost outlier payments from clinical case-mix differences. Scaling row spends by $C_p^{-1}$ inside the L1-hot HHI NEON `.2d` pass prevents squared-spend overflow on extreme magnitudes while preserving IEEE-754 FP64 precision.

### 2. Exact Two-Period Midpoint Price-Volume Decomposition (Bennet 1920)
For every continuing MS-DRG $k$ (or peer group $g$) active in both periods ($Q_{k,0} > 0 \land Q_{k,1} > 0$), with $\Delta Q_k = Q_{k,1} - Q_{k,0}$ and $\Delta \bar{p}_k = \bar{p}_{k,1} - \bar{p}_{k,0}$:

$$\Delta C_k = C_{k,1} - C_{k,0} = \underbrace{\frac{1}{2}(\bar{p}_{k,1} + \bar{p}_{k,0})\,\Delta Q_k}_{\text{Volume Effect } V_k} + \underbrace{\frac{1}{2}(Q_{k,1} + Q_{k,0})\,\Delta \bar{p}_k}_{\text{Price Effect } P_k}$$

Services appearing only in 2024 ($Q_{k,0} = 0, Q_{k,1} > 0$) contribute $+C_{k,1}$ and services exiting after 2023 ($Q_{k,0} > 0, Q_{k,1} = 0$) contribute $-C_{k,0}$ to the explicit **Entry/Exit** term $E_k$, preserving exact national closure $\sum_k (V_k + P_k + E_k) = C_{\text{tot},1} - C_{\text{tot},0}$.

### 3. Peer-Group Outlier Z-Scores & Tail Quantiles
For each state peer group $g \in \{0, \dots, 50\}$ and provider metric $x_p \in \{\text{Intensity}_p, \text{ACR}_p, \text{HHI}_p\}$, the kernel computes two-pass centered population mean $\mu_g$ and variance $\sigma_g^2 = \frac{1}{n_g}\sum_{p \in g}(x_p - \mu_g)^2$, assigns within-state outlier scores $z_p = (x_p - \mu_g)/\sigma_g$ (guarded to `0.0` when $\sigma_g = 0$), and computes exact Type-7 linear-interpolated `P90` and `P99` quantiles via iterative $O(n \log n)$ Heapsort.

---

## Verified ARM64+NEON Machine Code (`otool -tvj dist/claimsbench_arm64`)

`dist/claimsbench_arm64` contains **1,708** raw 32-bit instructions: **`6,832 B`** `__text` code + **`80 B`** `__const` rodata (**`16,638 B`** signed Mach-O binary including headers, page alignment, and inline SHA-256 `LC_CODE_SIGNATURE`; SHA-256 `70e4dfe502da...`). It emits **57** genuine 128-bit NEON `.2d` vector opcodes (`fmul.2d`, `fadd.2d`, `fsub.2d`, `fmla.2d`, `fdiv.2d`, `fcmgt.2d`, `dup.2d`, `faddp.2d`) with **0** undefined symbols (`nm -u`), **0** reg-31/SP/XZR hazards, **0** `x18` platform register uses, and **0** forbidden unordered FP branches. Verbatim `otool -tvj` excerpt of the 4-wide NEON `.2d` segmented provider reduction loop and hardware timer reads:

| Address | Raw Hex | Disassembled ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100001500` | `d5033fdf` | `isb` | Pipeline barrier before compute timer |
| `0x100001504` | `d53be049` | `mrs x9, CNTVCT_EL0` | Read Apple Silicon virtual cycle counter |
| `0x100001508` | `d53be00a` | `mrs x10, CNTFRQ_EL0` | Read live counter frequency (Hz) |
| `0x10000210c` | `acc10420` | `ldp q0, q1, [x1], #0x20` | Load 4× FP64 discharges $q_{pk}$ |
| `0x100002110` | `acc10c42` | `ldp q2, q3, [x2], #0x20` | Load 4× FP64 row allowed spend $q_{pk} p_{pk}$ |
| `0x100002114` | `acc11464` | `ldp q4, q5, [x3], #0x20` | Load 4× FP64 national benchmark $\bar{p}_k$ |
| `0x100002118` | `acc11c86` | `ldp q6, q7, [x4], #0x20` | Load 4× FP64 submitted charges $s_{pk}$ |
| `0x10000211c` | `4e60d610` | `fadd.2d v16, v16, v0` | Accumulate provider discharges $Q_p$ (lo) |
| `0x100002124` | `4e62d652` | `fadd.2d v18, v18, v2` | Accumulate provider actual spend $C_p$ (lo) |
| `0x10000212c` | `4e64cc14` | `fmla.2d v20, v0, v4` | Standardized spend $C_p^{\text{std}} \mathrel{+}= q_{pk} \bar{p}_k$ |
| `0x100002134` | `4e66cc16` | `fmla.2d v22, v0, v6` | Submitted charges $C_p^{\text{sub}} \mathrel{+}= q_{pk} s_{pk}$ |
| `0x10000213c` | `acc10ca2` | `ldp q2, q3, [x5], #0x20` | Load 4× FP64 Medicare payment $m_{pk}$ |
| `0x100002140` | `4e62cc18` | `fmla.2d v24, v0, v2` | Medicare payment $C_p^{\text{med}} \mathrel{+}= q_{pk} m_{pk}$ |

**Mach-O & Hardware Timer Notes:**
- **`LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib`:** Required by macOS `dyld` in Mach-O load commands, while `nm -u dist/claimsbench_arm64` exits 0 with zero undefined symbols — all file I/O (`open`, `fstat64`, `stat64`, `lseek`, `write`, `close`), memory allocation (`SYS_mmap`), and exits execute raw XNU `svc #0x80` traps.
- **Dual Clock Domains (`CNTFRQ_EL0`):** Under macOS 27.3.1 on Apple M5, `dist/claimsbench_arm64` (stamped with macOS 14.0 `LC_BUILD_VERSION`) reads `CNTFRQ_EL0 = 24,000,000 Hz` (~41.7 ns resolution), while `clang-21` C binaries read `CNTFRQ_EL0 = 1,000,000,000 Hz` (1.0 ns). Every native binary converts elapsed ticks dynamically via overflow-safe quotient/remainder arithmetic `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq`, and subprocess `time.perf_counter()` wall-clock medians confirm full end-to-end consistency (`6.65 ms` ARM64 vs `7.19 ms` NEON-C vs `7.70 ms` Scalar-C — ARM64 actually wins end-to-end wall clock due to zero `libc`/dyld startup overhead).

---

## Benchmarks & FP64 Parity (Apple M5)

All three native engines run **25 interleaved rotating trials** after **10 warm-up passes** with pre-touched scratch/output pages outside the `CNTVCT_EL0` compute timer (identical algorithm, binary wire format, and timer boundaries). The Python NumPy/Pandas reference oracle runs **5 repetitions** (after warm-up) with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`.

### Throughput & Latency (`data/benchmark_results.json`, Apple M5, macOS 27.3.1, Apple clang 21.0.0)

| Engine | Median (ms) | Mean (ms) | Stdev (ms) | Min (ms) | Throughput (M rows/s) | Relative to ARM64 | Wall Median (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NEON-Intrinsics C** (`-O3 -mcpu=native`, 135 `.2d` ops, `34.1 KB`) | **1.261** | 1.300 | 0.102 | 1.141 | **231.75** | **1.29x faster** | 7.187 |
| **Scalar C** (`-O3 -fno-tree-vectorize -fno-slp-vectorize`, `34.1 KB`) | **1.622** | 1.621 | 0.133 | 1.408 | **180.18** | **1.01x faster** | 7.697 |
| **Raw ARM64+NEON** (`dist/claimsbench_arm64`, 57 `.2d` ops, **`16.6 KB`**) | **1.632** | 1.643 | 0.143 | 1.433 | **179.11** | 1.00x (baseline) | **6.651** |
| **Python Oracle** (independent `NumPy` + `Pandas`, 1-thread BLAS) | 11.648 | 11.652 | 0.308 | 11.261 | 25.10 | 7.14x slower | — |

### Dynamically Verified FP64 Parity Audit

| Verification Target | Reference / Identity | Max Error | Parity Class |
| :--- | :--- | ---: | :---: |
| All 67,000+ Provider, Service & State Outputs (`ARM64` vs `NEON-C`) | Matched `claimsbench_c_simd` | **`0.00e+00`** (bit-identical) | **A** (`< 1e-13`) |
| Provider Ratios, Z-Scores & Quantiles (`ARM64` vs Python Oracle) | Independent `NumPy`/`Pandas` | **`2.18e-14`** (max abs) | **A** (`< 1e-13`) |
| Dollar Totals & Bennet Effects (`ARM64` vs Python Oracle) | Independent `NumPy`/`Pandas` | **`3.52e-13`** (max rel) | **A** (`< 1e-12`) |
| Exact Bennet Midpoint Identity across `570` MS-DRGs | $\max_k |V_k + P_k + E_k - \Delta C_k| / (|C_{k0}|+|C_{k1}|)$ | **`1.78e-16`** | **A** (`< 1e-13`) |
| Exact Bennet Midpoint Identity across `51` Jurisdictions | $\max_g |V_g + P_g + E_g - \Delta C_g| / (|C_{g0}|+|C_{g1}|)$ | **`9.89e-17`** | **A** (`< 1e-13`) |
| National Total Spending Closure | $|V_{\text{tot}} + P_{\text{tot}} + E_{\text{tot}} - \Delta C_{\text{tot}}| / C_1$ | **`8.50e-16`** | **A** (`< 1e-13`) |

---

## Empirical Medicare Inpatient Findings (2023 → 2024)

### 1. National Spending, Chargemaster Markup & Exact Price-Volume Decomposition

| National Aggregate (CMS Medicare FFS Inpatient IPPS) | 2023 (DY23) | 2024 (DY24) | Change (2023 → 2024) |
| :--- | ---: | ---: | ---: |
| Published Hospital × MS-DRG Rows (`Tot_Dschrgs >= 11`) | 146,427 | 145,879 | −548 (−0.37%) |
| Acute-Care IPPS Hospitals | 2,945 | 2,906 | −39 (−1.32%) |
| Total Published Discharges | 4,960,325 | 4,952,481 | −7,844 (−0.16%) |
| Submitted Covered Charges (`Avg_Submtd_Cvrd_Chrg`) | $432.17B | $457.65B | +$25.48B (+5.90%) |
| **Total Allowed Payments** (`Avg_Tot_Pymt_Amt`) | **$88.41B** | **$90.93B** | **+$2.52B (+2.85%)** |
| Medicare Program Payments (`Avg_Mdcr_Pymt_Amt`) | $73.39B | $75.11B | +$1.72B (+2.34%) |
| Allowed-to-Charge Ratio (`Total Allowed / Submitted`) | 20.46% | 19.87% | −0.59 pp |
| Medicare Program Share (`Medicare / Total Allowed`) | 83.01% | 82.61% | −0.41 pp |

- **Price vs Volume on Continuing MS-DRGs:** Across the **`504` continuing MS-DRGs** (`+$3.59B` combined growth), **Price Effect = `+$2.61B` (`72.8%`)** and **Volume Effect = `+$0.98B` (`27.2%`)**. Net MS-DRG code churn (`36` entering DRGs vs `30` exiting DRGs following FY2024 CMS grouper revisions) contributed **`-$1.07B`**, reconciling exactly to **`+$2.52B`**.
- **Top MS-DRG Drivers:**
  - **DRG 871 (Septicemia or Severe Sepsis w/o MV >96 Hours w/ MCC)** remained the largest Medicare inpatient category at **`$10.52B`** in 2024 (`+$600.7M` YoY: `+$325.8M` price, `+$275.0M` volume).
  - **DRGs 321 & 322 (Percutaneous Cardiovascular Procedures w/ Intraluminal Device)** surged **`+$744.6M`** and **`+$681.6M`** overwhelmingly via volume (`+$736.1M` and `+$672.8M`), reflecting CMS FY2024 MS-DRG restructuring of coronary stent procedures as legacy codes retired.
  - **DRG 177 (Respiratory Infections & Inflammations w/ MCC)** declined **`-$560.8M`** (`-$392.2M` volume, `-$168.6M` price), and non-cervical / combined spinal fusions (**DRGs 460 & 454**) contracted **`-$284.1M`** and **`-$266.4M`** via inpatient-to-outpatient volume migration.

### 2. Cross-State Intensity, Chargemaster Markup & Hospital Concentration (2024)

- **National Hospital Distribution (2024, `2,906` hospitals):**
  - Case-Mix Standardized Intensity (`C / C_std`): median **`0.890`**, P90 **`1.236`**, P99 **`2.259`** (`119` hospitals exceed `Z > +2.0` within their state).
  - Allowed-to-Charge Ratio (`ACR`): median **`25.01%`**, P90 **`51.26%`**, P99 **`92.74%`**.
  - Service Concentration (`HHI`): median **`823.9`**, P90 **`3,874.0`**, P99 **`10,000.0`** (`512` hospitals have `HHI >= 2,500`, reflecting focused specialty or small rural hospitals with narrow published DRG portfolios).
- **Maryland All-Payer Rate-Setting Anomaly:** **Maryland (`MD`, 44 hospitals)** exhibits a **`90.5%`** mean allowed-to-charge ratio (under Maryland's HSCRC All-Payer Model where hospitals bill close to regulated rates) and **`1.427`** mean standardized intensity, compared to **`22.3%`** ACR in California (`272` hospitals, `$11.11B`, intensity `1.299`) and **`37.1%`** ACR in New York (`125` hospitals, `$8.09B`, intensity `1.268`). At the low-wage-index end, **Vermont (`0.774`)**, **Arkansas (`0.780`)**, **Louisiana (`0.806`)**, **Kentucky (`0.807`)**, and **Mississippi (`0.807`)** average ~20% below national DRG benchmark payments.
- **High-Intensity Safety-Net & Teaching Outliers (`Q >= 500`, 2024):** Major public safety-net and academic teaching centers with high IME + DSH + Wage Index adjustments lead case-mix standardized intensity: **Kings County Hospital Center** (Brooklyn, NY: `3.693x`, state `Z = +4.50`, `$52.9M`), **Levindale Hebrew Geriatric Center** (Baltimore, MD: `3.627x`, `Z = +4.82`, `$34.7M`), **Parkland Health** (Dallas, TX: `3.362x`, `Z = +4.20`, `$65.3M`), and **Queens Hospital Center** (Jamaica, NY: `3.310x`, `Z = +3.79`, `$32.1M`).

---

## Reproducing & Running Local Verification

```bash
# Run all 6 local verification gates (read-only SHA-256 manifest check, raw ARM64
# rebuild + matched Scalar-C / NEON-C builds, nm/codesign/disassembly/leak audit,
# strict FP64 parity + exact deterministic exit codes 1/2/3/4/11 across all 3 binaries,
# ruff lint + zero-workflow guard, benchmark receipt + PNG/JPG consistency):
./scripts/verify.sh

# Re-run the full 25-rep interleaved benchmark and regenerate assets/:
uv run python scripts/benchmark.py --native-reps 25 --warmup 10 --python-reps 5
uv run python scripts/plot_benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Where Compiled NEON-C Beats Raw ARM64 (`1.261 ms` vs `1.632 ms`, `1.29x`):** On the exact same algorithm, `clang-21 -O3 -mcpu=native` with `<arm_neon.h>` intrinsics beats `dist/claimsbench_arm64` by `1.29x` on pure compute-only `CNTVCT_EL0` latency (`1.261 ms` vs `1.632 ms`), while `Scalar-C` (`-O3 -fno-tree-vectorize -fno-slp-vectorize`) is effectively tied (`1.622 ms` vs `1.632 ms`). Notice also that `clang` with `-fno-tree-vectorize -fno-slp-vectorize` still emits `77` `.2d` instructions from standard library/scalar lowering, whereas `NEON-C` emits `135` `.2d` instructions and benefits from instruction scheduling across the non-vectorized `svc_id` scatter-accumulate (`Pass 1B`) and `Heapsort` loops. Conversely, `dist/claimsbench_arm64` is **`2.05x` smaller** (`16.6 KB` vs `34.1 KB`), beats both C binaries on end-to-end subprocess wall clock (`6.65 ms` vs `7.19 ms` / `7.70 ms`) due to zero `libc` startup, and beats single-threaded NumPy/Pandas by **`7.14x`** (`1.63 ms` vs `11.65 ms`).
2. **Memory-Bandwidth vs Cache Residency Scaling:** The full two-year CMS Inpatient dataset (`292,306` rows, `10.57 MB` binary + `2.4 MB` scratchpad) fits within Apple M5's L2/SLC cache hierarchy (`~179–232M rows/sec`). Scaling to multi-million-row physician Part B claims (`~10M` rows, `> 360 MB` binary) shifts the bottleneck from L2/instruction-issue latency to unified DRAM memory bandwidth (~100–150 GB/s), where raw ARM64, NEON-C, and columnar SQL engines like DuckDB converge toward memory-bandwidth limits (and multi-threaded DuckDB/C will outperform any single-threaded binary once working sets exceed cache).
3. **Medicare Coverage & Administrative Data Limitations:**
   - **Original Fee-for-Service (FFS) Medicare Part A Only:** Excludes Medicare Advantage (Part C, now over half of Medicare enrollment), Medicaid, commercial payers, uninsured stays, critical access hospitals (non-IPPS), and outpatient/physician Part B services.
   - **CMS `< 11` Cell Suppression:** Hospital × MS-DRG cells with `1–10` annual discharges are omitted by CMS. Consequently, small rural hospitals' computed `HHI_p` reflects concentration across their *published* (`>= 11` discharge) MS-DRGs rather than their complete clinical case mix (which overstates HHI when a hospital has only 1–3 high-volume DRGs above the suppression floor).
   - **MS-DRG Grouper Revisions:** Year-over-year MS-DRG reclassifications (such as FY2024 percutaneous cardiovascular DRGs 321/322) shift volume between retiring and continuing codes; Bennet decomposition explicitly isolates entering/exiting codes (`-$1.07B`), but continuing codes absorbing volume from retired codes still show large positive volume effects.
   - **DRG-Standardized Intensity vs CMS Wage/IME/DSH Decomposition:** `Intensity_p = C_p / C_p^{std}` captures all non-DRG payment variation jointly (Area Wage Index, IME, DSH, uncompensated care, and high-cost outliers) rather than decomposing each statutory IPPS payment factor separately.
4. **Platform & ABI Scope:** `dist/claimsbench_arm64` targets macOS ARM64 (Apple Silicon) via Mach-O load commands and direct XNU `svc #0x80` syscall numbers. The matched C baselines (`baselines/c/claimsbench_c.c` and `claimsbench_c_simd.c`) include `#if defined(__aarch64__)` portability guards and compile on non-ARM64 POSIX hosts.
5. **Deterministic Exit Codes:** All three native binaries enforce identical fail-closed guards: `1` (bad argc), `2` (input open/fstat/lseek/mmap or `< 128 B`), `3` (bad magic/version, bounds/overflow, size mismatch, invalid CSR offsets, out-of-range group/service, unsorted or duplicate `svc_id`, `NaN`/`±Inf`, non-positive `q`/`p_alw`/`p_sub`, negative `p_med`), `4` (output open failure or input==output exact-path / `(st_dev, st_ino)` aliasing before `O_TRUNC`), `5` (output write failure), `6` (allocation failure), and `11` (numerical degeneracy: zero-denominator underflow or non-finite output).

---

## References

- Centers for Medicare & Medicaid Services (2025). *Medicare Inpatient Hospitals — by Provider and Service (DY23 / RY25)*. `data.cms.gov`, released May 22, 2025.
- Centers for Medicare & Medicaid Services (2026). *Medicare Inpatient Hospitals — by Provider and Service (DY24 / RY26)*. `data.cms.gov`, released April 23, 2026.
- Bennet, T. L. (1920). The Theory of Measurement of Changes in Cost of Living. *Journal of the Royal Statistical Society*, 83(3), 455–462.
- Hyndman, R. J., & Fan, Y. (1996). Sample Quantiles in Statistical Packages. *The American Statistician*, 50(4), 361–365.
- Skinner, J. (2011). Causes and Consequences of Regional Variations in Health Care. In *Handbook of Health Economics*, Vol. 2, pp. 45–93. Elsevier.
