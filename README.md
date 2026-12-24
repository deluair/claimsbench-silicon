![claimsbench-silicon header](assets/header.jpg)

# `claimsbench-silicon`

**Medicare Provider Utilization, Case-Mix Standardized Spending Benchmarking, Exact Midpoint Price-Volume Decomposition (Bennet 1920), and Hospital Service Concentration (HHI) in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/claimsbench_arm64` is a **16,638-byte** (`16.6 KB`) standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64 + 128-bit NEON FP64 instruction words in Python (`silicon/build_claimsbench.py`) — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports** (`nm -u` exits 0 with empty output; direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`).

On the published national **CMS Medicare Inpatient Hospitals — by Provider and Service** dataset for two consecutive calendar years (**CY2023 & CY2024**, released May 2025 & April 2026: **`292,306`** hospital × MS-DRG rows covering **~75%** of all Medicare FFS IPPS discharges after CMS's `< 11` cell suppression rule, **`2,945` / `2,906`** acute-care IPPS plus **IPPS-exempt Maryland** hospitals across **51** state/jurisdiction peer groups, **`570`** MS-DRG codes, **`$179.34B`** combined two-year total allowed payments), a single native invocation computes **`62,336` FP64 array outputs** (plus **`15` FP64 national summary header scalars** = **`62,351`** total FP64 outputs):
1. **National MS-DRG Benchmark Prices & Provider Case-Mix Standardized Spending:** Actual allowed spend $C_p = \sum_k q_{pk} p_{pk}$, case-mix standardized expected spend $C_p^{\text{std}} = \sum_k q_{pk} \bar{p}_k$, standardized payment intensity ratio $\text{Intensity}_p = C_p / C_p^{\text{std}}$, allowed-to-charge ratio $\text{ACR}_p = C_p / C_p^{\text{sub}}$, Medicare program share $\text{MCR}_p = C_p^{\text{med}} / C_p$, and hospital clinical service concentration $\text{HHI}_p = 10{,}000 \sum_k (q_{pk} p_{pk} / C_p)^2$ via fused 4-wide NEON `.2d` scatter-accumulate and segmented multiply-accumulate across both years.
2. **Exact Two-Period Midpoint Price-Volume Decomposition (Bennet 1920):** Decomposes CY2023 → CY2024 spending changes across all `570` MS-DRGs (`504` continuing, `30` exited, `36` entered) and all `51` state peer groups with exact algebraic closure ($\text{Price} + \text{Volume} + \text{Entry/Exit} = \Delta C$, national relative residual **`8.50e-16`**, max MS-DRG residual **`1.78e-16`**, max state residual **`9.89e-17`**, Parity Class A). **Crosswalk-adjusted interpretation:** pooling CMS FY2024 PCI DRG recoding (`246/247 → 321/322`) reverses the apparent raw volume gain (`+$0.98B`) to **`-$0.43B`** (`-$0.24B` when also pooling FY2025 spinal-fusion recoding), showing that **price growth (`+$2.58B` to `+$2.61B`) drove over 100% of the `+$2.52B` net allowed-spending increase**.
3. **State Peer-Group Outlier Z-Scores & Tail Quantiles:** Two-pass centered mean, population variance, within-state hospital peer-group outlier Z-scores (`Intensity` and `ACR` for 2023 & 2024; `HHI` Z-scores and group/national Type-7 linear-interpolated **P90** / **P99** for 2024) via iterative in-place Heapsort — completing the full two-year pipeline (including a full post-compute IEEE-754 `0x7FF` finiteness scan over all `62,351` FP64 outputs) in **0.914 ms** (**319.9M rows/sec**) on Apple M5 (**1.08x** faster than fair `-O3 -mcpu=native` Scalar-C, **7.32x** faster than single-threaded NumPy/Pandas, and **byte-for-byte identical** to matched NEON-C).

![claimsbench-silicon benchmark](assets/claimsbench_benchmark.png)

---

## Primary-Source Dataset & Provenance

- **Primary Sources (published national US Medicare Fee-for-Service Inpatient Hospitals — by Provider and Service, zero mock data):**
  - **CY2023 (DY23 / RY25, released 2025-05-22):** CMS *Medicare Inpatient Hospitals — by Provider and Service* (`MUP_INP_RY25_P03_V10_DY23_PrvSvc.CSV`, `38,116,558 B`, `146,427` hospital × MS-DRG rows, `2,945` hospitals, raw CSV SHA-256 `2cbbf1516951d83c62ca4faafa7fe626fec3be9afb41e1e2129524c81c238632`).
  - **CY2024 (DY24 / RY26, released 2026-04-23):** CMS *Medicare Inpatient Hospitals — by Provider and Service* (`MUP_INP_RY26_P03_V10_DY24_PrvSvc.CSV`, `37,976,130 B`, `145,879` hospital × MS-DRG rows, `2,906` hospitals, raw CSV SHA-256 `2ab6da15be4cd47c4ecc05e0f54545e4493ee4eea58df626d1aa2e6b19b65e0d`).
  - Official CMS dataset documentation: [Medicare Inpatient Hospitals — by Provider and Service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider-and-service).
- **CMS Coverage, Calendar-Year Grouping, Privacy & Accounting Rules Enforced Explicitly:**
  - **Coverage & CMS `< 11` Suppression Floor:** CMS suppresses every `(CCN, MS-DRG)` cell with fewer than 11 Medicare FFS discharges prior to publication; per CMS documentation, published rows cover roughly **75% of all Medicare FFS IPPS discharges** (excluding suppressed low-volume cells, Medicare Advantage, and non-IPPS Critical Access Hospitals). `scripts/fetch_data.py` and `tests/test_parity.py` assert `min(Tot_Dschrgs) == 11` directly on both raw `.csv.gz` archives and never impute suppressed cells.
  - **Maryland IPPS Exemption:** The CMS inpatient hospital file includes **44 Maryland hospitals** that are **IPPS-exempt** under Maryland's Total Cost of Care / HSCRC All-Payer Model alongside acute-care IPPS hospitals in the remaining 50 jurisdictions.
  - **Data Year (DY) = Calendar Year:** CMS Data Years (`DY23`, `DY24`) span January–December, whereas CMS IPPS MS-DRG grouper revisions take effect on **October 1** (federal fiscal year). Each calendar-year file therefore spans two grouper versions (Q1–Q3 prior FY, Q4 next FY).
  - **State-Level Hospital Peer Groups (Not Clinical Specialties):** Because CMS inpatient provider files are hospital-level CCNs without specialty taxonomy codes, peer groups represent the **51 US states/jurisdictions**. Provider `Intensity` and `ACR` Z-scores are computed for both 2023 and 2024; `HHI` Z-scores and state/national quantiles (`mean`, `var`, `P90`, `P99`) are computed for 2024 (Period 1).
  - **Non-Additivity of Unique Beneficiaries:** `Tot_Dschrgs` counts published inpatient discharge episodes, never unique patients; discharges summed across MS-DRGs represent published hospital discharges (not complete hospital activity where cells are suppressed, and never unique beneficiaries).
  - **Strict Separation of Billing vs Payment Measures:** Submitted covered charges (`Avg_Submtd_Cvrd_Chrg`), total allowed payments (`Avg_Tot_Pymt_Amt`: Medicare program payments + beneficiary deductibles/coinsurance + primary payers), and Medicare program payments (`Avg_Mdcr_Pymt_Amt`) are stored in separate aligned FP64 vectors and never conflated.
- **Pinned SHA-256 Checksums (`data/manifest.json`, verified fail-closed for exact file set + decompressed raw CSV digests by `scripts/verify.sh` Gate 1):**
  - `data/raw/MUP_INP_RY25_P03_V10_DY23_PrvSvc.csv.gz` (`4,695,178 B`): `8966e96c29133647cc4057ffab652088368b67a8e5420a56b26ebe8e2496ffaa`
  - `data/raw/MUP_INP_RY26_P03_V10_DY24_PrvSvc.csv.gz` (`4,685,305 B`): `daa6d68c93a82315d10e678e3aea9f67b9833be6c6fb6ac368e1dd66f8de39df`
  - `data/cms_inpatient_2023_2024.bin` (`10,570,064 B`, 16-byte aligned `CBEN` v1 SoA): `9aafc6625180795c1913682bea69366f0063a23ab8b6bd4f086a96acea3e5c90`
  - `data/cms_inpatient_metadata.json` (`1,170,452 B`): `51f2686d2aac65f8a382fbb01d2fe19471548f11a5f6bca7e1e98c0d76f4dce7`

---

## Mathematical Specification

### 1. Provider-Level Standardized Spending, Intensity & Service HHI
Within each period $t \in \{2023, 2024\}$, let $q_{pk}$ be published discharges for hospital $p$ in MS-DRG $k$, $p_{pk}$ be average total allowed payment (`Avg_Tot_Pymt_Amt`), $s_{pk}$ be average submitted charge (`Avg_Submtd_Cvrd_Chrg`), and $m_{pk}$ be average Medicare payment (`Avg_Mdcr_Pymt_Amt`). Defining national service-level volume and volume-weighted benchmark price $\bar{p}_k = (\sum_p q_{pk} p_{pk}) / (\sum_p q_{pk})$:

$$C_p = \sum_{k \in p} q_{pk} p_{pk}, \qquad C_p^{\text{std}} = \sum_{k \in p} q_{pk} \bar{p}_k, \qquad \text{Intensity}_p = \frac{C_p}{C_p^{\text{std}}}$$

$$\text{ACR}_p = \frac{C_p}{\sum_{k \in p} q_{pk} s_{pk}}, \qquad \text{MCR}_p = \frac{\sum_{k \in p} q_{pk} m_{pk}}{C_p}, \qquad \text{HHI}_p = 10{,}000 \sum_{k \in p} \left(\frac{q_{pk} p_{pk}}{C_p}\right)^2$$

Because $\text{Intensity}_p$ compares hospital $p$'s actual total allowed payments against what the national average hospital received for the same published MS-DRG mix, $\text{Intensity}_p \neq 1$ reflects **all non-DRG payment variation jointly** — geographic wage-index differences, Indirect Medical Education (IME), Disproportionate Share Hospital (DSH), uncompensated care, high-cost outlier payments, and Maryland's IPPS-exempt all-payer rates — without independently decomposing each statutory payment factor. Scaling row spends by $C_p^{-1}$ inside the L1-hot HHI NEON `.2d` pass prevents squared-spend overflow on extreme magnitudes while preserving IEEE-754 FP64 precision.

### 2. Exact Two-Period Midpoint Price-Volume Decomposition (Bennet 1920)
For every continuing MS-DRG $k$ (or state peer group $g$) active in both periods ($Q_{k,0} > 0 \land Q_{k,1} > 0$), with $\Delta Q_k = Q_{k,1} - Q_{k,0}$ and $\Delta \bar{p}_k = \bar{p}_{k,1} - \bar{p}_{k,0}$:

$$\Delta C_k = C_{k,1} - C_{k,0} = \underbrace{\frac{1}{2}(\bar{p}_{k,1} + \bar{p}_{k,0})\,\Delta Q_k}_{\text{Volume Effect } V_k} + \underbrace{\frac{1}{2}(Q_{k,1} + Q_{k,0})\,\Delta \bar{p}_k}_{\text{Price Effect } P_k}$$

Services appearing only in 2024 ($Q_{k,0} = 0, Q_{k,1} > 0$) contribute $+C_{k,1}$ and services exiting after 2023 ($Q_{k,0} > 0, Q_{k,1} = 0$) contribute $-C_{k,0}$ to the explicit **Entry/Exit** term $E_k$, preserving exact national closure $\sum_k (V_k + P_k + E_k) = C_{\text{tot},1} - C_{\text{tot},0}$. Note that at the **state peer-group** level, $\bar{p}_g = C_g / Q_g$ is state average allowed payment per discharge, so state-level "price effect" blends unit payment growth with within-state MS-DRG case-mix shifts.

### 3. State Peer-Group Outlier Z-Scores & Tail Quantiles
For each state peer group $g \in \{0, \dots, 50\}$ and provider metric $x_p \in \{\text{Intensity}_p, \text{ACR}_p, \text{HHI}_p\}$, the kernel computes two-pass centered population mean $\mu_g$ and variance $\sigma_g^2 = \frac{1}{n_g}\sum_{p \in g}(x_p - \mu_g)^2$, assigns within-state outlier scores $z_p = (x_p - \mu_g)/\sigma_g$ (guarded to `0.0` when $\sigma_g = 0$), and computes exact Type-7 linear-interpolated `P90` and `P99` quantiles via iterative $O(n \log n)$ Heapsort (with hold-value sift-down).

---

## Verified ARM64+NEON Machine Code (`otool -tvj dist/claimsbench_arm64`)

`dist/claimsbench_arm64` contains **1,856** raw 32-bit instructions: **`7,424 B`** `__text` code + **`80 B`** `__const` rodata (**`16,638 B`** signed Mach-O binary including headers, page alignment, and inline SHA-256 `LC_CODE_SIGNATURE`; SHA-256 `c2df89a46be6...`). It emits **66** genuine 128-bit NEON `.2d` vector opcodes (`fmul.2d`, `fadd.2d`, `fsub.2d`, `fmla.2d`, `fdiv.2d`, `fcmgt.2d`, `dup.2d`, `faddp.2d`) with **0** undefined symbols (`nm -u`), **0** reg-31/SP/XZR/WZR hazards, **0** `x18` platform register uses, and **0** forbidden unordered FP branches. Verbatim `otool -tvj` excerpt of the hardware timer reads and fused L1D-gather 4-wide NEON `.2d` segmented provider reduction loop:

| Address | Raw Hex | Disassembled ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100001534` | `d5033fdf` | `isb` | Pipeline barrier before compute timer |
| `0x100001538` | `d53be049` | `mrs x9, CNTVCT_EL0` | Read Apple Silicon virtual cycle counter |
| `0x10000153c` | `d53be00a` | `mrs x10, CNTFRQ_EL0` | Read live counter frequency (Hz) |
| `0x1000022f8` | `acc10420` | `ldp q0, q1, [x1], #0x20` | Load 4× FP64 discharges $q_{pk}$ |
| `0x1000022fc` | `acc10c42` | `ldp q2, q3, [x2], #0x20` | Load 4× FP64 row allowed spend $q_{pk} p_{pk}$ |
| `0x100002308` | `fc677b24` | `ldr d4, [x25, x7, lsl #3]` | Fused L1D gather of benchmark price $\bar{p}_k$ |
| `0x100002310` | `6e180504` | `mov.d v4[1], v8[0]` | Pack paired $\bar{p}_k$ into NEON `.2d` lane |
| `0x10000232c` | `acc11c86` | `ldp q6, q7, [x4], #0x20` | Load 4× FP64 submitted charges $s_{pk}$ |
| `0x100002330` | `4e60d610` | `fadd.2d v16, v16, v0` | Accumulate provider discharges $Q_p$ (lo) |
| `0x100002338` | `4e62d652` | `fadd.2d v18, v18, v2` | Accumulate provider actual spend $C_p$ (lo) |
| `0x100002340` | `4e64cc14` | `fmla.2d v20, v0, v4` | Standardized spend $C_p^{\text{std}} \mathrel{+}= q_{pk} \bar{p}_k$ |
| `0x100002348` | `4e66cc16` | `fmla.2d v22, v0, v6` | Submitted charges $C_p^{\text{sub}} \mathrel{+}= q_{pk} s_{pk}$ |
| `0x100002350` | `acc10ca2` | `ldp q2, q3, [x5], #0x20` | Load 4× FP64 Medicare payment $m_{pk}$ |
| `0x100002354` | `4e62cc18` | `fmla.2d v24, v0, v2` | Medicare payment $C_p^{\text{med}} \mathrel{+}= q_{pk} m_{pk}$ |

**Mach-O & Hardware Timer Notes:**
- **`LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib`:** Required by macOS `dyld` in Mach-O load commands, while `nm -u dist/claimsbench_arm64` exits 0 with **zero undefined symbol imports** and **zero `libc` calls** — all file I/O (`open`, `fstat64`, `ftruncate`, `lseek`, `write`, `close`), memory allocation (`SYS_mmap`), and exits execute raw XNU `svc #0x80` traps.
- **Dual Clock Domains (`CNTFRQ_EL0`):** Under macOS 27.3.1 on Apple M5, `dist/claimsbench_arm64` (stamped with macOS 14.0 `LC_BUILD_VERSION`) reads `CNTFRQ_EL0 = 24,000,000 Hz` (~41.7 ns resolution), while `clang-21` C binaries read `CNTFRQ_EL0 = 1,000,000,000 Hz` (1.0 ns). Every native binary converts elapsed ticks dynamically via overflow-safe quotient/remainder arithmetic `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq`, and subprocess `time.perf_counter()` wall-clock medians confirm full end-to-end consistency (**`3.838 ms`** ARM64 vs `4.426 ms` NEON-C vs `4.680 ms` Scalar-C — ARM64 wins end-to-end wall clock because it has zero `nm -u` symbol imports, avoiding `libc` CRT/allocator initialization and dynamic symbol binding).

---

## Benchmarks & FP64 Parity (Apple M5)

All three native engines run **25 interleaved rotating trials** after **10 warm-up passes** with **identical pre-timed memory preparation**: every engine explicitly zero-touches 100% of its output buffer and all scratch buffers before starting `CNTVCT_EL0` (`malloc` + `memset` + compiler memory barrier in both C baselines; 32-byte NEON `stp q` zero-fill in ARM64), and includes the full post-compute IEEE-754 `0x7FF` finiteness scan over all `62,351` FP64 outputs inside the timed region. Both C baselines compile with `-O3 -mcpu=native`. The Python NumPy/Pandas reference oracle runs **5 repetitions** (after warm-up) with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`.

### Throughput & Latency (`data/benchmark_results.json`, Apple M5, macOS 27.3.1, Apple clang 21.0.0)

| Engine | Median (ms) | Mean (ms) | Stdev (ms) | Min (ms) | Throughput (M rows/s) | Relative to ARM64 | Wall Median (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NEON-Intrinsics C** (`-O3 -mcpu=native`, 142 `.2d` ops, `34.1 KB`) | **0.803** | 0.807 | 0.012 | 0.786 | **363.77** | **1.14x faster** | 4.426 |
| **Raw ARM64+NEON** (`dist/claimsbench_arm64`, 66 `.2d` ops, **`16.6 KB`**) | **0.914** | 0.917 | 0.017 | 0.901 | **319.93** | 1.00x (baseline) | **3.838** |
| **Scalar C** (`-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`, `34.1 KB`) | **0.986** | 0.985 | 0.014 | 0.957 | **296.35** | **1.08x slower** | 4.680 |
| **Python Oracle** (independent `NumPy` + `Pandas`, 1-thread BLAS) | 6.691 | 6.721 | 0.167 | 6.556 | 43.69 | 7.32x slower | — |

*Timing drift check:* Across the 25 interleaved reps, first-5 vs last-5 medians are flat across all three engines (`0.913 → 0.911 ms` ARM64, `0.810 → 0.803 ms` NEON-C, `0.989 → 0.986 ms` Scalar-C; `< 0.01 ms` drift). Rotating engine order on every repetition further protects relative speedups against any thermal frequency drift.

### Dynamically Verified FP64 Parity Audit (`62,336` Array Values + `15` Summary Scalars)

| Verification Target | Reference / Identity | Max Error | Parity Class |
| :--- | :--- | ---: | :---: |
| All `62,336` Array + `15` Header Outputs (`ARM64` vs `NEON-C`) | Matched `claimsbench_c_simd` | **`0.00e+00`** (byte-identical) | **A** (`< 1e-13`) |
| Provider Ratios & Z-Scores (`ARM64` vs Python Oracle) | Independent `NumPy`/`Pandas` | **`2.18e-14`** (max abs) | **A** (`< 1e-13`) |
| Provider HHI (`0–10,000` scale, `ARM64` vs Python Oracle) | Independent `NumPy`/`Pandas` | **`1.39e-15`** rel (`3.64e-12` abs) | **A** (`< 1e-13`) |
| Dollar Totals & Bennet Effects (`ARM64` vs Python Oracle) | Independent `NumPy`/`Pandas` | **`3.52e-13`** (max rel) | **B** (`< 1e-10`; `< 1e-12` gate) |
| Exact Bennet Midpoint Identity across `570` MS-DRGs | $\max_k |V_k + P_k + E_k - \Delta C_k| / (|C_{k0}|+|C_{k1}|)$ | **`1.78e-16`** | **A** (`< 1e-13`) |
| Exact Bennet Midpoint Identity across `51` Jurisdictions | $\max_g |V_g + P_g + E_g - \Delta C_g| / (|C_{g0}|+|C_{g1}|)$ | **`9.89e-17`** | **A** (`< 1e-13`) |
| National Total Spending Closure | $|V_{\text{tot}} + P_{\text{tot}} + E_{\text{tot}} - \Delta C_{\text{tot}}| / C_1$ | **`8.50e-16`** | **A** (`< 1e-13`) |

---

## Empirical Medicare Inpatient Findings (CY2023 → CY2024)

### 1. National Spending, Chargemaster Markup & Crosswalked vs Raw Bennet Decomposition

| National Aggregate (Published CMS Medicare FFS Inpatient File) | CY2023 (DY23) | CY2024 (DY24) | Change (CY23 → CY24) |
| :--- | ---: | ---: | ---: |
| Published Hospital × MS-DRG Rows (`Tot_Dschrgs >= 11`, ~75% of IPPS) | 146,427 | 145,879 | −548 (−0.37%) |
| Hospitals (Acute-Care IPPS + 44 IPPS-Exempt Maryland Hospitals) | 2,945 | 2,906 | −39 (−1.32%) |
| Total Published Discharges | 4,960,325 | 4,952,481 | −7,844 (−0.16%) |
| Submitted Covered Charges (`Avg_Submtd_Cvrd_Chrg`) | $432.17B | $457.65B | +$25.48B (+5.90%) |
| **Total Allowed Payments** (`Avg_Tot_Pymt_Amt`) | **$88.41B** | **$90.93B** | **+$2.52B (+2.85%)** |
| Medicare Program Payments (`Avg_Mdcr_Pymt_Amt`) | $73.39B | $75.11B | +$1.72B (+2.34%) |
| Allowed-to-Charge Ratio (`Total Allowed / Submitted`) | 20.46% | 19.87% | −0.59 pp |
| Medicare Program Share (`Medicare / Total Allowed`) | 83.01% | 82.61% | −0.41 pp |

#### Raw MS-DRG Code vs CMS FY2024/FY2025 Crosswalk-Adjusted Bennet Decomposition

Because CMS Data Years are calendar years while MS-DRG grouper revisions take effect on **October 1**, raw DRG-code Bennet splits are heavily distorted by code recoding — most prominently FY2024 PCI drug-eluting stent recoding (`246/247 → 321/322` on Oct 1, 2023, leaving only one quarter of `321/322` in CY2023 while `246/247` exit completely) and FY2025 spinal-fusion recoding (`453–455, 459–460 → 402, 426–428, 430, 448, 451` on Oct 1, 2024):

| Bennet Decomposition Basis (`+$2.52B` Net Growth) | Price Effect | Volume Effect | Entry / Exit Churn | Net Δ Spend | Economic Reading |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Raw Uncrosswalked MS-DRG Codes** (`504` cont., `36` in / `30` out) | `+$2.61B` | `+$0.98B` | `-$1.07B` | `+$2.52B` | Distorted: `321/322` add `+$1.41B` artificial volume while `246/247` exit `-$1.44B` |
| **Crosswalked: FY2024 PCI Pooled** (`246+321`, `247+322`) | **`+$2.58B`** | **`-$0.43B`** | `+$0.37B` | `+$2.52B` | **Price accounts for >100% of net growth; continuing volume declined** |
| **Crosswalked: PCI + FY2025 Spinal Fusion Pooled** | **`+$2.61B`** | **`-$0.24B`** | `+$0.15B` | `+$2.52B` | **Price accounts for >100% of net growth; continuing volume declined** |

- **Key MS-DRG Drivers & Recoding Details:**
  - **DRG 871 (Septicemia or Severe Sepsis w/o MV >96 Hours w/ MCC)** remained the largest Medicare inpatient category at **`$10.52B`** in CY2024 (`+$600.7M` YoY: `+$325.8M` price, `+$275.0M` volume).
  - **FY2024 PCI Stent Recoding (`246/247 → 321/322`, Oct 1, 2023):** Raw DRGs `321` & `322` show `+$736.1M` and `+$672.8M` (`+$1,408.9M` combined) of apparent "volume" growth because CY2023 contains only Q4 of those codes, while retiring DRGs `246` & `247` (`$750.8M` & `$690.6M`) land in Entry/Exit (`-$1,441.4M`). Pooled across `246+247+321+322`, published PCI volume and spending are nearly flat: **`77,639 → 77,533`** discharges (`-0.14%`) and **`$1,643.4M → $1,628.2M`** (`-$15.2M`).
  - **DRG 177 (Respiratory Infections & Inflammations w/ MCC)** declined **`-$560.8M`** (`-$392.2M` volume, `-$168.6M` price).
  - **FY2025 Spinal-Fusion Recoding (`453–455, 459–460`, Oct 1, 2024):** CMS deleted DRGs `453–455, 459, 460` on Oct 1, 2024 and replaced them with finer codes (`402, 426–428, 430, 448, 451`), so CY2024 holds only ~9 months of legacy codes (`DRGs 460 & 454` raw drops of `-$284.1M` and `-$266.4M`). Even pooled across all legacy and replacement codes, published discharges fell **`63,708 → 48,150`** (`-$631.1M`); this reflects an unidentifiable combination of any underlying utilization change and increased `< 11` cell suppression when discharges split across finer DRGs (inpatient-only claims cannot establish outpatient migration).
  - **Entry/Exit Churn Attribution:** The `36` entering and `30` exiting codes reflect **both** FY2024/FY2025 CMS grouper revisions (including FY2025 spinal-fusion codes `402, 426–428, 430, 448, 451`) **and** small-volume DRGs (`11–35` discharges) crossing CMS's `< 11` suppression floor.

### 2. Cross-State Intensity, Chargemaster Markup & Hospital Concentration (CY2024)

- **National Hospital Distribution (CY2024, `2,906` hospitals across `51` state peer groups):**
  - Case-Mix Standardized Intensity (`C / C_std`): median **`0.890`**, P90 **`1.236`**, P99 **`2.259`** (`119` hospitals exceed `Z > +2.0` within their state).
  - Allowed-to-Charge Ratio (`ACR`): median **`25.01%`**, P90 **`51.26%`**, P99 **`92.74%`**.
  - Service Concentration (`HHI` across published DRGs): median **`823.9`**, P90 **`3,874.0`**, P99 **`10,000.0`** (`512` hospitals have `HHI >= 2,500`, reflecting specialized facilities or small rural hospitals with narrow published DRG portfolios).
- **Maryland All-Payer Rate-Setting Anomaly:** **Maryland (`MD`, 44 IPPS-exempt hospitals)** exhibits a **`90.5%`** mean allowed-to-charge ratio (under Maryland's HSCRC All-Payer / Total Cost of Care model where hospitals bill close to regulated rates) and **`1.427`** mean standardized intensity, compared to **`22.3%`** ACR in California (`272` hospitals, `$11.11B`, intensity `1.299`) and **`37.1%`** ACR in New York (`125` hospitals, `$8.09B`, intensity `1.268`). At the lower end, **Vermont (`0.774`)**, **Arkansas (`0.780`)**, **Louisiana (`0.806`)**, **Kentucky (`0.807`)**, and **Mississippi (`0.807`)** average ~20% below national DRG benchmark payments.
- **High-Intensity Hospital Outliers (`Q >= 500`, CY2024):**
  - *IPPS safety-net / teaching hospitals:* **Kings County Hospital Center** (Brooklyn, NY: `3.693x`, state `Z = +4.50`, `34` DRGs, `$52.9M`), **Parkland Health** (Dallas, TX: `3.362x`, `Z = +4.20`, `44` DRGs, `$65.3M`), **Queens Hospital Center** (Jamaica, NY: `3.310x`, `Z = +3.79`, `21` DRGs, `$32.1M`), and **JPS Health Network** (Fort Worth, TX: `2.640x`, `Z = +2.95`, `43` DRGs, `$48.7M`).
  - *IPPS-exempt Maryland outlier:* **Levindale Hebrew Geriatric Center And Hospital** (Baltimore, MD: `3.627x`, `Z = +4.82`, `10` published DRGs, `537` discharges, `$34.7M`, `89.0%` ACR — a Maryland geriatric/specialty facility under HSCRC rate setting rather than an acute IPPS teaching hospital).

---

## Reproducing & Running Local Verification

```bash
# Run all 6 local verification gates (read-only exact-set SHA-256 + raw CSV manifest check,
# raw ARM64 rebuild + matched -mcpu=native Scalar-C / NEON-C builds, nm/codesign/disassembly/leak
# audit, strict FP64 parity + byte-identity + deterministic exit codes 1/2/3/4/5/6/11 across all
# 3 binaries, ruff lint + zero-workflow guard, benchmark receipt + README + PNG/JPG consistency):
./scripts/verify.sh

# Re-run the full 25-rep interleaved benchmark and regenerate assets/:
uv run python scripts/benchmark.py --native-reps 25 --warmup 10 --python-reps 5
uv run python scripts/plot_benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Where Compiled NEON-C Beats Raw ARM64 (`0.803 ms` vs `0.914 ms`, `1.14x`):** On the exact same algorithm with identical pre-zeroed output and scratch buffers, `clang-21 -O3 -mcpu=native` with `<arm_neon.h>` intrinsics beats `dist/claimsbench_arm64` by `1.14x` (`110 µs`) on pure compute-only `CNTVCT_EL0` latency (`0.803 ms` vs `0.914 ms`), benefitting from `142` `.2d` opcodes (including 8-wide unrolled HHI) and instruction scheduling across `Heapsort` and peer-group loops. Meanwhile, `dist/claimsbench_arm64` **beats fair `-O3 -mcpu=native` Scalar-C by `1.08x`** (`0.914 ms` vs `0.986 ms`), beats single-threaded NumPy/Pandas by **`7.32x`** (`0.914 ms` vs `6.691 ms`), is **`2.05x` smaller** (`16.6 KB` vs `34.1 KB`), achieves **byte-for-byte identical** FP64 output to NEON-C, and **wins end-to-end subprocess wall clock** (`3.838 ms` vs `4.426 ms` NEON-C / `4.680 ms` Scalar-C).
2. **Memory-Bandwidth vs Cache Residency Scaling:** The full two-year CMS Inpatient dataset (`292,306` rows, `10.57 MB` binary + `1.2 MB` scratchpad) fits within Apple M5's L2/SLC cache hierarchy (`~296–364M rows/sec`). Scaling to multi-million-row Part B claims (`~10M` rows, `> 360 MB` binary) shifts the bottleneck to unified DRAM bandwidth (~100–150 GB/s), where single-threaded binaries converge and multi-threaded C or columnar engines like DuckDB outperform single-threaded code.
3. **Medicare Coverage & Administrative Data Limitations:**
   - **Original Fee-for-Service (FFS) Medicare Part A Only:** Excludes Medicare Advantage (Part C), Medicaid, commercial payers, uninsured stays, non-IPPS Critical Access Hospitals, and outpatient/Part B services.
   - **CMS `< 11` Cell Suppression (~75% IPPS coverage):** Hospital × MS-DRG cells with `1–10` annual discharges are omitted by CMS. Published hospital discharge sums do not represent complete hospital activity, and small rural hospitals' computed `HHI_p` reflects concentration across their *published* MS-DRGs (overstating concentration when only 1–3 DRGs clear the suppression floor).
   - **Calendar-Year Files vs Fiscal-Year MS-DRG Grouper Revisions:** Each calendar-year file spans two CMS fiscal-year grouper versions (Oct 1 cutover), so uncrosswalked DRG-level Bennet splits misattribute recoded volume (e.g. FY2024 PCI `246/247 → 321/322` and FY2025 spinal fusion `453–455, 459–460`). Both raw and crosswalk-adjusted decompositions are reported explicitly above.
   - **Composite Non-DRG Intensity & State-Level Price Effect:** `Intensity_p = C_p / C_p^{std}` aggregates all non-DRG payment variation jointly (wage index, IME, DSH, uncompensated care, outliers, and Maryland all-payer rates) and cannot identify individual statutory components. Similarly, state-level Bennet "price effect" uses average payment per discharge (`C_g / Q_g`) and therefore blends price changes with within-state MS-DRG case-mix shifts.
   - **State Peer Groups & Period-1 Quantiles:** Peer groups are hospital states (not clinical specialties), and HHI Z-scores plus peer-group/national quantiles (`mean`, `var`, `P90`, `P99`) are computed for CY2024 (Period 1) only.
4. **Platform & ABI Scope:** `dist/claimsbench_arm64` targets macOS ARM64 (Apple Silicon) via Mach-O load commands and direct XNU `svc #0x80` syscall numbers. Both C baselines (`baselines/c/claimsbench_c.c` and `claimsbench_c_simd.c`) include `#if defined(__aarch64__)` portability guards for non-ARM64 POSIX hosts.
5. **TOCTOU-Free File Safety & Deterministic Exit Codes:** All three native binaries enforce identical fail-closed guards: `1` (bad argc), `2` (input open/fstat/lseek/mmap or `< 128 B`), `3` (bad magic/version, bounds/overflow, size mismatch, invalid CSR offsets, out-of-range group/service, unsorted or duplicate `svc_id`, `NaN`/`±Inf`, non-positive `q`/`p_alw`/`p_sub`, negative `p_med` in Period 0 or Period 1), `4` (output open failure, `fstat64` error, or TOCTOU-free input==output exact-path / open-descriptor `(st_dev, st_ino)` aliasing detected BEFORE `ftruncate(out_fd, 0)`), `5` (output `ftruncate`, `write`, or checked `close` failure), `6` (allocation failure), and `11` (numerical degeneracy: zero-denominator underflow or ANY IEEE-754 `0x7FF` `NaN`/`±Inf` in any of the `62,351` FP64 outputs).

---

## References

- Centers for Medicare & Medicaid Services (2025). *Medicare Inpatient Hospitals — by Provider and Service (DY23 / RY25)*. `data.cms.gov`, released May 22, 2025.
- Centers for Medicare & Medicaid Services (2026). *Medicare Inpatient Hospitals — by Provider and Service (DY24 / RY26)*. `data.cms.gov`, released April 23, 2026.
- Bennet, T. L. (1920). The Theory of Measurement of Changes in Cost of Living. *Journal of the Royal Statistical Society*, 83(3), 455–462.
- Hyndman, R. J., & Fan, Y. (1996). Sample Quantiles in Statistical Packages. *The American Statistician*, 50(4), 361–365.
- Skinner, J. (2011). Causes and Consequences of Regional Variations in Health Care. In *Handbook of Health Economics*, Vol. 2, pp. 45–93. Elsevier.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (claimsbench-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics is strictly better here (`0.88×` vs matched NEON-C / LLVM).** Memory-bandwidth-bound streaming pass: matched NEON-C wins compute by 1.14× (0.803 vs 0.914 ms), while raw ARM64 wins cold CLI wall time by 1.15× (3.84 vs 4.43 ms) due to 16.6 KB zero-dylib startup. Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C delivers faster execution, compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`CMS Medicare 292k Rows Bennet Price-Volume + HHI`) | **`0.914 ms`** (`1.00×`) | `0.803 ms` (**`0.88×`**) | `0.986 ms` (`1.08×`) | 6.691 ms (`7.3×` vs Python NumPy/Pandas) |
| **Binary Footprint & Imports** | **`16,638 B`**, `185` NEON/Q ops, **`0` libc/libm imports** | `34,064 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
