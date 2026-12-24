/*
 * claimsbench_c_simd.c - Matched NEON-Intrinsics C baseline for claimsbench-silicon.
 *
 * Compiled with:
 *   clang -O3 -mcpu=native -Wall -Wextra -Werror \
 *         baselines/c/claimsbench_c_simd.c -lm -o build/claimsbench_c_simd
 *
 * Mirrors the exact 128-bit ARM64 NEON FP64 (.2d) segmented multiply-accumulate,
 * HHI, and Bennet midpoint price-volume kernels of dist/claimsbench_arm64.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define IN_MAGIC_VER  0x000000014E454243ULL
#define OUT_MAGIC_VER 0x00000001544F4243ULL
#define IN_HDR_BYTES  128ULL
#define OUT_HDR_BYTES 192ULL

#define MAX_ROWS     10000000ULL
#define MAX_PROVS    1000000ULL
#define MAX_SERVICES 200000ULL
#define MAX_GROUPS   10000ULL

static inline uint64_t align16(uint64_t n) {
    return (n + 15ULL) & ~15ULL;
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ __volatile__("mrs %0, CNTFRQ_EL0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t ticks_to_ns(uint64_t ticks, uint64_t freq) {
    uint64_t q = ticks / freq;
    uint64_t r = ticks % freq;
    return q * 1000000000ULL + (r * 1000000000ULL) / freq;
}

static inline int is_finite_pos(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof(b));
    if (((b >> 52) & 0x7FFULL) == 0x7FFULL) return 0;
    return x > 0.0;
}

static inline int is_finite_nonneg(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof(b));
    if (((b >> 52) & 0x7FFULL) == 0x7FFULL) return 0;
    return x >= 0.0;
}

static inline int is_finite_f64(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof(b));
    return ((b >> 52) & 0x7FFULL) != 0x7FFULL;
}

static int check_all_finite(const double *a, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t b;
        memcpy(&b, &a[i], sizeof(b));
        if ((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) {
            return 0;
        }
    }
    return 1;
}

typedef struct {
    const uint32_t *prov_offsets;
    const uint32_t *prov_group;
    const uint32_t *svc_id;
    const double   *q;
    const double   *p_alw;
    const double   *p_sub;
    const double   *p_med;
    uint64_t        n_prov;
    uint64_t        n_rows;
} PeriodView;

static uint64_t map_period(const uint8_t *base, uint64_t off, uint64_t n_prov, uint64_t n_rows, PeriodView *pv) {
    pv->n_prov = n_prov;
    pv->n_rows = n_rows;
    pv->prov_offsets = (const uint32_t *)(base + off); off += align16((n_prov + 1ULL) * 4ULL);
    pv->prov_group   = (const uint32_t *)(base + off); off += align16(n_prov * 4ULL);
    pv->svc_id       = (const uint32_t *)(base + off); off += align16(n_rows * 4ULL);
    pv->q            = (const double *)(base + off);   off += align16(n_rows * 8ULL);
    pv->p_alw        = (const double *)(base + off);   off += align16(n_rows * 8ULL);
    pv->p_sub        = (const double *)(base + off);   off += align16(n_rows * 8ULL);
    pv->p_med        = (const double *)(base + off);   off += align16(n_rows * 8ULL);
    return off;
}

static int validate_period(const PeriodView *pv, uint64_t n_services, uint64_t n_groups) {
    if (pv->prov_offsets[0] != 0U) return 0;
    if ((uint64_t)pv->prov_offsets[pv->n_prov] != pv->n_rows) return 0;
    for (uint64_t p = 0; p < pv->n_prov; ++p) {
        uint32_t s = pv->prov_offsets[p];
        uint32_t e = pv->prov_offsets[p + 1];
        if (e <= s || (uint64_t)e > pv->n_rows) return 0;
        if ((uint64_t)pv->prov_group[p] >= n_groups) return 0;
        uint32_t prev = 0;
        for (uint32_t i = s; i < e; ++i) {
            uint32_t sid = pv->svc_id[i];
            if ((uint64_t)sid >= n_services) return 0;
            if (i > s && sid <= prev) return 0;
            prev = sid;
        }
    }
    for (uint64_t i = 0; i < pv->n_rows; ++i) {
        if (!is_finite_pos(pv->q[i])) return 0;
        if (!is_finite_pos(pv->p_alw[i])) return 0;
        if (!is_finite_pos(pv->p_sub[i])) return 0;
        if (!is_finite_nonneg(pv->p_med[i])) return 0;
    }
    return 1;
}

static void heapsort_f64(double *a, uint64_t n) {
    if (n < 2ULL) return;
    uint64_t start = n / 2ULL;
    uint64_t end = n;
    while (end > 1ULL) {
        if (start > 0ULL) {
            start--;
        } else {
            end--;
            double tmp = a[end];
            a[end] = a[0];
            a[0] = tmp;
        }
        uint64_t root = start;
        while (2ULL * root + 1ULL < end) {
            uint64_t child = 2ULL * root + 1ULL;
            if (child + 1ULL < end && a[child] < a[child + 1ULL]) {
                child++;
            }
            if (a[root] < a[child]) {
                double tmp = a[root];
                a[root] = a[child];
                a[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
}

static inline double linear_percentile_sorted(const double *a, uint64_t n, double q) {
    if (n == 0ULL) return 0.0;
    if (n == 1ULL) return a[0];
    double pos = q * (double)(n - 1ULL);
    uint64_t idx = (uint64_t)pos;
    if (idx + 1ULL < n) {
        double frac = pos - (double)idx;
        return a[idx] + frac * (a[idx + 1ULL] - a[idx]);
    }
    return a[n - 1ULL];
}

typedef struct {
    double *row_c_alw;
    double *row_p_bar;
    double *sort_buf;
    uint32_t *grp_offsets;
    uint32_t *grp_cursor;
    uint32_t *grp_members;
} Scratch;

static int compute_period_neon(
    const PeriodView *pv,
    uint64_t n_services,
    uint64_t n_groups,
    Scratch *sc,
    double *svc_Q,
    double *svc_C,
    double *svc_p,
    double *grp_Q,
    double *grp_C,
    double *prov_Q,
    double *prov_C,
    double *prov_C_std,
    double *prov_int,
    double *prov_hhi,
    double *prov_acr,
    double *prov_mcr,
    double *prov_z_int,
    double *prov_z_acr,
    double *prov_z_hhi,
    double *grp_count,
    double *grp_int_mean,
    double *grp_int_var,
    double *grp_int_p90,
    double *grp_int_p99,
    double *grp_acr_mean,
    double *grp_acr_var,
    double *grp_acr_p90,
    double *grp_acr_p99,
    double *grp_hhi_mean,
    double *grp_hhi_var,
    double *grp_hhi_p90,
    double *grp_hhi_p99,
    double *tot_C_out,
    double *tot_sub_out,
    double *tot_med_out,
    double *nat_p90_acr,
    double *nat_p99_acr,
    double *nat_p90_int,
    double *nat_p99_int,
    double *nat_p90_hhi,
    double *nat_p99_hhi,
    int full_group_stats
) {
    const uint64_t n_rows = pv->n_rows;
    const uint64_t n_prov = pv->n_prov;

    memset(svc_Q, 0, n_services * sizeof(double));
    memset(svc_C, 0, n_services * sizeof(double));
    memset(grp_Q, 0, n_groups * sizeof(double));
    memset(grp_C, 0, n_groups * sizeof(double));
    memset(sc->grp_offsets, 0, (n_groups + 1ULL) * sizeof(uint32_t));

    /* Pass 1A: 4-wide NEON FP64 row allowed-spend materialization */
    uint64_t i = 0;
#if defined(__aarch64__)
    for (; i + 4ULL <= n_rows; i += 4ULL) {
        float64x2_t q0 = vld1q_f64(pv->q + i);
        float64x2_t q1 = vld1q_f64(pv->q + i + 2ULL);
        vst1q_f64(sc->row_c_alw + i,        vmulq_f64(q0, vld1q_f64(pv->p_alw + i)));
        vst1q_f64(sc->row_c_alw + i + 2ULL, vmulq_f64(q1, vld1q_f64(pv->p_alw + i + 2ULL)));
    }
#endif
    for (; i < n_rows; ++i) {
        sc->row_c_alw[i] = pv->q[i] * pv->p_alw[i];
    }

    /* Pass 1B: Service-level totals & national benchmark mean prices */
    for (uint64_t r = 0; r < n_rows; ++r) {
        uint32_t sid = pv->svc_id[r];
        svc_Q[sid] += pv->q[r];
        svc_C[sid] += sc->row_c_alw[r];
    }

    uint64_t k = 0;
#if defined(__aarch64__)
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vone  = vdupq_n_f64(1.0);
    for (; k + 2ULL <= n_services; k += 2ULL) {
        float64x2_t vq = vld1q_f64(svc_Q + k);
        float64x2_t vc = vld1q_f64(svc_C + k);
        uint64x2_t pos = vcgtq_f64(vq, vzero);
        float64x2_t safe_q = vbslq_f64(pos, vq, vone);
        float64x2_t vp = vbslq_f64(pos, vdivq_f64(vc, safe_q), vzero);
        vst1q_f64(svc_p + k, vp);
    }
#endif
    for (; k < n_services; ++k) {
        svc_p[k] = (svc_Q[k] > 0.0) ? (svc_C[k] / svc_Q[k]) : 0.0;
    }

    for (uint64_t r = 0; r < n_rows; ++r) {
        sc->row_p_bar[r] = svc_p[pv->svc_id[r]];
    }

    /* Pass 1C: Provider-level NEON .2d segmented multiply-accumulate & HHI */
    double tot_C = 0.0, tot_sub = 0.0, tot_med = 0.0;
    for (uint64_t p = 0; p < n_prov; ++p) {
        uint32_t s = pv->prov_offsets[p];
        uint32_t e = pv->prov_offsets[p + 1];
        uint32_t r = s;
        double sQ = 0.0, sC = 0.0, sStd = 0.0, sSub = 0.0, sMed = 0.0;
#if defined(__aarch64__)
        float64x2_t vQ0 = vdupq_n_f64(0.0), vQ1 = vdupq_n_f64(0.0);
        float64x2_t vC0 = vdupq_n_f64(0.0), vC1 = vdupq_n_f64(0.0);
        float64x2_t vS0 = vdupq_n_f64(0.0), vS1 = vdupq_n_f64(0.0);
        float64x2_t vU0 = vdupq_n_f64(0.0), vU1 = vdupq_n_f64(0.0);
        float64x2_t vM0 = vdupq_n_f64(0.0), vM1 = vdupq_n_f64(0.0);
        for (; r + 4U <= e; r += 4U) {
            float64x2_t q0 = vld1q_f64(pv->q + r);
            float64x2_t q1 = vld1q_f64(pv->q + r + 2U);
            vQ0 = vaddq_f64(vQ0, q0);
            vQ1 = vaddq_f64(vQ1, q1);
            vC0 = vaddq_f64(vC0, vld1q_f64(sc->row_c_alw + r));
            vC1 = vaddq_f64(vC1, vld1q_f64(sc->row_c_alw + r + 2U));
            vS0 = vfmaq_f64(vS0, q0, vld1q_f64(sc->row_p_bar + r));
            vS1 = vfmaq_f64(vS1, q1, vld1q_f64(sc->row_p_bar + r + 2U));
            vU0 = vfmaq_f64(vU0, q0, vld1q_f64(pv->p_sub + r));
            vU1 = vfmaq_f64(vU1, q1, vld1q_f64(pv->p_sub + r + 2U));
            vM0 = vfmaq_f64(vM0, q0, vld1q_f64(pv->p_med + r));
            vM1 = vfmaq_f64(vM1, q1, vld1q_f64(pv->p_med + r + 2U));
        }
        vQ0 = vaddq_f64(vQ0, vQ1);
        vC0 = vaddq_f64(vC0, vC1);
        vS0 = vaddq_f64(vS0, vS1);
        vU0 = vaddq_f64(vU0, vU1);
        vM0 = vaddq_f64(vM0, vM1);
        for (; r + 2U <= e; r += 2U) {
            float64x2_t q0 = vld1q_f64(pv->q + r);
            vQ0 = vaddq_f64(vQ0, q0);
            vC0 = vaddq_f64(vC0, vld1q_f64(sc->row_c_alw + r));
            vS0 = vfmaq_f64(vS0, q0, vld1q_f64(sc->row_p_bar + r));
            vU0 = vfmaq_f64(vU0, q0, vld1q_f64(pv->p_sub + r));
            vM0 = vfmaq_f64(vM0, q0, vld1q_f64(pv->p_med + r));
        }
        sQ   = vaddvq_f64(vQ0);
        sC   = vaddvq_f64(vC0);
        sStd = vaddvq_f64(vS0);
        sSub = vaddvq_f64(vU0);
        sMed = vaddvq_f64(vM0);
#endif
        for (; r < e; ++r) {
            double qi = pv->q[r];
            sQ   += qi;
            sC   += sc->row_c_alw[r];
            sStd += qi * sc->row_p_bar[r];
            sSub += qi * pv->p_sub[r];
            sMed += qi * pv->p_med[r];
        }
        if (!(sC > 0.0) || !(sStd > 0.0) || !(sSub > 0.0) ||
            !is_finite_f64(sC) || !is_finite_f64(sStd) || !is_finite_f64(sSub) || !is_finite_f64(sMed)) {
            return 11;
        }
        double inv_C = 1.0 / sC;
        double hhi_acc = 0.0;
        r = s;
#if defined(__aarch64__)
        float64x2_t vinv = vdupq_n_f64(inv_C);
        float64x2_t vh0 = vdupq_n_f64(0.0), vh1 = vdupq_n_f64(0.0);
        for (; r + 4U <= e; r += 4U) {
            float64x2_t sh0 = vmulq_f64(vld1q_f64(sc->row_c_alw + r), vinv);
            float64x2_t sh1 = vmulq_f64(vld1q_f64(sc->row_c_alw + r + 2U), vinv);
            vh0 = vfmaq_f64(vh0, sh0, sh0);
            vh1 = vfmaq_f64(vh1, sh1, sh1);
        }
        vh0 = vaddq_f64(vh0, vh1);
        for (; r + 2U <= e; r += 2U) {
            float64x2_t sh0 = vmulq_f64(vld1q_f64(sc->row_c_alw + r), vinv);
            vh0 = vfmaq_f64(vh0, sh0, sh0);
        }
        hhi_acc = vaddvq_f64(vh0);
#endif
        for (; r < e; ++r) {
            double sh = sc->row_c_alw[r] * inv_C;
            hhi_acc += sh * sh;
        }
        double hhi = 10000.0 * hhi_acc;
        double inten = sC / sStd;
        double acr = sC / sSub;
        double mcr = sMed / sC;
        if (!is_finite_f64(inten) || !is_finite_f64(acr) || !is_finite_f64(mcr) || !is_finite_f64(hhi)) {
            return 11;
        }
        prov_Q[p]     = sQ;
        prov_C[p]     = sC;
        prov_C_std[p] = sStd;
        prov_int[p]   = inten;
        prov_hhi[p]   = hhi;
        prov_acr[p]   = acr;
        prov_mcr[p]   = mcr;
        tot_C   += sC;
        tot_sub += sSub;
        tot_med += sMed;

        uint32_t g = pv->prov_group[p];
        grp_Q[g] += sQ;
        grp_C[g] += sC;
        sc->grp_offsets[g + 1U]++;
    }
    *tot_C_out = tot_C;
    *tot_sub_out = tot_sub;
    *tot_med_out = tot_med;

    for (uint64_t g = 0; g < n_groups; ++g) {
        sc->grp_offsets[g + 1ULL] += sc->grp_offsets[g];
        sc->grp_cursor[g] = sc->grp_offsets[g];
    }
    for (uint64_t p = 0; p < n_prov; ++p) {
        uint32_t g = pv->prov_group[p];
        sc->grp_members[sc->grp_cursor[g]++] = (uint32_t)p;
    }

    for (uint64_t g = 0; g < n_groups; ++g) {
        uint32_t s = sc->grp_offsets[g];
        uint32_t e = sc->grp_offsets[g + 1ULL];
        uint64_t cnt = (uint64_t)(e - s);
        if (full_group_stats) grp_count[g] = (double)cnt;
        if (cnt == 0ULL) {
            if (full_group_stats) {
                grp_int_mean[g] = grp_int_var[g] = grp_int_p90[g] = grp_int_p99[g] = 0.0;
                grp_acr_mean[g] = grp_acr_var[g] = grp_acr_p90[g] = grp_acr_p99[g] = 0.0;
                grp_hhi_mean[g] = grp_hhi_var[g] = grp_hhi_p90[g] = grp_hhi_p99[g] = 0.0;
            }
            continue;
        }
        double inv_cnt = 1.0 / (double)cnt;
        double sum_i = 0.0, sum_a = 0.0, sum_h = 0.0;
        for (uint32_t j = s; j < e; ++j) {
            uint32_t p = sc->grp_members[j];
            sum_i += prov_int[p];
            sum_a += prov_acr[p];
            if (full_group_stats) sum_h += prov_hhi[p];
        }
        double mi = sum_i * inv_cnt;
        double ma = sum_a * inv_cnt;
        double mh = sum_h * inv_cnt;

        double vi = 0.0, va = 0.0, vh = 0.0;
        for (uint32_t j = s; j < e; ++j) {
            uint32_t p = sc->grp_members[j];
            double di = prov_int[p] - mi;
            double da = prov_acr[p] - ma;
            vi += di * di;
            va += da * da;
            if (full_group_stats) {
                double dh = prov_hhi[p] - mh;
                vh += dh * dh;
            }
        }
        vi *= inv_cnt;
        va *= inv_cnt;
        vh *= inv_cnt;
        double sdi = sqrt(vi);
        double sda = sqrt(va);
        double sdh = sqrt(vh);
        for (uint32_t j = s; j < e; ++j) {
            uint32_t p = sc->grp_members[j];
            prov_z_int[p] = (sdi > 0.0) ? ((prov_int[p] - mi) / sdi) : 0.0;
            prov_z_acr[p] = (sda > 0.0) ? ((prov_acr[p] - ma) / sda) : 0.0;
            if (full_group_stats) {
                prov_z_hhi[p] = (sdh > 0.0) ? ((prov_hhi[p] - mh) / sdh) : 0.0;
            }
        }

        if (full_group_stats) {
            grp_int_mean[g] = mi; grp_int_var[g] = vi;
            grp_acr_mean[g] = ma; grp_acr_var[g] = va;
            grp_hhi_mean[g] = mh; grp_hhi_var[g] = vh;

            for (uint64_t j = 0; j < cnt; ++j) sc->sort_buf[j] = prov_int[sc->grp_members[s + j]];
            heapsort_f64(sc->sort_buf, cnt);
            grp_int_p90[g] = linear_percentile_sorted(sc->sort_buf, cnt, 0.90);
            grp_int_p99[g] = linear_percentile_sorted(sc->sort_buf, cnt, 0.99);

            for (uint64_t j = 0; j < cnt; ++j) sc->sort_buf[j] = prov_acr[sc->grp_members[s + j]];
            heapsort_f64(sc->sort_buf, cnt);
            grp_acr_p90[g] = linear_percentile_sorted(sc->sort_buf, cnt, 0.90);
            grp_acr_p99[g] = linear_percentile_sorted(sc->sort_buf, cnt, 0.99);

            for (uint64_t j = 0; j < cnt; ++j) sc->sort_buf[j] = prov_hhi[sc->grp_members[s + j]];
            heapsort_f64(sc->sort_buf, cnt);
            grp_hhi_p90[g] = linear_percentile_sorted(sc->sort_buf, cnt, 0.90);
            grp_hhi_p99[g] = linear_percentile_sorted(sc->sort_buf, cnt, 0.99);
        }
    }

    if (full_group_stats) {
        memcpy(sc->sort_buf, prov_acr, n_prov * sizeof(double));
        heapsort_f64(sc->sort_buf, n_prov);
        *nat_p90_acr = linear_percentile_sorted(sc->sort_buf, n_prov, 0.90);
        *nat_p99_acr = linear_percentile_sorted(sc->sort_buf, n_prov, 0.99);

        memcpy(sc->sort_buf, prov_int, n_prov * sizeof(double));
        heapsort_f64(sc->sort_buf, n_prov);
        *nat_p90_int = linear_percentile_sorted(sc->sort_buf, n_prov, 0.90);
        *nat_p99_int = linear_percentile_sorted(sc->sort_buf, n_prov, 0.99);

        memcpy(sc->sort_buf, prov_hhi, n_prov * sizeof(double));
        heapsort_f64(sc->sort_buf, n_prov);
        *nat_p90_hhi = linear_percentile_sorted(sc->sort_buf, n_prov, 0.90);
        *nat_p99_hhi = linear_percentile_sorted(sc->sort_buf, n_prov, 0.99);
    }

    return 0;
}

static void bennet_decompose_neon(
    uint64_t n,
    const double *Q0, const double *C0,
    const double *Q1, const double *C1,
    double *p0_out, double *p1_out,
    double *dC_out, double *vol_out, double *price_out, double *ee_out,
    double *sum_vol, double *sum_price, double *sum_ee, uint64_t *n_common
) {
    double sv = 0.0, sp = 0.0, se = 0.0;
    uint64_t nc = 0ULL;
    uint64_t k = 0ULL;
#if defined(__aarch64__)
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vone  = vdupq_n_f64(1.0);
    float64x2_t vhalf = vdupq_n_f64(0.5);
    float64x2_t v_sv  = vdupq_n_f64(0.0);
    float64x2_t v_sp  = vdupq_n_f64(0.0);
    float64x2_t v_se  = vdupq_n_f64(0.0);
    for (; k + 2ULL <= n; k += 2ULL) {
        float64x2_t vq0 = vld1q_f64(Q0 + k);
        float64x2_t vc0 = vld1q_f64(C0 + k);
        float64x2_t vq1 = vld1q_f64(Q1 + k);
        float64x2_t vc1 = vld1q_f64(C1 + k);
        uint64x2_t m0 = vcgtq_f64(vq0, vzero);
        uint64x2_t m1 = vcgtq_f64(vq1, vzero);
        uint64x2_t mb = vandq_u64(m0, m1);

        float64x2_t vp0 = vbslq_f64(m0, vdivq_f64(vc0, vbslq_f64(m0, vq0, vone)), vzero);
        float64x2_t vp1 = vbslq_f64(m1, vdivq_f64(vc1, vbslq_f64(m1, vq1, vone)), vzero);
        if (p0_out) vst1q_f64(p0_out + k, vp0);
        if (p1_out) vst1q_f64(p1_out + k, vp1);

        float64x2_t vdc = vsubq_f64(vc1, vc0);
        vst1q_f64(dC_out + k, vdc);

        float64x2_t vve = vmulq_f64(vmulq_f64(vhalf, vaddq_f64(vp1, vp0)), vsubq_f64(vq1, vq0));
        float64x2_t vpe = vmulq_f64(vmulq_f64(vhalf, vaddq_f64(vq1, vq0)), vsubq_f64(vp1, vp0));
        vve = vbslq_f64(mb, vve, vzero);
        vpe = vbslq_f64(mb, vpe, vzero);
        float64x2_t vee = vbslq_f64(mb, vzero, vdc);

        vst1q_f64(vol_out + k, vve);
        vst1q_f64(price_out + k, vpe);
        vst1q_f64(ee_out + k, vee);

        v_sv = vaddq_f64(v_sv, vve);
        v_sp = vaddq_f64(v_sp, vpe);
        v_se = vaddq_f64(v_se, vee);
        nc += (vgetq_lane_u64(mb, 0) != 0ULL) + (vgetq_lane_u64(mb, 1) != 0ULL);
    }
    sv = vaddvq_f64(v_sv);
    sp = vaddvq_f64(v_sp);
    se = vaddvq_f64(v_se);
#endif
    for (; k < n; ++k) {
        double q0 = Q0[k], c0 = C0[k], q1 = Q1[k], c1 = C1[k];
        double p0 = (q0 > 0.0) ? (c0 / q0) : 0.0;
        double p1 = (q1 > 0.0) ? (c1 / q1) : 0.0;
        if (p0_out) p0_out[k] = p0;
        if (p1_out) p1_out[k] = p1;
        double dc = c1 - c0;
        dC_out[k] = dc;
        if (q0 > 0.0 && q1 > 0.0) {
            double ve = 0.5 * (p1 + p0) * (q1 - q0);
            double pe = 0.5 * (q1 + q0) * (p1 - p0);
            vol_out[k] = ve;
            price_out[k] = pe;
            ee_out[k] = 0.0;
            sv += ve;
            sp += pe;
            nc++;
        } else {
            vol_out[k] = 0.0;
            price_out[k] = 0.0;
            ee_out[k] = dc;
            se += dc;
        }
    }
    if (sum_vol) *sum_vol = sv;
    if (sum_price) *sum_price = sp;
    if (sum_ee) *sum_ee = se;
    if (n_common) *n_common = nc;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    int in_fd = open(in_path, O_RDONLY);
    if (in_fd < 0) return 2;
    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0) { close(in_fd); return 2; }
    off_t fsz = lseek(in_fd, 0, SEEK_END);
    if (fsz < (off_t)IN_HDR_BYTES) { close(in_fd); return 2; }
    size_t file_size = (size_t)fsz;

    void *mapped = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
    if (mapped == MAP_FAILED) { close(in_fd); return 2; }

    /* Fast exact-path aliasing reject; authoritative TOCTOU-free fstat check runs at open/write */
    if (strcmp(in_path, out_path) == 0) {
        munmap(mapped, file_size);
        close(in_fd);
        return 4;
    }

    const uint64_t *hdr = (const uint64_t *)mapped;
    if (hdr[0] != IN_MAGIC_VER) { munmap(mapped, file_size); return 3; }
    uint64_t n_rows_0   = hdr[1];
    uint64_t n_rows_1   = hdr[2];
    uint64_t n_prov_0   = hdr[3];
    uint64_t n_prov_1   = hdr[4];
    uint64_t n_services = hdr[5];
    uint64_t n_groups   = hdr[6];

    if (n_rows_0 < 1ULL || n_rows_0 > MAX_ROWS ||
        n_rows_1 < 1ULL || n_rows_1 > MAX_ROWS ||
        n_prov_0 < 1ULL || n_prov_0 > MAX_PROVS ||
        n_prov_1 < 1ULL || n_prov_1 > MAX_PROVS ||
        n_prov_0 > n_rows_0 || n_prov_1 > n_rows_1 ||
        n_services < 1ULL || n_services > MAX_SERVICES ||
        n_groups < 1ULL || n_groups > MAX_GROUPS) {
        munmap(mapped, file_size);
        return 3;
    }

    PeriodView pv0, pv1;
    uint64_t off = map_period((const uint8_t *)mapped, IN_HDR_BYTES, n_prov_0, n_rows_0, &pv0);
    off = map_period((const uint8_t *)mapped, off, n_prov_1, n_rows_1, &pv1);
    if (off != (uint64_t)file_size) { munmap(mapped, file_size); return 3; }

    if (!validate_period(&pv0, n_services, n_groups) ||
        !validate_period(&pv1, n_services, n_groups)) {
        munmap(mapped, file_size);
        return 3;
    }

    uint64_t n_out_f64 = 9ULL * n_prov_0 + 10ULL * n_prov_1 + 10ULL * n_services + 21ULL * n_groups;
    size_t out_bytes = (size_t)(OUT_HDR_BYTES + n_out_f64 * 8ULL);
    uint8_t *out_buf = (uint8_t *)malloc(out_bytes);
    if (!out_buf) { munmap(mapped, file_size); close(in_fd); return 6; }

    uint64_t max_rows = (n_rows_0 > n_rows_1) ? n_rows_0 : n_rows_1;
    uint64_t max_prov = (n_prov_0 > n_prov_1) ? n_prov_0 : n_prov_1;

    Scratch sc;
    sc.row_c_alw   = (double *)malloc((size_t)(align16(max_rows * sizeof(double))));
    sc.row_p_bar   = (double *)malloc((size_t)(align16(max_rows * sizeof(double))));
    sc.sort_buf    = (double *)malloc((size_t)(max_prov * sizeof(double)));
    sc.grp_offsets = (uint32_t *)malloc((size_t)((n_groups + 1ULL) * sizeof(uint32_t)));
    sc.grp_cursor  = (uint32_t *)malloc((size_t)(n_groups * sizeof(uint32_t)));
    sc.grp_members = (uint32_t *)malloc((size_t)(max_prov * sizeof(uint32_t)));
    if (!sc.row_c_alw || !sc.row_p_bar ||
        !sc.sort_buf || !sc.grp_offsets || !sc.grp_cursor || !sc.grp_members) {
        return 6;
    }

    double *cur = (double *)(out_buf + OUT_HDR_BYTES);
    double *p0_Q = cur; cur += n_prov_0;
    double *p0_C = cur; cur += n_prov_0;
    double *p0_C_std = cur; cur += n_prov_0;
    double *p0_int = cur; cur += n_prov_0;
    double *p0_hhi = cur; cur += n_prov_0;
    double *p0_acr = cur; cur += n_prov_0;
    double *p0_mcr = cur; cur += n_prov_0;
    double *p0_z_int = cur; cur += n_prov_0;
    double *p0_z_acr = cur; cur += n_prov_0;

    double *p1_Q = cur; cur += n_prov_1;
    double *p1_C = cur; cur += n_prov_1;
    double *p1_C_std = cur; cur += n_prov_1;
    double *p1_int = cur; cur += n_prov_1;
    double *p1_hhi = cur; cur += n_prov_1;
    double *p1_acr = cur; cur += n_prov_1;
    double *p1_mcr = cur; cur += n_prov_1;
    double *p1_z_int = cur; cur += n_prov_1;
    double *p1_z_acr = cur; cur += n_prov_1;
    double *p1_z_hhi = cur; cur += n_prov_1;

    double *svc_Q0 = cur; cur += n_services;
    double *svc_C0 = cur; cur += n_services;
    double *svc_p0 = cur; cur += n_services;
    double *svc_Q1 = cur; cur += n_services;
    double *svc_C1 = cur; cur += n_services;
    double *svc_p1 = cur; cur += n_services;
    double *svc_dC = cur; cur += n_services;
    double *svc_vol = cur; cur += n_services;
    double *svc_prc = cur; cur += n_services;
    double *svc_ee  = cur; cur += n_services;

    double *grp_Q0 = cur; cur += n_groups;
    double *grp_C0 = cur; cur += n_groups;
    double *grp_Q1 = cur; cur += n_groups;
    double *grp_C1 = cur; cur += n_groups;
    double *grp_dC = cur; cur += n_groups;
    double *grp_vol = cur; cur += n_groups;
    double *grp_prc = cur; cur += n_groups;
    double *grp_ee  = cur; cur += n_groups;
    double *grp_cnt1 = cur; cur += n_groups;
    double *grp_im1 = cur; cur += n_groups;
    double *grp_iv1 = cur; cur += n_groups;
    double *grp_ip90 = cur; cur += n_groups;
    double *grp_ip99 = cur; cur += n_groups;
    double *grp_am1 = cur; cur += n_groups;
    double *grp_av1 = cur; cur += n_groups;
    double *grp_ap90 = cur; cur += n_groups;
    double *grp_ap99 = cur; cur += n_groups;
    double *grp_hm1 = cur; cur += n_groups;
    double *grp_hv1 = cur; cur += n_groups;
    double *grp_hp90 = cur; cur += n_groups;
    double *grp_hp99 = cur; cur += n_groups;

    double tot_c0 = 0.0, tot_sub_0 = 0.0, tot_med_0 = 0.0;
    double tot_c1 = 0.0, tot_sub_1 = 0.0, tot_med_1 = 0.0;
    double nat_p90_acr = 0.0, nat_p99_acr = 0.0;
    double nat_p90_int = 0.0, nat_p99_int = 0.0;
    double nat_p90_hhi = 0.0, nat_p99_hhi = 0.0;
    double tot_vol = 0.0, tot_prc = 0.0, tot_ee = 0.0;
    uint64_t n_common_svc = 0ULL;

    /* Pre-touch ALL output and scratch pages identically to ARM64 before starting compute timer */
    memset(out_buf, 0, out_bytes);
    memset(sc.row_c_alw, 0, (size_t)(align16(max_rows * sizeof(double))));
    memset(sc.row_p_bar, 0, (size_t)(align16(max_rows * sizeof(double))));
    memset(sc.sort_buf, 0, (size_t)(max_prov * sizeof(double)));
    memset(sc.grp_offsets, 0, (size_t)((n_groups + 1ULL) * sizeof(uint32_t)));
    memset(sc.grp_cursor, 0, (size_t)(n_groups * sizeof(uint32_t)));
    memset(sc.grp_members, 0, (size_t)(max_prov * sizeof(uint32_t)));
    __asm__ __volatile__("" : : "r"(out_buf), "r"(sc.row_c_alw), "r"(sc.row_p_bar),
                         "r"(sc.sort_buf), "r"(sc.grp_offsets), "r"(sc.grp_cursor), "r"(sc.grp_members) : "memory");

    uint64_t t_start = read_cntvct();
    uint64_t freq_hz = read_cntfrq();

    int rc0 = compute_period_neon(
        &pv0, n_services, n_groups, &sc,
        svc_Q0, svc_C0, svc_p0, grp_Q0, grp_C0,
        p0_Q, p0_C, p0_C_std, p0_int, p0_hhi, p0_acr, p0_mcr, p0_z_int, p0_z_acr, NULL,
        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        &tot_c0, &tot_sub_0, &tot_med_0, NULL, NULL, NULL, NULL, NULL, NULL, 0
    );
    if (rc0 != 0) return rc0;

    int rc1 = compute_period_neon(
        &pv1, n_services, n_groups, &sc,
        svc_Q1, svc_C1, svc_p1, grp_Q1, grp_C1,
        p1_Q, p1_C, p1_C_std, p1_int, p1_hhi, p1_acr, p1_mcr, p1_z_int, p1_z_acr, p1_z_hhi,
        grp_cnt1, grp_im1, grp_iv1, grp_ip90, grp_ip99,
        grp_am1, grp_av1, grp_ap90, grp_ap99,
        grp_hm1, grp_hv1, grp_hp90, grp_hp99,
        &tot_c1, &tot_sub_1, &tot_med_1,
        &nat_p90_acr, &nat_p99_acr, &nat_p90_int, &nat_p99_int, &nat_p90_hhi, &nat_p99_hhi, 1
    );
    if (rc1 != 0) return rc1;

    bennet_decompose_neon(
        n_services, svc_Q0, svc_C0, svc_Q1, svc_C1,
        svc_p0, svc_p1, svc_dC, svc_vol, svc_prc, svc_ee,
        &tot_vol, &tot_prc, &tot_ee, &n_common_svc
    );
    bennet_decompose_neon(
        n_groups, grp_Q0, grp_C0, grp_Q1, grp_C1,
        NULL, NULL, grp_dC, grp_vol, grp_prc, grp_ee,
        NULL, NULL, NULL, NULL
    );

    uint64_t *ohdr_u = (uint64_t *)out_buf;
    double *ohdr_f = (double *)(out_buf + 64);
    ohdr_f[0]  = tot_c0;
    ohdr_f[1]  = tot_c1;
    ohdr_f[2]  = tot_vol;
    ohdr_f[3]  = tot_prc;
    ohdr_f[4]  = tot_ee;
    ohdr_f[5]  = nat_p90_acr;
    ohdr_f[6]  = nat_p99_acr;
    ohdr_f[7]  = nat_p90_int;
    ohdr_f[8]  = nat_p99_int;
    ohdr_f[9]  = nat_p90_hhi;
    ohdr_f[10] = nat_p99_hhi;
    ohdr_f[11] = tot_sub_0;
    ohdr_f[12] = tot_sub_1;
    ohdr_f[13] = tot_med_0;
    ohdr_f[14] = tot_med_1;
    ohdr_u[23] = n_common_svc;

    /* Full post-compute IEEE-754 0x7FF finiteness guard across ALL 15 header + all payload FP64 values */
    if (!check_all_finite(ohdr_f, 15ULL) ||
        !check_all_finite((const double *)(out_buf + OUT_HDR_BYTES), n_out_f64)) {
        return 11;
    }

    uint64_t t_end = read_cntvct();
    uint64_t ticks = t_end - t_start;
    uint64_t compute_ns = ticks_to_ns(ticks, freq_hz);

    ohdr_u[0] = OUT_MAGIC_VER;
    ohdr_u[1] = n_prov_0;
    ohdr_u[2] = n_prov_1;
    ohdr_u[3] = n_services;
    ohdr_u[4] = n_groups;
    ohdr_u[5] = ticks;
    ohdr_u[6] = freq_hz;
    ohdr_u[7] = compute_ns;

    /* TOCTOU-free output aliasing guard: open without O_TRUNC, fstat(out_fd), compare, THEN ftruncate */
    int out_fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) { close(in_fd); return 4; }
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) {
        close(out_fd);
        close(in_fd);
        return 4;
    }
    if (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) {
        close(out_fd);
        close(in_fd);
        return 4;
    }
    if (ftruncate(out_fd, 0) != 0) {
        close(out_fd);
        close(in_fd);
        return 5;
    }
    size_t written = 0;
    while (written < out_bytes) {
        ssize_t n = write(out_fd, out_buf + written, out_bytes - written);
        if (n <= 0) { close(out_fd); close(in_fd); return 5; }
        written += (size_t)n;
    }
    if (close(out_fd) != 0) { close(in_fd); return 5; }

    free(sc.row_c_alw); free(sc.row_p_bar);
    free(sc.sort_buf); free(sc.grp_offsets); free(sc.grp_cursor); free(sc.grp_members);
    free(out_buf);
    munmap(mapped, file_size);
    close(in_fd);
    return 0;
}
