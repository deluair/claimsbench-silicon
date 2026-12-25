#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O executable emitter for claimsbench-silicon.

Emits `dist/claimsbench_arm64` directly from raw 32-bit AArch64 + 128-bit NEON FP64
instruction words — zero C compiler, zero assembler, zero linker, zero libc/libm imports,
direct XNU `svc #0x80` syscalls, and inline SHA-256 `LC_CODE_SIGNATURE`.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm  # noqa: E402
from silicon.macho import emit_macho_arm64  # noqa: E402
from silicon.protocol import (  # noqa: E402
    EXIT_BAD_ARGC,
    EXIT_BAD_INPUT,
    EXIT_NUMERICAL_DEGENERACY,
    IN_HEADER_BYTES,
    IN_MAGIC_VER,
    MAX_GROUPS,
    MAX_PROVS,
    MAX_ROWS,
    MAX_SERVICES,
    OUT_HEADER_BYTES,
    OUT_MAGIC_VER,
)
from silicon.runtime_helpers import (  # noqa: E402
    SYS_CLOSE,
    emit_check_not_same_path_subroutine,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_write_file_subroutine,
)

# 4 KiB anonymous context block anchored in callee-saved register x28
CTX_REG = 28
CTX_BYTES = 4096

CTX_IN_PTR = 0x000
CTX_IN_SIZE = 0x008
CTX_IN_DEV = 0x010
CTX_IN_INO = 0x018
CTX_IN_PATH = 0x020
CTX_OUT_PATH = 0x028
CTX_N_ROWS_0 = 0x030
CTX_N_ROWS_1 = 0x038
CTX_N_PROV_0 = 0x040
CTX_N_PROV_1 = 0x048
CTX_N_SERVICES = 0x050
CTX_N_GROUPS = 0x058
CTX_OUT_BUF = 0x060
CTX_OUT_BYTES = 0x068
CTX_SC_CALW = 0x070
CTX_SC_PBAR = 0x078
CTX_SC_SORT = 0x080
CTX_SC_GOFF = 0x088
CTX_SC_GCUR = 0x090
CTX_SC_GMEM = 0x098
CTX_IN_FD = 0x3F0
CTX_N_OUT_F64 = 0x3F8

# Period 0 input pointers (7 * 8 B)
CTX_P0_IN_OFF = 0x0A0
CTX_P0_IN_GRP = 0x0A8
CTX_P0_IN_SVC = 0x0B0
CTX_P0_IN_Q = 0x0B8
CTX_P0_IN_ALW = 0x0C0
CTX_P0_IN_SUB = 0x0C8
CTX_P0_IN_MED = 0x0D0

# Period 1 input pointers (7 * 8 B)
CTX_P1_IN_OFF = 0x0E0
CTX_P1_IN_GRP = 0x0E8
CTX_P1_IN_SVC = 0x0F0
CTX_P1_IN_Q = 0x0F8
CTX_P1_IN_ALW = 0x100
CTX_P1_IN_SUB = 0x108
CTX_P1_IN_MED = 0x110

# Active period descriptor block populated before _compute_period
CTX_CUR_N_ROWS = 0x120
CTX_CUR_N_PROV = 0x128
CTX_CUR_FULL = 0x130
CTX_CUR_IN_OFF = 0x138
CTX_CUR_IN_GRP = 0x140
CTX_CUR_IN_SVC = 0x148
CTX_CUR_IN_Q = 0x150
CTX_CUR_IN_ALW = 0x158
CTX_CUR_IN_SUB = 0x160
CTX_CUR_IN_MED = 0x168

CTX_CUR_SVC_Q = 0x170
CTX_CUR_SVC_C = 0x178
CTX_CUR_SVC_P = 0x180
CTX_CUR_GRP_Q = 0x188
CTX_CUR_GRP_C = 0x190

CTX_CUR_PROV_Q = 0x198
CTX_CUR_PROV_C = 0x1A0
CTX_CUR_PROV_CSTD = 0x1A8
CTX_CUR_PROV_INT = 0x1B0
CTX_CUR_PROV_HHI = 0x1B8
CTX_CUR_PROV_ACR = 0x1C0
CTX_CUR_PROV_MCR = 0x1C8
CTX_CUR_PROV_ZINT = 0x1D0
CTX_CUR_PROV_ZACR = 0x1D8
CTX_CUR_PROV_ZHHI = 0x1E0

CTX_CUR_GRP_CNT = 0x1E8
CTX_CUR_GRP_IM = 0x1F0
CTX_CUR_GRP_IV = 0x1F8
CTX_CUR_GRP_IP90 = 0x200
CTX_CUR_GRP_IP99 = 0x208
CTX_CUR_GRP_AM = 0x210
CTX_CUR_GRP_AV = 0x218
CTX_CUR_GRP_AP90 = 0x220
CTX_CUR_GRP_AP99 = 0x228
CTX_CUR_GRP_HM = 0x230
CTX_CUR_GRP_HV = 0x238
CTX_CUR_GRP_HP90 = 0x240
CTX_CUR_GRP_HP99 = 0x248

CTX_CUR_TOT_C = 0x250
CTX_CUR_TOT_SUB = 0x258
CTX_CUR_TOT_MED = 0x260
CTX_CUR_NP90_ACR = 0x268
CTX_CUR_NP99_ACR = 0x270
CTX_CUR_NP90_INT = 0x278
CTX_CUR_NP99_INT = 0x280
CTX_CUR_NP90_HHI = 0x288
CTX_CUR_NP99_HHI = 0x290

# Output array anchors
CTX_P0_OUT_BASE = 0x2A0
CTX_P1_OUT_BASE = 0x2A8
CTX_SVC_Q0 = 0x2B0
CTX_SVC_C0 = 0x2B8
CTX_SVC_P0 = 0x2C0
CTX_SVC_Q1 = 0x2C8
CTX_SVC_C1 = 0x2D0
CTX_SVC_P1 = 0x2D8
CTX_SVC_DC = 0x2E0
CTX_SVC_VOL = 0x2E8
CTX_SVC_PRC = 0x2F0
CTX_SVC_EE = 0x2F8

CTX_GRP_Q0 = 0x300
CTX_GRP_C0 = 0x308
CTX_GRP_Q1 = 0x310
CTX_GRP_C1 = 0x318
CTX_GRP_DC = 0x320
CTX_GRP_VOL = 0x328
CTX_GRP_PRC = 0x330
CTX_GRP_EE = 0x338
CTX_GRP_CNT1 = 0x340
CTX_GRP_IM1 = 0x348
CTX_GRP_IV1 = 0x350
CTX_GRP_IP90 = 0x358
CTX_GRP_IP99 = 0x360
CTX_GRP_AM1 = 0x368
CTX_GRP_AV1 = 0x370
CTX_GRP_AP90 = 0x378
CTX_GRP_AP99 = 0x380
CTX_GRP_HM1 = 0x388
CTX_GRP_HV1 = 0x390
CTX_GRP_HP90 = 0x398
CTX_GRP_HP99 = 0x3A0

# Timer & national summaries
CTX_T_START = 0x3A8
CTX_FREQ_HZ = 0x3B0
CTX_TOT_C0 = 0x3B8
CTX_TOT_SUB0 = 0x3C0
CTX_TOT_MED0 = 0x3C8
CTX_TOT_VOL = 0x3D0
CTX_TOT_PRC = 0x3D8
CTX_TOT_EE = 0x3E0
CTX_N_COMMON = 0x3E8

# Bennet call descriptor block
CTX_BEN_N = 0x400
CTX_BEN_Q0 = 0x408
CTX_BEN_C0 = 0x410
CTX_BEN_Q1 = 0x418
CTX_BEN_C1 = 0x420
CTX_BEN_P0 = 0x428
CTX_BEN_P1 = 0x430
CTX_BEN_DC = 0x438
CTX_BEN_VOL = 0x440
CTX_BEN_PRC = 0x448
CTX_BEN_EE = 0x450


def _emit_align16(asm: Arm64Asm, reg: int, tmp: int) -> None:
    """Round `reg` up to next 16-byte multiple: reg = (reg + 15) & ~15."""
    asm.add_imm(reg, reg, 15)
    asm.mov_imm64(tmp, 0xFFFFFFFFFFFFFFF0)
    asm.and_reg(reg, reg, tmp)


def _emit_check_pos_finite_d(asm: Arm64Asm, d_reg: int, tmp1: int, tmp2: int, bad_lbl: str) -> None:
    """Branch to `bad_lbl` unless d_reg is strictly positive (> 0.0) and finite (not NaN/Inf)."""
    asm.fmov_x_d(tmp1, d_reg)
    asm.cbz(tmp1, bad_lbl)
    asm.tbnz(tmp1, 63, bad_lbl)
    asm.ubfx(tmp2, tmp1, 52, 11)
    asm.cmp_imm(tmp2, 0x7FF)
    asm.b_cond("eq", bad_lbl)


def _emit_check_finite_d(asm: Arm64Asm, d_reg: int, tmp1: int, tmp2: int, bad_lbl: str) -> None:
    """Branch to `bad_lbl` if d_reg is NaN or +/-Inf."""
    asm.fmov_x_d(tmp1, d_reg)
    asm.ubfx(tmp2, tmp1, 52, 11)
    asm.cmp_imm(tmp2, 0x7FF)
    asm.b_cond("eq", bad_lbl)


def _emit_map_period_subroutine(asm: Arm64Asm) -> None:
    """Compute 16-byte aligned pointers for a Period payload and store them into ctx.

    Input:  x0 = cur_offset, x1 = n_prov, x2 = n_rows, x3 = dst_ctx_off_base (ptr into ctx)
    Output: x0 = next_offset
    Clobbers x4-x12.
    """
    asm.label("_map_period")
    asm.ldr(4, CTX_REG, CTX_IN_PTR)  # x4 = base_ptr

    # 1. prov_offsets: (n_prov + 1) * 4
    asm.add(5, 4, 0)
    asm.str(5, 3, 0)
    asm.add_imm(6, 1, 1)
    asm.lsl_imm(6, 6, 2)
    _emit_align16(asm, 6, 7)
    asm.add(0, 0, 6)

    # 2. prov_group: n_prov * 4
    asm.add(5, 4, 0)
    asm.str(5, 3, 8)
    asm.lsl_imm(6, 1, 2)
    _emit_align16(asm, 6, 7)
    asm.add(0, 0, 6)

    # 3. svc_id: n_rows * 4
    asm.add(5, 4, 0)
    asm.str(5, 3, 16)
    asm.lsl_imm(6, 2, 2)
    _emit_align16(asm, 6, 7)
    asm.add(0, 0, 6)

    # 4..7: q, p_alw, p_sub, p_med: each n_rows * 8 aligned to 16
    asm.lsl_imm(8, 2, 3)
    _emit_align16(asm, 8, 7)
    for slot_off in (24, 32, 40, 48):
        asm.add(5, 4, 0)
        asm.str(5, 3, slot_off)
        asm.add(0, 0, 8)
    asm.ret()


def _emit_validate_period_subroutine(asm: Arm64Asm) -> None:
    """Validate CSR offsets, peer groups, strictly increasing svc_id per provider, and FP64 finiteness/signs.

    Input:  x0 = ptr to 7 input pointers in ctx, x1 = n_prov, x2 = n_rows
    Exits with EXIT_BAD_INPUT (3) on any violation. Preserves x19-x28, FP, LR.
    """
    asm.label("_validate_period")
    asm.stp_pre(FP, LR, SP, -16)
    asm.ldr(3, 0, 0)   # x3 = prov_offsets
    asm.ldr(4, 0, 8)   # x4 = prov_group
    asm.ldr(5, 0, 16)  # x5 = svc_id
    asm.ldr(6, CTX_REG, CTX_N_SERVICES)
    asm.ldr(7, CTX_REG, CTX_N_GROUPS)

    # offsets[0] == 0
    asm.ldr_w(9, 3, 0)
    asm.cbnz(9, "_val_bad")
    # offsets[n_prov] == n_rows
    asm.ldr_w_reg_lsl2(9, 3, 1)
    asm.cmp(9, 2)
    asm.b_cond("ne", "_val_bad")

    # Provider loop p = 0..n_prov-1
    asm.movz(9, 0)  # p
    asm.label("_val_prov_loop")
    asm.cmp(9, 1)
    asm.b_cond("hs", "_val_prov_done")
    asm.ldr_w_reg_lsl2(10, 3, 9)  # s = offsets[p]
    asm.add_imm(11, 9, 1)
    asm.ldr_w_reg_lsl2(11, 3, 11)  # e = offsets[p+1]
    # require s < e <= n_rows
    asm.cmp(11, 10)
    asm.b_cond("ls", "_val_bad")
    asm.cmp(11, 2)
    asm.b_cond("hi", "_val_bad")
    # require prov_group[p] < n_groups
    asm.ldr_w_reg_lsl2(12, 4, 9)
    asm.cmp(12, 7)
    asm.b_cond("hs", "_val_bad")

    # Service ID strictly increasing within [s, e) and < n_services
    asm.mov(13, 10)  # i = s
    asm.ldr_w_reg_lsl2(14, 5, 13)  # prev = svc_id[s]
    asm.cmp(14, 6)
    asm.b_cond("hs", "_val_bad")
    asm.add_imm(13, 13, 1)
    asm.label("_val_svc_loop")
    asm.cmp(13, 11)
    asm.b_cond("hs", "_val_svc_done")
    asm.ldr_w_reg_lsl2(15, 5, 13)  # cur = svc_id[i]
    asm.cmp(15, 6)
    asm.b_cond("hs", "_val_bad")
    asm.cmp(15, 14)
    asm.b_cond("ls", "_val_bad")  # must be strictly > prev
    asm.mov(14, 15)
    asm.add_imm(13, 13, 1)
    asm.b("_val_svc_loop")
    asm.label("_val_svc_done")

    asm.add_imm(9, 9, 1)
    asm.b("_val_prov_loop")
    asm.label("_val_prov_done")

    # Validate finite & strictly positive q, p_alw, p_sub; finite & >= 0 p_med
    asm.ldr(3, 0, 24)  # q
    asm.ldr(4, 0, 32)  # p_alw
    asm.ldr(5, 0, 40)  # p_sub
    asm.ldr(6, 0, 48)  # p_med
    asm.movz(9, 0)     # i = 0
    asm.label("_val_fp_loop")
    asm.cmp(9, 2)
    asm.b_cond("hs", "_val_ok")

    for arr_reg in (3, 4, 5):
        asm.ldr_post(10, arr_reg, 8)
        asm.cbz(10, "_val_bad")
        asm.tbnz(10, 63, "_val_bad")
        asm.ubfx(11, 10, 52, 11)
        asm.cmp_imm(11, 0x7FF)
        asm.b_cond("eq", "_val_bad")

    # p_med: finite (exp != 0x7FF) and >= 0 (if sign bit 63 == 1, remaining 63 bits must be 0)
    asm.ldr_post(10, 6, 8)
    asm.ubfx(11, 10, 52, 11)
    asm.cmp_imm(11, 0x7FF)
    asm.b_cond("eq", "_val_bad")
    asm.tbz(10, 63, "_val_med_ok")
    asm.lsl_imm(11, 10, 1)
    asm.cbnz(11, "_val_bad")
    asm.label("_val_med_ok")

    asm.add_imm(9, 9, 1)
    asm.b("_val_fp_loop")

    asm.label("_val_bad")
    emit_exit(asm, EXIT_BAD_INPUT)

    asm.label("_val_ok")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_check_all_finite_subroutine(asm: Arm64Asm) -> None:
    """Verify every FP64 word in [x0, x0 + 8*x1) has IEEE-754 exponent != 0x7FF (not NaN/Inf).

    Input:  x0 = double *ptr, x1 = uint64 count
    Exits with EXIT_NUMERICAL_DEGENERACY (11) if ANY value is NaN or +/-Inf.
    Preserves x19-x28, FP, LR. Clobbers x0-x9.
    """
    asm.label("_check_all_finite")
    asm.movz(9, 0x7FF0, shift=48)  # x9 = 0x7FF0_0000_0000_0000 (11-bit exponent mask)
    asm.subs_imm(1, 1, 4)
    asm.b_cond("cc", "_caf_tail4")
    asm.label("_caf_loop4")
    asm.ldp_post(2, 3, 0, 16)
    asm.ldp_post(4, 5, 0, 16)
    asm.and_reg(6, 2, 9)
    asm.and_reg(7, 3, 9)
    asm.cmp(6, 9)
    asm.b_cond("eq", "_caf_bad")
    asm.cmp(7, 9)
    asm.b_cond("eq", "_caf_bad")
    asm.and_reg(6, 4, 9)
    asm.and_reg(7, 5, 9)
    asm.cmp(6, 9)
    asm.b_cond("eq", "_caf_bad")
    asm.cmp(7, 9)
    asm.b_cond("eq", "_caf_bad")
    asm.subs_imm(1, 1, 4)
    asm.b_cond("hs", "_caf_loop4")

    asm.label("_caf_tail4")
    asm.add_imm(1, 1, 4)
    asm.label("_caf_tail1")
    asm.cbz(1, "_caf_ok")
    asm.ldr_post(2, 0, 8)
    asm.and_reg(6, 2, 9)
    asm.cmp(6, 9)
    asm.b_cond("eq", "_caf_bad")
    asm.sub_imm(1, 1, 1)
    asm.b("_caf_tail1")

    asm.label("_caf_bad")
    emit_exit(asm, EXIT_NUMERICAL_DEGENERACY)

    asm.label("_caf_ok")
    asm.ret()


def _emit_heapsort_f64_subroutine(asm: Arm64Asm) -> None:
    """Iterative in-place O(n log n) ascending Heapsort on FP64 array.

    Uses hold-value sift-down with paired `ldp d1, d2` child loads, branchless
    `csel`/`fcsel` child selection (eliminating 50/50 branch mispredictions on
    every sift level), bottom-tested loops, and split build-heap / extract-max phases.

    Input:  x0 = double *a, x1 = uint64 n
    Preserves x19-x28, FP, LR. Clobbers x2-x7, d0-d3.
    """
    asm.label("_heapsort_f64")
    asm.cmp_imm(1, 2)
    asm.b_cond("cc", "_hs_done")
    asm.lsr_imm(2, 1, 1)         # x2 = start = n / 2
    asm.mov(3, 1)                # x3 = end = n

    # Phase 1: Build max-heap (start = n/2 - 1 down to 0)
    asm.label("_hs_build_outer")
    asm.sub_imm(2, 2, 1)
    asm.ldr_d_reg_lsl3(0, 0, 2)  # d0 = val = a[start]
    asm.mov(4, 2)                # x4 = root = start
    asm.lsl_imm(5, 4, 1)
    asm.add_imm(5, 5, 1)         # x5 = child = 2*root + 1 (< n since start < n/2)

    asm.label("_hs_b_sift")
    asm.add_imm(6, 5, 1)         # x6 = child + 1
    asm.add(7, 0, 5, shift_lsl=3)
    asm.cmp(6, 3)
    asm.b_cond("hs", "_hs_b_one_child")
    asm.ldp_d(1, 2, 7, 0)        # d1 = a[child], d2 = a[child+1]
    asm.fcmp_d(1, 2)
    asm.csel(5, 5, 6, "ge")      # branchless larger child index
    asm.fcsel_d(1, 1, 2, "ge")   # branchless larger child value

    asm.label("_hs_b_cmp")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_b_place")
    asm.str_d_reg_lsl3(1, 0, 4)  # a[root] = a[child]
    asm.mov(4, 5)                # root = child
    asm.lsl_imm(5, 4, 1)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 3)
    asm.b_cond("cc", "_hs_b_sift")

    asm.label("_hs_b_place")
    asm.str_d_reg_lsl3(0, 0, 4)  # a[root] = val (single write on landing)
    asm.cbnz(2, "_hs_build_outer")

    # Phase 2: Extract max (end = n - 1 down to 1)
    asm.label("_hs_ext_outer")
    asm.sub_imm(3, 3, 1)         # end--
    asm.ldr_d_reg_lsl3(0, 0, 3)  # d0 = val = a[end]
    asm.ldr_d(3, 0, 0)           # d3 = a[0] (current max)
    asm.str_d_reg_lsl3(3, 0, 3)  # a[end] = a[0]
    asm.movz(4, 0)               # root = 0
    asm.movz(5, 1)               # child = 1
    asm.cmp(5, 3)
    asm.b_cond("hs", "_hs_e_place")

    asm.label("_hs_e_sift")
    asm.add_imm(6, 5, 1)         # x6 = child + 1
    asm.add(7, 0, 5, shift_lsl=3)
    asm.cmp(6, 3)
    asm.b_cond("hs", "_hs_e_one_child")
    asm.ldp_d(1, 2, 7, 0)
    asm.fcmp_d(1, 2)
    asm.csel(5, 5, 6, "ge")
    asm.fcsel_d(1, 1, 2, "ge")

    asm.label("_hs_e_cmp")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_e_place")
    asm.str_d_reg_lsl3(1, 0, 4)
    asm.mov(4, 5)
    asm.lsl_imm(5, 4, 1)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 3)
    asm.b_cond("cc", "_hs_e_sift")

    asm.label("_hs_e_place")
    asm.str_d_reg_lsl3(0, 0, 4)
    asm.cmp_imm(3, 1)
    asm.b_cond("hi", "_hs_ext_outer")

    asm.label("_hs_done")
    asm.ret()

    # Cold 1-child landing pads (out-of-line so main sift loop is straight fall-through)
    asm.label("_hs_b_one_child")
    asm.ldr_d(1, 7, 0)
    asm.b("_hs_b_cmp")

    asm.label("_hs_e_one_child")
    asm.ldr_d(1, 7, 0)
    asm.b("_hs_e_cmp")


def _emit_linear_pct_subroutine(asm: Arm64Asm) -> None:
    """Compute Type-7 linear-interpolated percentile on sorted ascending FP64 array.

    Input:  x0 = sorted double *a, x1 = n, d0 = q in [0, 1]
    Output: d0 = percentile value
    Clobbers x2-x4, d1-d4.
    """
    asm.label("_linear_pct")
    asm.cbnz(1, "_lp_nonzero")
    asm.movi_2d_zero(0)
    asm.ret()

    asm.label("_lp_nonzero")
    asm.cmp_imm(1, 1)
    asm.b_cond("ne", "_lp_general")
    asm.ldr_d(0, 0, 0)
    asm.ret()

    asm.label("_lp_general")
    asm.sub_imm(2, 1, 1)       # x2 = n - 1
    asm.ucvtf_d_x(1, 2)        # d1 = (double)(n - 1)
    asm.fmul_d(1, 0, 1)        # d1 = pos = q * (n - 1)
    asm.fcvtzs_x_d(3, 1)       # x3 = idx = floor(pos) (pos >= 0)
    asm.add_imm(4, 3, 1)       # x4 = idx + 1
    asm.cmp(4, 1)
    asm.b_cond("hs", "_lp_last")
    asm.ucvtf_d_x(2, 3)        # d2 = (double)idx
    asm.fsub_d(2, 1, 2)        # d2 = frac = pos - idx
    asm.ldr_d_reg_lsl3(3, 0, 3)  # d3 = a[idx]
    asm.ldr_d_reg_lsl3(4, 0, 4)  # d4 = a[idx + 1]
    asm.fsub_d(4, 4, 3)        # d4 = a[idx+1] - a[idx]
    asm.fmadd_d(0, 2, 4, 3)    # d0 = a[idx] + frac * (a[idx+1] - a[idx])
    asm.ret()

    asm.label("_lp_last")
    asm.ldr_d_reg_lsl3(0, 0, 2)  # a[n - 1]
    asm.ret()


def _emit_zero_u64_loop(asm: Arm64Asm, ptr_reg: int, count_reg: int, rem_reg: int, lbl: str) -> None:
    """Zero `count_reg` 64-bit words starting at `ptr_reg` using 32-byte NEON stores + 8-byte tail."""
    asm.movi_2d_zero(0)
    asm.mov(rem_reg, count_reg)
    asm.subs_imm(rem_reg, rem_reg, 4)
    asm.b_cond("cc", f"{lbl}_t4")
    asm.label(f"{lbl}_v4")
    asm.stp_q_post(0, 0, ptr_reg, 32)
    asm.subs_imm(rem_reg, rem_reg, 4)
    asm.b_cond("hs", f"{lbl}_v4")
    asm.label(f"{lbl}_t4")
    asm.add_imm(rem_reg, rem_reg, 4)
    asm.label(f"{lbl}_t1")
    asm.cbz(rem_reg, f"{lbl}_done")
    asm.str_d_post(0, ptr_reg, 8)
    asm.sub_imm(rem_reg, rem_reg, 1)
    asm.b(f"{lbl}_t1")
    asm.label(f"{lbl}_done")


def _emit_compute_period_subroutine(asm: Arm64Asm) -> None:
    """Compute service benchmarks, provider NEON .2d actual/std spend & HHI, and peer-group stats.

    Reads active period descriptor from `ctx` (x28). Preserves x19-x28, FP, LR.
    """
    asm.label("_compute_period")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)

    asm.ldr(19, CTX_REG, CTX_CUR_N_ROWS)    # x19 = n_rows
    asm.ldr(20, CTX_REG, CTX_CUR_N_PROV)    # x20 = n_prov
    asm.ldr(21, CTX_REG, CTX_N_SERVICES)    # x21 = n_services
    asm.ldr(22, CTX_REG, CTX_N_GROUPS)      # x22 = n_groups

    # Zero svc_QC (interleaved 2*n_services f64s), grp_Q, grp_C, sc_grp_offsets[0..n_groups]
    asm.ldr(0, CTX_REG, CTX_SC_PBAR)  # reused as L1D-hot interleaved svc_QC[k] = {Q, C}
    asm.lsl_imm(2, 21, 1)             # 2 * n_services u64s
    _emit_zero_u64_loop(asm, 0, 2, 1, "_cp_z_sqc")
    asm.ldr(0, CTX_REG, CTX_CUR_GRP_Q)
    _emit_zero_u64_loop(asm, 0, 22, 1, "_cp_z_gq")
    asm.ldr(0, CTX_REG, CTX_CUR_GRP_C)
    _emit_zero_u64_loop(asm, 0, 22, 1, "_cp_z_gc")

    asm.ldr(0, CTX_REG, CTX_SC_GOFF)
    asm.add_imm(2, 22, 1)  # n_groups + 1 uint32s
    asm.movz(1, 0)
    asm.label("_cp_z_goff")
    asm.cmp(1, 2)
    asm.b_cond("hs", "_cp_z_goff_done")
    asm.movz(3, 0)
    asm.str_w_reg_lsl2(3, 0, 1)
    asm.add_imm(1, 1, 1)
    asm.b("_cp_z_goff")
    asm.label("_cp_z_goff_done")

    # ---------------- Fused Pass 1A+1B: 4-wide NEON row_c_alw + NEON .2d Interleaved svc_QC Scatter ----------------
    asm.ldr(0, CTX_REG, CTX_CUR_IN_SVC)
    asm.ldr(1, CTX_REG, CTX_CUR_IN_Q)
    asm.ldr(2, CTX_REG, CTX_CUR_IN_ALW)
    asm.ldr(3, CTX_REG, CTX_SC_CALW)
    asm.ldr(4, CTX_REG, CTX_SC_PBAR)  # x4 = interleaved svc_QC[k] = {Q, C} (16 B/entry, L1D-hot)
    asm.mov(6, 19)  # rem = n_rows

    asm.subs_imm(6, 6, 4)
    asm.b_cond("cc", "_cp_p1ab_t4")
    asm.label("_cp_p1ab_vec4")
    asm.ldp_q_post(0, 1, 1, 32)       # v0=(q0,q1), v1=(q2,q3)
    asm.ldp_q_post(2, 3, 2, 32)       # v2=(a0,a1), v3=(a2,a3)
    asm.ldp_w_post(7, 8, 0, 8)        # w7=sid0, w8=sid1
    asm.ldp_w_post(9, 10, 0, 8)       # w9=sid2, w10=sid3
    asm.fmul_2d(4, 0, 2)              # v4=(c0,c1)
    asm.fmul_2d(5, 1, 3)              # v5=(c2,c3)
    asm.stp_q_post(4, 5, 3, 32)
    # Pack 4 (q_j, c_j) pairs for single-instruction NEON fadd.2d scatter-accumulate
    asm.zip1_2d(6, 0, 4)              # v6=(q0, c0)
    asm.zip2_2d(7, 0, 4)              # v7=(q1, c1)
    asm.zip1_2d(8, 1, 5)              # v8=(q2, c2)
    asm.zip2_2d(9, 1, 5)              # v9=(q3, c3)
    for sid_r, qc_v in [(7, 6), (8, 7), (9, 8), (10, 9)]:
        asm.add(11, 4, sid_r, shift_lsl=4)
        asm.ldr_q(16, 11, 0)
        asm.fadd_2d(16, 16, qc_v)
        asm.str_q(16, 11, 0)
    asm.subs_imm(6, 6, 4)
    asm.b_cond("hs", "_cp_p1ab_vec4")

    asm.label("_cp_p1ab_t4")
    asm.add_imm(6, 6, 4)
    asm.label("_cp_p1ab_tail")
    asm.cbz(6, "_cp_p1ab_done")
    asm.ldr_w_post(7, 0, 4)
    asm.ldr_d_post(0, 1, 8)
    asm.ldr_d_post(2, 2, 8)
    asm.fmul_d(4, 0, 2)
    asm.str_d_post(4, 3, 8)
    asm.ins_d_from_d0(0, 1, 4)        # v0=(q, c)
    asm.add(11, 4, 7, shift_lsl=4)
    asm.ldr_q(16, 11, 0)
    asm.fadd_2d(16, 16, 0)
    asm.str_q(16, 11, 0)
    asm.sub_imm(6, 6, 1)
    asm.b("_cp_p1ab_tail")
    asm.label("_cp_p1ab_done")

    # De-interleave svc_QC[k] -> svc_Q[k], svc_C[k] (570 entries, ~0.5 us)
    asm.ldr(0, CTX_REG, CTX_SC_PBAR)
    asm.ldr(1, CTX_REG, CTX_CUR_SVC_Q)
    asm.ldr(2, CTX_REG, CTX_CUR_SVC_C)
    asm.mov(3, 21)
    asm.label("_cp_deint_qc")
    asm.cbz(3, "_cp_deint_qc_done")
    asm.ldr_q_post(0, 0, 16)
    asm.ext_v16b(1, 0, 0, 8)
    asm.str_d_post(0, 1, 8)
    asm.str_d_post(1, 2, 8)
    asm.sub_imm(3, 3, 1)
    asm.b("_cp_deint_qc")
    asm.label("_cp_deint_qc_done")

    # NEON .2d branchless svc_p[k] = (svc_Q[k] > 0) ? svc_C[k] / svc_Q[k] : 0.0 (4-wide + 2-wide + tail)
    asm.ldr(0, CTX_REG, CTX_CUR_SVC_Q)
    asm.ldr(1, CTX_REG, CTX_CUR_SVC_C)
    asm.ldr(2, CTX_REG, CTX_CUR_SVC_P)
    asm.mov(3, 21)
    asm.movi_2d_zero(16)           # v16 = (0.0, 0.0)
    asm.ldr_q_lit(17, "c_one_2d")  # v17 = (1.0, 1.0)
    asm.subs_imm(3, 3, 4)
    asm.b_cond("cc", "_cp_p1b_div_t4")
    asm.label("_cp_p1b_div4")
    asm.ldp_q_post(0, 1, 0, 32)    # v0, v1 = Q
    asm.ldp_q_post(2, 3, 1, 32)    # v2, v3 = C
    asm.fcmgt_2d(4, 0, 16)         # mask0
    asm.fcmgt_2d(5, 1, 16)         # mask1
    asm.orr_v16b(6, 4, 4)
    asm.orr_v16b(7, 5, 5)
    asm.bsl_v16b(6, 0, 17)         # safe_Q0
    asm.bsl_v16b(7, 1, 17)         # safe_Q1
    asm.fdiv_2d(6, 2, 6)
    asm.fdiv_2d(7, 3, 7)
    asm.and_v16b(6, 6, 4)
    asm.and_v16b(7, 7, 5)
    asm.stp_q_post(6, 7, 2, 32)
    asm.subs_imm(3, 3, 4)
    asm.b_cond("hs", "_cp_p1b_div4")

    asm.label("_cp_p1b_div_t4")
    asm.add_imm(3, 3, 4)
    asm.subs_imm(3, 3, 2)
    asm.b_cond("cc", "_cp_p1b_div_t2")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.fcmgt_2d(2, 0, 16)
    asm.orr_v16b(3, 2, 2)
    asm.bsl_v16b(3, 0, 17)
    asm.fdiv_2d(4, 1, 3)
    asm.and_v16b(4, 4, 2)
    asm.str_q_post(4, 2, 16)
    asm.b("_cp_p1b_div_t1_check")

    asm.label("_cp_p1b_div_t2")
    asm.add_imm(3, 3, 2)
    asm.label("_cp_p1b_div_t1_check")
    asm.cbz(3, "_cp_p1b_div_done")
    asm.ldr_d_post(0, 0, 8)
    asm.ldr_d_post(1, 1, 8)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_cp_p1b_div_pos")
    asm.movi_2d_zero(2)
    asm.b("_cp_p1b_div_st")
    asm.label("_cp_p1b_div_pos")
    asm.fdiv_d(2, 1, 0)
    asm.label("_cp_p1b_div_st")
    asm.str_d_post(2, 2, 8)
    asm.label("_cp_p1b_div_done")

    # ---------------- Pass 1C: Provider Segmented NEON .2d Reduction (Fused L1D svc_p Gather) & HHI ----------------
    # Zero CTX loads inside the 5,851-provider loop; svc_p (4.5 KB) stays L1D-hot, eliminating row_p_bar!
    asm.ldr(1, CTX_REG, CTX_CUR_IN_Q)
    asm.ldr(2, CTX_REG, CTX_SC_CALW)
    asm.ldr(3, CTX_REG, CTX_CUR_IN_SVC)
    asm.ldr(4, CTX_REG, CTX_CUR_IN_SUB)
    asm.ldr(5, CTX_REG, CTX_CUR_IN_MED)

    asm.ldr(9, CTX_REG, CTX_CUR_PROV_Q)
    asm.ldr(10, CTX_REG, CTX_CUR_PROV_C)
    asm.ldr(11, CTX_REG, CTX_CUR_PROV_CSTD)
    asm.ldr(12, CTX_REG, CTX_CUR_PROV_INT)
    asm.ldr(13, CTX_REG, CTX_CUR_PROV_HHI)
    asm.ldr(14, CTX_REG, CTX_CUR_PROV_ACR)
    asm.ldr(15, CTX_REG, CTX_CUR_PROV_MCR)

    asm.ldr(19, CTX_REG, CTX_CUR_IN_GRP)
    # x20 = n_prov (decremented to 0)
    asm.ldr(21, CTX_REG, CTX_CUR_IN_OFF)
    asm.ldr(22, CTX_REG, CTX_CUR_GRP_Q)
    asm.ldr(23, CTX_REG, CTX_CUR_GRP_C)
    asm.ldr(24, CTX_REG, CTX_SC_GOFF)
    asm.ldr(25, CTX_REG, CTX_CUR_SVC_P)

    asm.ldr_d_lit(14, "c_one_f64")
    asm.ldr_d_lit(15, "c_10000_f64")
    asm.movi_2d_zero(29)  # d29 = tot_C
    asm.movi_2d_zero(30)  # d30 = tot_sub
    asm.movi_2d_zero(31)  # d31 = tot_med

    asm.label("_cp_prov_loop")
    asm.ldp_w(6, 26, 21, 0)   # w6 = s = prov_offsets[p], w26 = e = prov_offsets[p+1]
    asm.add_imm(21, 21, 4)
    asm.sub(26, 26, 6)        # x26 = cnt = e - s
    asm.mov(27, 2)            # x27 = c_alw start for this provider (for HHI)
    asm.mov(6, 26)            # x6 = rem

    # Zero primary 5 NEON accumulators with movi.2d #0 (breaks Apple Silicon false deps)
    for vr in (16, 18, 20, 22, 24):
        asm.movi_2d_zero(vr)

    asm.subs_imm(6, 6, 4)
    asm.b_cond("cc", "_cp_p1c_vec4_skip")
    for vr in (17, 19, 21, 23, 25):
        asm.movi_2d_zero(vr)
    asm.label("_cp_p1c_vec4")
    asm.ldp_w_post(7, 8, 3, 8)        # w7=sid0, w8=sid1
    asm.ldp_w_post(0, 16, 3, 8)       # w0=sid2, w16=sid3
    asm.ldp_q_post(0, 1, 1, 32)       # q0, q1
    asm.ldp_q_post(2, 3, 2, 32)       # c_alw0, c_alw1
    asm.ldr_d_reg_lsl3(4, 25, 7)      # p_bar0
    asm.ldr_d_reg_lsl3(8, 25, 8)      # p_bar1
    asm.ldr_d_reg_lsl3(5, 25, 0)      # p_bar2
    asm.ldr_d_reg_lsl3(9, 25, 16)     # p_bar3
    asm.ldp_q_post(6, 7, 4, 32)       # p_sub0, p_sub1
    asm.ldp_q_post(10, 11, 5, 32)     # p_med0, p_med1
    asm.zip1_2d(4, 4, 8)              # v4 = (p_bar0, p_bar1)
    asm.zip1_2d(5, 5, 9)              # v5 = (p_bar2, p_bar3)
    asm.fadd_2d(16, 16, 0)
    asm.fadd_2d(17, 17, 1)
    asm.fadd_2d(18, 18, 2)
    asm.fadd_2d(19, 19, 3)
    asm.fmla_2d(22, 0, 6)
    asm.fmla_2d(23, 1, 7)
    asm.fmla_2d(24, 0, 10)
    asm.fmla_2d(25, 1, 11)
    asm.fmla_2d(20, 0, 4)
    asm.fmla_2d(21, 1, 5)
    asm.subs_imm(6, 6, 4)
    asm.b_cond("hs", "_cp_p1c_vec4")

    asm.fadd_2d(16, 16, 17)
    asm.fadd_2d(18, 18, 19)
    asm.fadd_2d(20, 20, 21)
    asm.fadd_2d(22, 22, 23)
    asm.fadd_2d(24, 24, 25)

    asm.label("_cp_p1c_vec4_skip")
    asm.add_imm(6, 6, 4)

    asm.cmp_imm(6, 2)
    asm.b_cond("cc", "_cp_p1c_horiz")
    asm.ldp_w_post(7, 8, 3, 8)
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.ldr_d_reg_lsl3(4, 25, 7)
    asm.ldr_d_reg_lsl3(8, 25, 8)
    asm.ldr_q_post(6, 4, 16)
    asm.ldr_q_post(7, 5, 16)
    asm.zip1_2d(4, 4, 8)
    asm.fadd_2d(16, 16, 0)
    asm.fadd_2d(18, 18, 2)
    asm.fmla_2d(22, 0, 6)
    asm.fmla_2d(24, 0, 7)
    asm.fmla_2d(20, 0, 4)
    asm.sub_imm(6, 6, 2)

    asm.label("_cp_p1c_horiz")
    asm.faddp_d(16, 16)  # d16 = sQ
    asm.faddp_d(18, 18)  # d18 = sC
    asm.faddp_d(20, 20)  # d20 = sStd
    asm.faddp_d(22, 22)  # d22 = sSub
    asm.faddp_d(24, 24)  # d24 = sMed

    asm.cbz(6, "_cp_p1c_check")
    asm.ldr_d_post(0, 1, 8)
    asm.ldr_d_post(2, 2, 8)
    asm.ldr_w_post(7, 3, 4)
    asm.ldr_d_reg_lsl3(4, 25, 7)
    asm.ldr_d_post(6, 4, 8)
    asm.ldr_d_post(7, 5, 8)
    asm.fadd_d(16, 16, 0)
    asm.fadd_d(18, 18, 2)
    asm.fmadd_d(20, 0, 4, 20)
    asm.fmadd_d(22, 0, 6, 22)
    asm.fmadd_d(24, 0, 7, 24)

    # Zero-denominator & finiteness guard -> exit 11
    asm.label("_cp_p1c_check")
    _emit_check_pos_finite_d(asm, 18, 7, 8, "_cp_num_degen")
    _emit_check_pos_finite_d(asm, 20, 7, 8, "_cp_num_degen")
    _emit_check_pos_finite_d(asm, 22, 7, 8, "_cp_num_degen")
    _emit_check_finite_d(asm, 24, 7, 8, "_cp_num_degen")

    # Issue all 4 provider divisions together so they overlap out-of-order with the HHI loop
    asm.fdiv_d(0, 14, 18)    # d0  = inv_C (d14 = 1.0)
    asm.fdiv_d(17, 18, 20)   # d17 = inten = sC / sStd
    asm.fdiv_d(19, 18, 22)   # d19 = acr   = sC / sSub
    asm.fdiv_d(21, 24, 18)   # d21 = mcr   = sMed / sC

    # HHI NEON .2d pass: HHI = 10000 * sum((row_c_alw[i] * inv_C)^2)
    asm.dup_2d_elem0(26, 0)  # v26 = (inv_C, inv_C)
    asm.movi_2d_zero(27)
    asm.mov(6, 26)           # rem = cnt (x27 already points to c_alw start)

    asm.subs_imm(6, 6, 4)
    asm.b_cond("cc", "_cp_hhi_vec4_skip")
    asm.movi_2d_zero(28)
    asm.label("_cp_hhi_vec4")
    asm.ldp_q_post(1, 2, 27, 32)
    asm.fmul_2d(3, 1, 26)
    asm.fmul_2d(4, 2, 26)
    asm.fmla_2d(27, 3, 3)
    asm.fmla_2d(28, 4, 4)
    asm.subs_imm(6, 6, 4)
    asm.b_cond("hs", "_cp_hhi_vec4")
    asm.fadd_2d(27, 27, 28)

    asm.label("_cp_hhi_vec4_skip")
    asm.add_imm(6, 6, 4)
    asm.cmp_imm(6, 2)
    asm.b_cond("cc", "_cp_hhi_horiz")
    asm.ldr_q_post(1, 27, 16)
    asm.fmul_2d(3, 1, 26)
    asm.fmla_2d(27, 3, 3)
    asm.sub_imm(6, 6, 2)

    asm.label("_cp_hhi_horiz")
    asm.faddp_d(27, 27)
    asm.cbz(6, "_cp_hhi_scale")
    asm.ldr_d_post(1, 27, 8)
    asm.fmul_d(3, 1, 0)
    asm.fmadd_d(27, 3, 3, 27)

    asm.label("_cp_hhi_scale")
    asm.fmul_d(27, 27, 15)   # d27 = HHI_p (d15 = 10000.0)

    _emit_check_finite_d(asm, 17, 7, 8, "_cp_num_degen")
    _emit_check_finite_d(asm, 19, 7, 8, "_cp_num_degen")
    _emit_check_finite_d(asm, 21, 7, 8, "_cp_num_degen")
    _emit_check_finite_d(asm, 27, 7, 8, "_cp_num_degen")

    # Store provider outputs sequentially with zero CTX reloads
    asm.str_d_post(16, 9, 8)
    asm.str_d_post(18, 10, 8)
    asm.str_d_post(20, 11, 8)
    asm.str_d_post(17, 12, 8)
    asm.str_d_post(27, 13, 8)
    asm.str_d_post(19, 14, 8)
    asm.str_d_post(21, 15, 8)

    # Accumulate national totals
    asm.fadd_d(29, 29, 18)
    asm.fadd_d(30, 30, 22)
    asm.fadd_d(31, 31, 24)

    # Accumulate peer-group totals & count
    asm.ldr_w_post(8, 19, 4)  # x8 = g = prov_group[p]
    asm.ldr_d_reg_lsl3(0, 22, 8)
    asm.fadd_d(0, 0, 16)
    asm.str_d_reg_lsl3(0, 22, 8)

    asm.ldr_d_reg_lsl3(0, 23, 8)
    asm.fadd_d(0, 0, 18)
    asm.str_d_reg_lsl3(0, 23, 8)

    asm.add_imm(7, 8, 1)
    asm.ldr_w_reg_lsl2(6, 24, 7)
    asm.add_imm(6, 6, 1)
    asm.str_w_reg_lsl2(6, 24, 7)

    asm.subs_imm(20, 20, 1)
    asm.b_cond("ne", "_cp_prov_loop")
    asm.b("_cp_prov_done")

    asm.label("_cp_num_degen")
    emit_exit(asm, EXIT_NUMERICAL_DEGENERACY)

    asm.label("_cp_prov_done")
    asm.str_d(29, CTX_REG, CTX_CUR_TOT_C)
    asm.str_d(30, CTX_REG, CTX_CUR_TOT_SUB)
    asm.str_d(31, CTX_REG, CTX_CUR_TOT_MED)

    # Reload n_prov (x20), n_services (x21), n_groups (x22) for Pass 1D
    asm.ldr(20, CTX_REG, CTX_CUR_N_PROV)
    asm.ldr(21, CTX_REG, CTX_N_SERVICES)
    asm.ldr(22, CTX_REG, CTX_N_GROUPS)

    # ---------------- Pass 1D: Peer-Group CSR Build & Benchmarking ----------------
    asm.ldr(0, CTX_REG, CTX_SC_GOFF)
    asm.ldr(1, CTX_REG, CTX_SC_GCUR)
    asm.movz(2, 0)  # g = 0
    asm.label("_cp_pref_loop")
    asm.cmp(2, 22)
    asm.b_cond("hs", "_cp_pref_done")
    asm.ldr_w_reg_lsl2(3, 0, 2)       # grp_offsets[g]
    asm.str_w_reg_lsl2(3, 1, 2)       # grp_cursor[g] = grp_offsets[g]
    asm.add_imm(4, 2, 1)
    asm.ldr_w_reg_lsl2(5, 0, 4)       # grp_offsets[g+1]
    asm.add(5, 5, 3)
    asm.str_w_reg_lsl2(5, 0, 4)
    asm.add_imm(2, 2, 1)
    asm.b("_cp_pref_loop")
    asm.label("_cp_pref_done")

    asm.ldr(0, CTX_REG, CTX_CUR_IN_GRP)
    asm.ldr(1, CTX_REG, CTX_SC_GCUR)
    asm.ldr(2, CTX_REG, CTX_SC_GMEM)
    asm.movz(3, 0)  # p = 0
    asm.label("_cp_scatter_loop")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_cp_scatter_done")
    asm.ldr_w_reg_lsl2(4, 0, 3)       # g
    asm.ldr_w_reg_lsl2(5, 1, 4)       # pos = grp_cursor[g]
    asm.str_w_reg_lsl2(3, 2, 5)       # grp_members[pos] = p
    asm.add_imm(5, 5, 1)
    asm.str_w_reg_lsl2(5, 1, 4)
    asm.add_imm(3, 3, 1)
    asm.b("_cp_scatter_loop")
    asm.label("_cp_scatter_done")

    # Loop over peer groups g = 0..n_groups-1 (x23 = g, x24 = full_stats)
    asm.ldr(24, CTX_REG, CTX_CUR_FULL)
    asm.movz(23, 0)
    asm.label("_cp_grp_loop")
    asm.cmp(23, 22)
    asm.b_cond("hs", "_cp_grp_done")

    asm.ldr(0, CTX_REG, CTX_SC_GOFF)
    asm.ldr_w_reg_lsl2(25, 0, 23)     # x25 = s
    asm.add_imm(1, 23, 1)
    asm.ldr_w_reg_lsl2(26, 0, 1)      # x26 = e
    asm.sub(27, 26, 25)               # x27 = cnt

    asm.cbz(24, "_cp_grp_no_cnt_st")
    asm.ucvtf_d_x(0, 27)
    asm.ldr(1, CTX_REG, CTX_CUR_GRP_CNT)
    asm.str_d_reg_lsl3(0, 1, 23)
    asm.label("_cp_grp_no_cnt_st")

    asm.cbnz(27, "_cp_grp_nonempty")
    # Empty group: zero all stats if full_stats
    asm.cbz(24, "_cp_grp_next")
    asm.movi_2d_zero(0)
    for off_stat in (
        CTX_CUR_GRP_IM, CTX_CUR_GRP_IV, CTX_CUR_GRP_IP90, CTX_CUR_GRP_IP99,
        CTX_CUR_GRP_AM, CTX_CUR_GRP_AV, CTX_CUR_GRP_AP90, CTX_CUR_GRP_AP99,
        CTX_CUR_GRP_HM, CTX_CUR_GRP_HV, CTX_CUR_GRP_HP90, CTX_CUR_GRP_HP99,
    ):
        asm.ldr(1, CTX_REG, off_stat)
        asm.str_d_reg_lsl3(0, 1, 23)
    asm.b("_cp_grp_next")

    asm.label("_cp_grp_nonempty")
    # Pass 1: means (d16=sum_i, d17=sum_a, d18=sum_h)
    asm.movi_2d_zero(16)
    asm.movi_2d_zero(17)
    asm.movi_2d_zero(18)
    asm.ldr(0, CTX_REG, CTX_SC_GMEM)
    asm.ldr(1, CTX_REG, CTX_CUR_PROV_INT)
    asm.ldr(2, CTX_REG, CTX_CUR_PROV_ACR)
    asm.ldr(3, CTX_REG, CTX_CUR_PROV_HHI)
    asm.mov(4, 25)  # j = s
    asm.label("_cp_gm_loop")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_cp_gm_done")
    asm.ldr_w_reg_lsl2(5, 0, 4)       # p = grp_members[j]
    asm.ldr_d_reg_lsl3(0, 1, 5)
    asm.ldr_d_reg_lsl3(1, 2, 5)
    asm.fadd_d(16, 16, 0)
    asm.fadd_d(17, 17, 1)
    asm.cbz(24, "_cp_gm_skip_h")
    asm.ldr_d_reg_lsl3(2, 3, 5)
    asm.fadd_d(18, 18, 2)
    asm.label("_cp_gm_skip_h")
    asm.add_imm(4, 4, 1)
    asm.b("_cp_gm_loop")
    asm.label("_cp_gm_done")

    asm.ucvtf_d_x(3, 27)              # d3 = (double)cnt
    asm.ldr_d_lit(4, "c_one_f64")
    asm.fdiv_d(19, 4, 3)              # d19 = inv_cnt
    asm.fmul_d(16, 16, 19)            # d16 = mi
    asm.fmul_d(17, 17, 19)            # d17 = ma
    asm.fmul_d(18, 18, 19)            # d18 = mh

    # Pass 2: centered population variances (d20=vi, d21=va, d22=vh)
    asm.movi_2d_zero(20)
    asm.movi_2d_zero(21)
    asm.movi_2d_zero(22)
    asm.mov(4, 25)
    asm.label("_cp_gv_loop")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_cp_gv_done")
    asm.ldr_w_reg_lsl2(5, 0, 4)
    asm.ldr_d_reg_lsl3(0, 1, 5)
    asm.fsub_d(0, 0, 16)
    asm.fmadd_d(20, 0, 0, 20)
    asm.ldr_d_reg_lsl3(1, 2, 5)
    asm.fsub_d(1, 1, 17)
    asm.fmadd_d(21, 1, 1, 21)
    asm.cbz(24, "_cp_gv_skip_h")
    asm.ldr_d_reg_lsl3(2, 3, 5)
    asm.fsub_d(2, 2, 18)
    asm.fmadd_d(22, 2, 2, 22)
    asm.label("_cp_gv_skip_h")
    asm.add_imm(4, 4, 1)
    asm.b("_cp_gv_loop")
    asm.label("_cp_gv_done")

    asm.fmul_d(20, 20, 19)            # d20 = vi
    asm.fmul_d(21, 21, 19)            # d21 = va
    asm.fmul_d(22, 22, 19)            # d22 = vh
    asm.fsqrt_d(23, 20)               # d23 = sdi
    asm.fsqrt_d(24, 21)               # d24 = sda
    asm.fsqrt_d(25, 22)               # d25 = sdh

    # Pass 3: provider Z-scores within peer group
    asm.ldr(6, CTX_REG, CTX_CUR_PROV_ZINT)
    asm.ldr(7, CTX_REG, CTX_CUR_PROV_ZACR)
    asm.ldr(8, CTX_REG, CTX_CUR_PROV_ZHHI)
    asm.mov(4, 25)
    asm.label("_cp_gz_loop")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_cp_gz_done")
    asm.ldr_w_reg_lsl2(5, 0, 4)

    # z_int
    asm.fcmp_d_zero(23)
    asm.b_cond("gt", "_cp_gz_i_pos")
    asm.movi_2d_zero(0)
    asm.b("_cp_gz_i_st")
    asm.label("_cp_gz_i_pos")
    asm.ldr_d_reg_lsl3(0, 1, 5)
    asm.fsub_d(0, 0, 16)
    asm.fdiv_d(0, 0, 23)
    asm.label("_cp_gz_i_st")
    asm.str_d_reg_lsl3(0, 6, 5)

    # z_acr
    asm.fcmp_d_zero(24)
    asm.b_cond("gt", "_cp_gz_a_pos")
    asm.movi_2d_zero(0)
    asm.b("_cp_gz_a_st")
    asm.label("_cp_gz_a_pos")
    asm.ldr_d_reg_lsl3(0, 2, 5)
    asm.fsub_d(0, 0, 17)
    asm.fdiv_d(0, 0, 24)
    asm.label("_cp_gz_a_st")
    asm.str_d_reg_lsl3(0, 7, 5)

    # z_hhi (only when full_stats == 1)
    asm.cbz(24, "_cp_gz_skip_h")
    asm.fcmp_d_zero(25)
    asm.b_cond("gt", "_cp_gz_h_pos")
    asm.movi_2d_zero(0)
    asm.b("_cp_gz_h_st")
    asm.label("_cp_gz_h_pos")
    asm.ldr_d_reg_lsl3(0, 3, 5)
    asm.fsub_d(0, 0, 18)
    asm.fdiv_d(0, 0, 25)
    asm.label("_cp_gz_h_st")
    asm.str_d_reg_lsl3(0, 8, 5)
    asm.label("_cp_gz_skip_h")

    asm.add_imm(4, 4, 1)
    asm.b("_cp_gz_loop")
    asm.label("_cp_gz_done")

    # If full_stats == 1, store mean/var and compute exact P90 & P99 via Heapsort
    asm.cbz(24, "_cp_grp_next")
    for ctx_off, d_reg in [
        (CTX_CUR_GRP_IM, 16), (CTX_CUR_GRP_IV, 20),
        (CTX_CUR_GRP_AM, 17), (CTX_CUR_GRP_AV, 21),
        (CTX_CUR_GRP_HM, 18), (CTX_CUR_GRP_HV, 22),
    ]:
        asm.ldr(1, CTX_REG, ctx_off)
        asm.str_d_reg_lsl3(d_reg, 1, 23)

    for tag, src_off, p90_off, p99_off in [
        ("int", CTX_CUR_PROV_INT, CTX_CUR_GRP_IP90, CTX_CUR_GRP_IP99),
        ("acr", CTX_CUR_PROV_ACR, CTX_CUR_GRP_AP90, CTX_CUR_GRP_AP99),
        ("hhi", CTX_CUR_PROV_HHI, CTX_CUR_GRP_HP90, CTX_CUR_GRP_HP99),
    ]:
        asm.ldr(0, CTX_REG, CTX_SC_GMEM)
        asm.ldr(1, CTX_REG, src_off)
        asm.ldr(2, CTX_REG, CTX_SC_SORT)
        asm.movz(3, 0)  # j = 0..cnt-1
        asm.label(f"_cp_cpy_{tag}")
        asm.cmp(3, 27)
        asm.b_cond("hs", f"_cp_cpy_{tag}_done")
        asm.add(4, 25, 3)
        asm.ldr_w_reg_lsl2(5, 0, 4)
        asm.ldr_d_reg_lsl3(0, 1, 5)
        asm.str_d_reg_lsl3(0, 2, 3)
        asm.add_imm(3, 3, 1)
        asm.b(f"_cp_cpy_{tag}")
        asm.label(f"_cp_cpy_{tag}_done")

        asm.ldr(0, CTX_REG, CTX_SC_SORT)
        asm.mov(1, 27)
        asm.bl("_heapsort_f64")

        asm.ldr(0, CTX_REG, CTX_SC_SORT)
        asm.mov(1, 27)
        asm.ldr_d_lit(0, "c_p90_f64")
        asm.bl("_linear_pct")
        asm.ldr(6, CTX_REG, p90_off)
        asm.str_d_reg_lsl3(0, 6, 23)

        asm.ldr(0, CTX_REG, CTX_SC_SORT)
        asm.mov(1, 27)
        asm.ldr_d_lit(0, "c_p99_f64")
        asm.bl("_linear_pct")
        asm.ldr(6, CTX_REG, p99_off)
        asm.str_d_reg_lsl3(0, 6, 23)

    asm.label("_cp_grp_next")
    asm.add_imm(23, 23, 1)
    asm.b("_cp_grp_loop")
    asm.label("_cp_grp_done")

    # National P90 & P99 for ACR, Intensity, HHI when full_stats == 1 (32-byte NEON memcpy)
    asm.cbz(24, "_cp_ret")
    for tag, src_off, np90_off, np99_off in [
        ("nat_acr", CTX_CUR_PROV_ACR, CTX_CUR_NP90_ACR, CTX_CUR_NP99_ACR),
        ("nat_int", CTX_CUR_PROV_INT, CTX_CUR_NP90_INT, CTX_CUR_NP99_INT),
        ("nat_hhi", CTX_CUR_PROV_HHI, CTX_CUR_NP90_HHI, CTX_CUR_NP99_HHI),
    ]:
        asm.ldr(0, CTX_REG, src_off)
        asm.ldr(1, CTX_REG, CTX_SC_SORT)
        asm.mov(2, 20)
        asm.subs_imm(2, 2, 4)
        asm.b_cond("cc", f"_cp_cpy_{tag}_t4")
        asm.label(f"_cp_cpy_{tag}_v4")
        asm.ldp_q_post(0, 1, 0, 32)
        asm.stp_q_post(0, 1, 1, 32)
        asm.subs_imm(2, 2, 4)
        asm.b_cond("hs", f"_cp_cpy_{tag}_v4")
        asm.label(f"_cp_cpy_{tag}_t4")
        asm.add_imm(2, 2, 4)
        asm.label(f"_cp_cpy_{tag}")
        asm.cbz(2, f"_cp_cpy_{tag}_done")
        asm.ldr_d_post(0, 0, 8)
        asm.str_d_post(0, 1, 8)
        asm.sub_imm(2, 2, 1)
        asm.b(f"_cp_cpy_{tag}")
        asm.label(f"_cp_cpy_{tag}_done")

        asm.ldr(0, CTX_REG, CTX_SC_SORT)
        asm.mov(1, 20)
        asm.bl("_heapsort_f64")

        asm.ldr(0, CTX_REG, CTX_SC_SORT)
        asm.mov(1, 20)
        asm.ldr_d_lit(0, "c_p90_f64")
        asm.bl("_linear_pct")
        asm.str_d(0, CTX_REG, np90_off)

        asm.ldr(0, CTX_REG, CTX_SC_SORT)
        asm.mov(1, 20)
        asm.ldr_d_lit(0, "c_p99_f64")
        asm.bl("_linear_pct")
        asm.str_d(0, CTX_REG, np99_off)

    asm.label("_cp_ret")
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_bennet_decompose_subroutine(asm: Arm64Asm) -> None:
    """NEON .2d branchless Bennet (1920) exact two-period midpoint price-volume decomposition.

    Reads pointers from CTX_BEN_* in ctx (x28).
    Returns: d0 = sum_vol, d1 = sum_price, d2 = sum_entry_exit, x0 = n_common.
    Preserves x19-x28, FP, LR.
    """
    asm.label("_bennet_decompose")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)

    asm.ldr(0, CTX_REG, CTX_BEN_N)
    asm.ldr(1, CTX_REG, CTX_BEN_Q0)
    asm.ldr(2, CTX_REG, CTX_BEN_C0)
    asm.ldr(3, CTX_REG, CTX_BEN_Q1)
    asm.ldr(4, CTX_REG, CTX_BEN_C1)
    asm.ldr(5, CTX_REG, CTX_BEN_P0)
    asm.ldr(6, CTX_REG, CTX_BEN_P1)
    asm.ldr(7, CTX_REG, CTX_BEN_DC)
    asm.ldr(9, CTX_REG, CTX_BEN_VOL)
    asm.ldr(10, CTX_REG, CTX_BEN_PRC)
    asm.ldr(11, CTX_REG, CTX_BEN_EE)
    asm.movz(19, 0)  # n_common

    asm.movi_2d_zero(16)            # v16 = (0.0, 0.0)
    asm.ldr_q_lit(17, "c_one_2d")   # v17 = (1.0, 1.0)
    asm.ldr_q_lit(18, "c_half_2d")  # v18 = (0.5, 0.5)
    asm.movi_2d_zero(19)            # v19 = sum_vol
    asm.movi_2d_zero(20)            # v20 = sum_prc
    asm.movi_2d_zero(21)            # v21 = sum_ee

    asm.label("_ben_vec2")
    asm.cmp_imm(0, 2)
    asm.b_cond("cc", "_ben_horiz")
    asm.ldr_q_post(0, 1, 16)        # v0 = q0
    asm.ldr_q_post(1, 2, 16)        # v1 = c0
    asm.ldr_q_post(2, 3, 16)        # v2 = q1
    asm.ldr_q_post(3, 4, 16)        # v3 = c1

    asm.fcmgt_2d(4, 0, 16)          # v4 = m0 (q0 > 0)
    asm.fcmgt_2d(5, 2, 16)          # v5 = m1 (q1 > 0)
    asm.and_v16b(6, 4, 5)           # v6 = mb (both > 0)

    # vp0 = m0 ? c0 / q0 : 0
    asm.orr_v16b(7, 4, 4)
    asm.bsl_v16b(7, 0, 17)          # safe_q0
    asm.fdiv_2d(22, 1, 7)
    asm.and_v16b(22, 22, 4)         # v22 = vp0

    # vp1 = m1 ? c1 / q1 : 0
    asm.orr_v16b(7, 5, 5)
    asm.bsl_v16b(7, 2, 17)          # safe_q1
    asm.fdiv_2d(23, 3, 7)
    asm.and_v16b(23, 23, 5)         # v23 = vp1

    asm.cbz(5, "_ben_skip_p0_v")
    asm.str_q_post(22, 5, 16)
    asm.label("_ben_skip_p0_v")
    asm.cbz(6, "_ben_skip_p1_v")
    asm.str_q_post(23, 6, 16)
    asm.label("_ben_skip_p1_v")

    # vdc = c1 - c0
    asm.fsub_2d(24, 3, 1)
    asm.str_q_post(24, 7, 16)

    # vve = mb ? 0.5 * (vp1 + vp0) * (q1 - q0) : 0
    asm.fadd_2d(25, 23, 22)
    asm.fmul_2d(25, 25, 18)
    asm.fsub_2d(26, 2, 0)
    asm.fmul_2d(25, 25, 26)
    asm.and_v16b(25, 25, 6)

    # vpe = mb ? 0.5 * (q1 + q0) * (vp1 - vp0) : 0
    asm.fadd_2d(26, 2, 0)
    asm.fmul_2d(26, 26, 18)
    asm.fsub_2d(27, 23, 22)
    asm.fmul_2d(26, 26, 27)
    asm.and_v16b(26, 26, 6)

    # vee = mb ? 0 : vdc  (bic vdc, mb)
    asm.bic_v16b(27, 24, 6)

    asm.str_q_post(25, 9, 16)
    asm.str_q_post(26, 10, 16)
    asm.str_q_post(27, 11, 16)

    asm.fadd_2d(19, 19, 25)
    asm.fadd_2d(20, 20, 26)
    asm.fadd_2d(21, 21, 27)

    # Count active lanes in mb (each lane is 0 or 0xFFFFFFFFFFFFFFFF)
    asm.fmov_x_d(12, 6)
    asm.umov_x_d1(13, 6)
    asm.lsr_imm(12, 12, 63)
    asm.lsr_imm(13, 13, 63)
    asm.add(19, 19, 12)
    asm.add(19, 19, 13)

    asm.sub_imm(0, 0, 2)
    asm.b("_ben_vec2")

    asm.label("_ben_horiz")
    asm.faddp_d(19, 19)
    asm.faddp_d(20, 20)
    asm.faddp_d(21, 21)

    # Scalar tail (0 or 1 element)
    asm.cbz(0, "_ben_done")
    asm.ldr_d_post(0, 1, 8)  # q0
    asm.ldr_d_post(1, 2, 8)  # c0
    asm.ldr_d_post(2, 3, 8)  # q1
    asm.ldr_d_post(3, 4, 8)  # c1
    asm.movz(12, 0)          # m0
    asm.movz(13, 0)          # m1

    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_ben_t_p0")
    asm.movi_2d_zero(22)
    asm.b("_ben_t_p0_st")
    asm.label("_ben_t_p0")
    asm.fdiv_d(22, 1, 0)
    asm.movz(12, 1)
    asm.label("_ben_t_p0_st")
    asm.cbz(5, "_ben_skip_p0_s")
    asm.str_d_post(22, 5, 8)
    asm.label("_ben_skip_p0_s")

    asm.fcmp_d_zero(2)
    asm.b_cond("gt", "_ben_t_p1")
    asm.movi_2d_zero(23)
    asm.b("_ben_t_p1_st")
    asm.label("_ben_t_p1")
    asm.fdiv_d(23, 3, 2)
    asm.movz(13, 1)
    asm.label("_ben_t_p1_st")
    asm.cbz(6, "_ben_skip_p1_s")
    asm.str_d_post(23, 6, 8)
    asm.label("_ben_skip_p1_s")

    asm.fsub_d(24, 3, 1)     # dc
    asm.str_d_post(24, 7, 8)

    asm.and_reg(14, 12, 13)
    asm.cbz(14, "_ben_t_ee")
    asm.ldr_d_lit(15, "c_half_f64")
    asm.fadd_d(25, 23, 22)
    asm.fmul_d(25, 25, 15)
    asm.fsub_d(26, 2, 0)
    asm.fmul_d(25, 25, 26)   # ve
    asm.fadd_d(26, 2, 0)
    asm.fmul_d(26, 26, 15)
    asm.fsub_d(27, 23, 22)
    asm.fmul_d(26, 26, 27)   # pe
    asm.movi_2d_zero(27)     # ee = 0
    asm.str_d_post(25, 9, 8)
    asm.str_d_post(26, 10, 8)
    asm.str_d_post(27, 11, 8)
    asm.fadd_d(19, 19, 25)
    asm.fadd_d(20, 20, 26)
    asm.add_imm(19, 19, 1)
    asm.b("_ben_done")

    asm.label("_ben_t_ee")
    asm.movi_2d_zero(25)
    asm.str_d_post(25, 9, 8)
    asm.str_d_post(25, 10, 8)
    asm.str_d_post(24, 11, 8)
    asm.fadd_d(21, 21, 24)

    asm.label("_ben_done")
    asm.fmov_d(0, 19)
    asm.fmov_d(1, 20)
    asm.fmov_d(2, 21)
    asm.mov(0, 19)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_copy_ctx_ptrs(asm: Arm64Asm, pairs: list[tuple[int, int]]) -> None:
    for dst_off, src_off in pairs:
        asm.ldr(0, CTX_REG, src_off)
        asm.str(0, CTX_REG, dst_off)


def build_claimsbench_binary(out_path: pathlib.Path | None = None) -> dict:
    asm = Arm64Asm()

    # Constants in __const rodata
    asm.add_f64_const("c_one_f64", 1.0)
    asm.add_f64_const("c_half_f64", 0.5)
    asm.add_f64_const("c_10000_f64", 10000.0)
    asm.add_f64_const("c_p90_f64", 0.90)
    asm.add_f64_const("c_p99_f64", 0.99)
    asm.add_f64x2_const("c_one_2d", 1.0, 1.0)
    asm.add_f64x2_const("c_half_2d", 0.5, 0.5)

    # ---------------- Entry Point (_start) ----------------
    asm.label("_start")
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, EXIT_BAD_ARGC)
    asm.label("_argc_ok")

    asm.ldr(19, 1, 8)   # argv[1] = in_path
    asm.ldr(20, 1, 16)  # argv[2] = out_path

    # Allocate 4 KiB ctx block -> x28
    asm.mov_imm64(1, CTX_BYTES)
    emit_mmap_anon(asm, 1, CTX_REG, err_code=6)
    asm.str(19, CTX_REG, CTX_IN_PATH)
    asm.str(20, CTX_REG, CTX_OUT_PATH)

    # Open, fstat64, lseek, mmap input RO (min_size = 128 B); keep in_fd open to pin inode
    asm.mov(0, 19)
    asm.mov_imm64(1, IN_HEADER_BYTES)
    asm.bl("_open_mmap_ro")
    asm.str(0, CTX_REG, CTX_IN_PTR)
    asm.str(1, CTX_REG, CTX_IN_SIZE)
    asm.str(2, CTX_REG, CTX_IN_DEV)
    asm.str(3, CTX_REG, CTX_IN_INO)
    asm.str(4, CTX_REG, CTX_IN_FD)

    # Fast exact-path aliasing reject (authoritative TOCTOU-free fstat64 check runs inside _write_file)
    asm.ldr(0, CTX_REG, CTX_IN_PATH)
    asm.ldr(1, CTX_REG, CTX_OUT_PATH)
    asm.bl("_check_not_same_path")

    # ---------------- Header & Bounds Validation (exit 3) ----------------
    asm.ldr(19, CTX_REG, CTX_IN_PTR)
    asm.ldr(0, 19, 0)
    asm.mov_imm64(1, IN_MAGIC_VER)
    asm.cmp(0, 1)
    asm.b_cond("ne", "_main_bad_input")

    for idx, ctx_off in [
        (8, CTX_N_ROWS_0),
        (16, CTX_N_ROWS_1),
        (24, CTX_N_PROV_0),
        (32, CTX_N_PROV_1),
        (40, CTX_N_SERVICES),
        (48, CTX_N_GROUPS),
    ]:
        asm.ldr(0, 19, idx)
        asm.str(0, CTX_REG, ctx_off)

    # Bounds checks (unsigned: 1 <= val <= MAX)
    for ctx_off, max_val in [
        (CTX_N_ROWS_0, MAX_ROWS),
        (CTX_N_ROWS_1, MAX_ROWS),
        (CTX_N_PROV_0, MAX_PROVS),
        (CTX_N_PROV_1, MAX_PROVS),
        (CTX_N_SERVICES, MAX_SERVICES),
        (CTX_N_GROUPS, MAX_GROUPS),
    ]:
        asm.ldr(0, CTX_REG, ctx_off)
        asm.cbz(0, "_main_bad_input")
        asm.mov_imm64(1, max_val)
        asm.cmp(0, 1)
        asm.b_cond("hi", "_main_bad_input")

    # Require n_prov_t <= n_rows_t
    asm.ldr(0, CTX_REG, CTX_N_PROV_0)
    asm.ldr(1, CTX_REG, CTX_N_ROWS_0)
    asm.cmp(0, 1)
    asm.b_cond("hi", "_main_bad_input")
    asm.ldr(0, CTX_REG, CTX_N_PROV_1)
    asm.ldr(1, CTX_REG, CTX_N_ROWS_1)
    asm.cmp(0, 1)
    asm.b_cond("hi", "_main_bad_input")

    # Map Period 0 & Period 1 pointers and assert exact file size match
    asm.mov_imm64(0, IN_HEADER_BYTES)
    asm.ldr(1, CTX_REG, CTX_N_PROV_0)
    asm.ldr(2, CTX_REG, CTX_N_ROWS_0)
    asm.add_imm(3, CTX_REG, CTX_P0_IN_OFF)
    asm.bl("_map_period")

    asm.ldr(1, CTX_REG, CTX_N_PROV_1)
    asm.ldr(2, CTX_REG, CTX_N_ROWS_1)
    asm.add_imm(3, CTX_REG, CTX_P1_IN_OFF)
    asm.bl("_map_period")

    asm.ldr(1, CTX_REG, CTX_IN_SIZE)
    asm.cmp(0, 1)
    asm.b_cond("ne", "_main_bad_input")

    # Validate Period 0 and Period 1 payload contents
    asm.add_imm(0, CTX_REG, CTX_P0_IN_OFF)
    asm.ldr(1, CTX_REG, CTX_N_PROV_0)
    asm.ldr(2, CTX_REG, CTX_N_ROWS_0)
    asm.bl("_validate_period")

    asm.add_imm(0, CTX_REG, CTX_P1_IN_OFF)
    asm.ldr(1, CTX_REG, CTX_N_PROV_1)
    asm.ldr(2, CTX_REG, CTX_N_ROWS_1)
    asm.bl("_validate_period")
    asm.b("_main_alloc")

    asm.label("_main_bad_input")
    emit_exit(asm, EXIT_BAD_INPUT)

    # ---------------- Allocate Output Buffer & Unified Scratchpad ----------------
    asm.label("_main_alloc")
    asm.ldr(19, CTX_REG, CTX_N_PROV_0)
    asm.ldr(20, CTX_REG, CTX_N_PROV_1)
    asm.ldr(21, CTX_REG, CTX_N_SERVICES)
    asm.ldr(22, CTX_REG, CTX_N_GROUPS)

    # n_out_f64 = 9*P0 + 10*P1 + 10*K + 21*G
    asm.movz(1, 9)
    asm.mul(0, 19, 1)
    asm.movz(1, 10)
    asm.madd(0, 20, 1, 0)
    asm.madd(0, 21, 1, 0)
    asm.movz(1, 21)
    asm.madd(0, 22, 1, 0)
    asm.str(0, CTX_REG, CTX_N_OUT_F64)
    asm.lsl_imm(0, 0, 3)
    asm.add_imm(0, 0, OUT_HEADER_BYTES)
    asm.str(0, CTX_REG, CTX_OUT_BYTES)
    emit_mmap_anon(asm, 0, 23, err_code=6)  # x23 = out_buf
    asm.str(23, CTX_REG, CTX_OUT_BUF)

    # Partition output array pointers sequentially starting at out_buf + 192
    asm.add_imm(24, 23, OUT_HEADER_BYTES)  # x24 = cursor
    asm.str(24, CTX_REG, CTX_P0_OUT_BASE)
    asm.movz(1, 9)
    asm.mul(2, 19, 1)
    asm.lsl_imm(2, 2, 3)
    asm.add(24, 24, 2)

    asm.str(24, CTX_REG, CTX_P1_OUT_BASE)
    asm.movz(1, 10)
    asm.mul(2, 20, 1)
    asm.lsl_imm(2, 2, 3)
    asm.add(24, 24, 2)

    asm.lsl_imm(25, 21, 3)  # K * 8
    for off_s in (
        CTX_SVC_Q0, CTX_SVC_C0, CTX_SVC_P0, CTX_SVC_Q1, CTX_SVC_C1,
        CTX_SVC_P1, CTX_SVC_DC, CTX_SVC_VOL, CTX_SVC_PRC, CTX_SVC_EE,
    ):
        asm.str(24, CTX_REG, off_s)
        asm.add(24, 24, 25)

    asm.lsl_imm(25, 22, 3)  # G * 8
    for off_g in (
        CTX_GRP_Q0, CTX_GRP_C0, CTX_GRP_Q1, CTX_GRP_C1,
        CTX_GRP_DC, CTX_GRP_VOL, CTX_GRP_PRC, CTX_GRP_EE,
        CTX_GRP_CNT1, CTX_GRP_IM1, CTX_GRP_IV1, CTX_GRP_IP90, CTX_GRP_IP99,
        CTX_GRP_AM1, CTX_GRP_AV1, CTX_GRP_AP90, CTX_GRP_AP99,
        CTX_GRP_HM1, CTX_GRP_HV1, CTX_GRP_HP90, CTX_GRP_HP99,
    ):
        asm.str(24, CTX_REG, off_g)
        asm.add(24, 24, 25)

    # Compute max_rows (x25) and max_prov (x26) for unified scratchpad
    asm.ldr(0, CTX_REG, CTX_N_ROWS_0)
    asm.ldr(1, CTX_REG, CTX_N_ROWS_1)
    asm.cmp(0, 1)
    asm.csel(25, 0, 1, "hs")
    asm.cmp(19, 20)
    asm.csel(26, 19, 20, "hs")

    # Scratchpad sizes (each aligned to 16 B):
    #   row_c_alw: max_rows * 8
    #   svc_qc:    n_services * 16 (L1D-hot interleaved {Q, C} for NEON fadd.2d scatter)
    #   sort_buf:  max_prov * 8
    #   grp_off:   (G + 1) * 4
    #   grp_cur:   G * 4
    #   grp_mem:   max_prov * 4
    asm.lsl_imm(2, 25, 3)
    _emit_align16(asm, 2, 7)      # x2 = sz_row_f64
    asm.lsl_imm(8, 21, 4)         # x8 = sz_svc_qc = n_services * 16 (already 16-byte aligned)
    asm.lsl_imm(3, 26, 3)
    _emit_align16(asm, 3, 7)      # x3 = sz_sort
    asm.add_imm(4, 22, 1)
    asm.lsl_imm(4, 4, 2)
    _emit_align16(asm, 4, 7)      # x4 = sz_goff
    asm.lsl_imm(5, 22, 2)
    _emit_align16(asm, 5, 7)      # x5 = sz_gcur
    asm.lsl_imm(6, 26, 2)
    _emit_align16(asm, 6, 7)      # x6 = sz_gmem

    asm.add(0, 2, 8)
    asm.add(0, 0, 3)
    asm.add(0, 0, 4)
    asm.add(0, 0, 5)
    asm.add(0, 0, 6)
    asm.stp_pre(2, 8, SP, -16)
    asm.stp_pre(3, 4, SP, -16)
    asm.stp_pre(5, 6, SP, -16)
    emit_mmap_anon(asm, 0, 10, err_code=6)  # x10 = scratch_base
    asm.ldp_post(5, 6, SP, 16)
    asm.ldp_post(3, 4, SP, 16)
    asm.ldp_post(2, 8, SP, 16)

    asm.str(10, CTX_REG, CTX_SC_CALW)
    asm.add(10, 10, 2)
    asm.str(10, CTX_REG, CTX_SC_PBAR)  # holds L1D-hot interleaved svc_QC
    asm.add(10, 10, 8)
    asm.str(10, CTX_REG, CTX_SC_SORT)
    asm.add(10, 10, 3)
    asm.str(10, CTX_REG, CTX_SC_GOFF)
    asm.add(10, 10, 4)
    asm.str(10, CTX_REG, CTX_SC_GCUR)
    asm.add(10, 10, 5)
    asm.str(10, CTX_REG, CTX_SC_GMEM)

    # Pre-zero ALL output and scratch buffers outside compute timer identically to C `memset(..., 0, ...)`
    asm.ldr(0, CTX_REG, CTX_OUT_BUF)
    asm.ldr(1, CTX_REG, CTX_OUT_BYTES)
    asm.lsr_imm(1, 1, 3)  # out_bytes is always a multiple of 8
    _emit_zero_u64_loop(asm, 0, 1, 2, "_touch_out")

    asm.ldr(0, CTX_REG, CTX_SC_CALW)
    asm.ldr(1, CTX_REG, CTX_SC_GMEM)
    asm.sub(1, 1, 0)
    asm.add(1, 1, 6)      # total scratchpad bytes (16-byte aligned)
    asm.lsr_imm(1, 1, 3)  # count of 8-byte words
    _emit_zero_u64_loop(asm, 0, 1, 2, "_touch_sc")

    # ---------------- Start Hardware Compute Timer ----------------
    asm.isb()
    asm.mrs_cntvct(9)
    asm.mrs_cntfrq(10)
    asm.str(9, CTX_REG, CTX_T_START)
    asm.str(10, CTX_REG, CTX_FREQ_HZ)

    # ---------------- Compute Period 0 (full_stats = 0) ----------------
    _emit_copy_ctx_ptrs(
        asm,
        [
            (CTX_CUR_N_ROWS, CTX_N_ROWS_0),
            (CTX_CUR_N_PROV, CTX_N_PROV_0),
            (CTX_CUR_IN_OFF, CTX_P0_IN_OFF),
            (CTX_CUR_IN_GRP, CTX_P0_IN_GRP),
            (CTX_CUR_IN_SVC, CTX_P0_IN_SVC),
            (CTX_CUR_IN_Q, CTX_P0_IN_Q),
            (CTX_CUR_IN_ALW, CTX_P0_IN_ALW),
            (CTX_CUR_IN_SUB, CTX_P0_IN_SUB),
            (CTX_CUR_IN_MED, CTX_P0_IN_MED),
            (CTX_CUR_SVC_Q, CTX_SVC_Q0),
            (CTX_CUR_SVC_C, CTX_SVC_C0),
            (CTX_CUR_SVC_P, CTX_SVC_P0),
            (CTX_CUR_GRP_Q, CTX_GRP_Q0),
            (CTX_CUR_GRP_C, CTX_GRP_C0),
        ],
    )
    asm.movz(0, 0)
    asm.str(0, CTX_REG, CTX_CUR_FULL)
    asm.str(0, CTX_REG, CTX_CUR_PROV_ZHHI)
    asm.ldr(1, CTX_REG, CTX_P0_OUT_BASE)
    asm.ldr(2, CTX_REG, CTX_N_PROV_0)
    asm.lsl_imm(2, 2, 3)
    for off_p in (
        CTX_CUR_PROV_Q, CTX_CUR_PROV_C, CTX_CUR_PROV_CSTD, CTX_CUR_PROV_INT,
        CTX_CUR_PROV_HHI, CTX_CUR_PROV_ACR, CTX_CUR_PROV_MCR, CTX_CUR_PROV_ZINT, CTX_CUR_PROV_ZACR,
    ):
        asm.str(1, CTX_REG, off_p)
        asm.add(1, 1, 2)

    asm.bl("_compute_period")
    _emit_copy_ctx_ptrs(
        asm,
        [
            (CTX_TOT_C0, CTX_CUR_TOT_C),
            (CTX_TOT_SUB0, CTX_CUR_TOT_SUB),
            (CTX_TOT_MED0, CTX_CUR_TOT_MED),
        ],
    )

    # ---------------- Compute Period 1 (full_stats = 1) ----------------
    _emit_copy_ctx_ptrs(
        asm,
        [
            (CTX_CUR_N_ROWS, CTX_N_ROWS_1),
            (CTX_CUR_N_PROV, CTX_N_PROV_1),
            (CTX_CUR_IN_OFF, CTX_P1_IN_OFF),
            (CTX_CUR_IN_GRP, CTX_P1_IN_GRP),
            (CTX_CUR_IN_SVC, CTX_P1_IN_SVC),
            (CTX_CUR_IN_Q, CTX_P1_IN_Q),
            (CTX_CUR_IN_ALW, CTX_P1_IN_ALW),
            (CTX_CUR_IN_SUB, CTX_P1_IN_SUB),
            (CTX_CUR_IN_MED, CTX_P1_IN_MED),
            (CTX_CUR_SVC_Q, CTX_SVC_Q1),
            (CTX_CUR_SVC_C, CTX_SVC_C1),
            (CTX_CUR_SVC_P, CTX_SVC_P1),
            (CTX_CUR_GRP_Q, CTX_GRP_Q1),
            (CTX_CUR_GRP_C, CTX_GRP_C1),
            (CTX_CUR_GRP_CNT, CTX_GRP_CNT1),
            (CTX_CUR_GRP_IM, CTX_GRP_IM1),
            (CTX_CUR_GRP_IV, CTX_GRP_IV1),
            (CTX_CUR_GRP_IP90, CTX_GRP_IP90),
            (CTX_CUR_GRP_IP99, CTX_GRP_IP99),
            (CTX_CUR_GRP_AM, CTX_GRP_AM1),
            (CTX_CUR_GRP_AV, CTX_GRP_AV1),
            (CTX_CUR_GRP_AP90, CTX_GRP_AP90),
            (CTX_CUR_GRP_AP99, CTX_GRP_AP99),
            (CTX_CUR_GRP_HM, CTX_GRP_HM1),
            (CTX_CUR_GRP_HV, CTX_GRP_HV1),
            (CTX_CUR_GRP_HP90, CTX_GRP_HP90),
            (CTX_CUR_GRP_HP99, CTX_GRP_HP99),
        ],
    )
    asm.movz(0, 1)
    asm.str(0, CTX_REG, CTX_CUR_FULL)
    asm.ldr(1, CTX_REG, CTX_P1_OUT_BASE)
    asm.ldr(2, CTX_REG, CTX_N_PROV_1)
    asm.lsl_imm(2, 2, 3)
    for off_p in (
        CTX_CUR_PROV_Q, CTX_CUR_PROV_C, CTX_CUR_PROV_CSTD, CTX_CUR_PROV_INT,
        CTX_CUR_PROV_HHI, CTX_CUR_PROV_ACR, CTX_CUR_PROV_MCR,
        CTX_CUR_PROV_ZINT, CTX_CUR_PROV_ZACR, CTX_CUR_PROV_ZHHI,
    ):
        asm.str(1, CTX_REG, off_p)
        asm.add(1, 1, 2)

    asm.bl("_compute_period")

    # ---------------- Exact Bennet Midpoint Price-Volume Decomposition (Services) ----------------
    _emit_copy_ctx_ptrs(
        asm,
        [
            (CTX_BEN_N, CTX_N_SERVICES),
            (CTX_BEN_Q0, CTX_SVC_Q0),
            (CTX_BEN_C0, CTX_SVC_C0),
            (CTX_BEN_Q1, CTX_SVC_Q1),
            (CTX_BEN_C1, CTX_SVC_C1),
            (CTX_BEN_P0, CTX_SVC_P0),
            (CTX_BEN_P1, CTX_SVC_P1),
            (CTX_BEN_DC, CTX_SVC_DC),
            (CTX_BEN_VOL, CTX_SVC_VOL),
            (CTX_BEN_PRC, CTX_SVC_PRC),
            (CTX_BEN_EE, CTX_SVC_EE),
        ],
    )
    asm.bl("_bennet_decompose")
    asm.str_d(0, CTX_REG, CTX_TOT_VOL)
    asm.str_d(1, CTX_REG, CTX_TOT_PRC)
    asm.str_d(2, CTX_REG, CTX_TOT_EE)
    asm.str(0, CTX_REG, CTX_N_COMMON)

    # ---------------- Exact Bennet Midpoint Price-Volume Decomposition (Peer Groups) ----------------
    _emit_copy_ctx_ptrs(
        asm,
        [
            (CTX_BEN_N, CTX_N_GROUPS),
            (CTX_BEN_Q0, CTX_GRP_Q0),
            (CTX_BEN_C0, CTX_GRP_C0),
            (CTX_BEN_Q1, CTX_GRP_Q1),
            (CTX_BEN_C1, CTX_GRP_C1),
            (CTX_BEN_DC, CTX_GRP_DC),
            (CTX_BEN_VOL, CTX_GRP_VOL),
            (CTX_BEN_PRC, CTX_GRP_PRC),
            (CTX_BEN_EE, CTX_GRP_EE),
        ],
    )
    asm.movz(0, 0)
    asm.str(0, CTX_REG, CTX_BEN_P0)
    asm.str(0, CTX_REG, CTX_BEN_P1)
    asm.bl("_bennet_decompose")

    # ---------------- Populate FP64 Summary Header & Full Post-Compute 0x7FF Finiteness Scan ----------------
    asm.ldr(19, CTX_REG, CTX_OUT_BUF)
    for out_off, ctx_off in [
        (64, CTX_TOT_C0),
        (72, CTX_CUR_TOT_C),
        (80, CTX_TOT_VOL),
        (88, CTX_TOT_PRC),
        (96, CTX_TOT_EE),
        (104, CTX_CUR_NP90_ACR),
        (112, CTX_CUR_NP99_ACR),
        (120, CTX_CUR_NP90_INT),
        (128, CTX_CUR_NP99_INT),
        (136, CTX_CUR_NP90_HHI),
        (144, CTX_CUR_NP99_HHI),
        (152, CTX_TOT_SUB0),
        (160, CTX_CUR_TOT_SUB),
        (168, CTX_TOT_MED0),
        (176, CTX_CUR_TOT_MED),
        (184, CTX_N_COMMON),
    ]:
        asm.ldr(0, CTX_REG, ctx_off)
        asm.str(0, 19, out_off)

    # Scan ALL 15 header FP64 summary scalars + ALL n_out_f64 payload values for IEEE-754 0x7FF (NaN/Inf -> exit 11)
    asm.add_imm(0, 19, 64)
    asm.movz(1, 15)
    asm.bl("_check_all_finite")
    asm.add_imm(0, 19, OUT_HEADER_BYTES)
    asm.ldr(1, CTX_REG, CTX_N_OUT_F64)
    asm.bl("_check_all_finite")

    # ---------------- Stop Hardware Compute Timer & Overflow-Safe ns Conversion ----------------
    asm.isb()
    asm.mrs_cntvct(9)
    asm.ldr(10, CTX_REG, CTX_T_START)
    asm.sub(9, 9, 10)  # x9 = ticks
    asm.ldr(10, CTX_REG, CTX_FREQ_HZ)  # x10 = freq_hz
    # compute_ns = (ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq
    asm.udiv(11, 9, 10)        # q = ticks / freq
    asm.msub(12, 11, 10, 9)    # r = ticks - q * freq
    asm.mov_imm64(13, 1_000_000_000)
    asm.mul(14, 11, 13)        # q * 1e9
    asm.mul(15, 12, 13)        # r * 1e9
    asm.udiv(15, 15, 10)       # (r * 1e9) / freq
    asm.add(14, 14, 15)        # x14 = compute_ns

    # Populate CBOT u64 header metadata & timer fields
    asm.mov_imm64(0, OUT_MAGIC_VER)
    asm.str(0, 19, 0)
    for out_off, ctx_off in [
        (8, CTX_N_PROV_0),
        (16, CTX_N_PROV_1),
        (24, CTX_N_SERVICES),
        (32, CTX_N_GROUPS),
    ]:
        asm.ldr(0, CTX_REG, ctx_off)
        asm.str(0, 19, out_off)
    asm.str(9, 19, 40)   # cntvct_ticks
    asm.str(10, 19, 48)  # cntfrq_hz
    asm.str(14, 19, 56)  # compute_ns

    # ---------------- TOCTOU-Free Verified Write, Close Input FD, Exit 0 ----------------
    asm.ldr(0, CTX_REG, CTX_OUT_PATH)
    asm.ldr(1, CTX_REG, CTX_OUT_BUF)
    asm.ldr(2, CTX_REG, CTX_OUT_BYTES)
    asm.ldr(3, CTX_REG, CTX_IN_DEV)
    asm.ldr(4, CTX_REG, CTX_IN_INO)
    asm.bl("_write_file")

    asm.ldr(0, CTX_REG, CTX_IN_FD)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 0)

    # ---------------- Subroutines ----------------
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_check_not_same_path_subroutine(asm)
    emit_write_file_subroutine(asm)
    _emit_map_period_subroutine(asm)
    _emit_validate_period_subroutine(asm)
    _emit_check_all_finite_subroutine(asm)
    _emit_heapsort_f64_subroutine(asm)
    _emit_linear_pct_subroutine(asm)
    _emit_compute_period_subroutine(asm)
    _emit_bennet_decompose_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    dst = out_path or (ROOT / "dist" / "claimsbench_arm64")
    info = emit_macho_arm64(machine_bytes, code_len, dst, identifier="claimsbench_arm64")
    return info


if __name__ == "__main__":
    meta = build_claimsbench_binary()
    print(
        f"Built {meta['binary']}: {meta['total_bytes']:,} B "
        f"({meta['code_bytes']:,} B code / {meta['instruction_count']:,} insns, "
        f"{meta['rodata_bytes']} B rodata) sha256={meta['sha256']}"
    )
