"""Binary hygiene, disassembly safety, manifest integrity, and leak audit tests."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "dist" / "claimsbench_arm64"


def test_binary_size_and_macho_hygiene() -> None:
    assert BIN_PATH.exists(), "dist/claimsbench_arm64 missing"
    size = BIN_PATH.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} exceeds 65,536 B cap"

    # Zero undefined libc/libm symbols
    nm = subprocess.run(["nm", "-u", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert nm.returncode == 0 and nm.stdout.strip() == "", f"Undefined symbols found: {nm.stdout!r}"

    # Valid inline SHA-256 Mach-O code signature
    cs = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert cs.returncode == 0, f"codesign verification failed: {cs.stderr}"


def test_disassembly_neon_and_safety_guards() -> None:
    otool = subprocess.run(
        ["otool", "-tvj", str(BIN_PATH)], capture_output=True, text=True, check=True, timeout=10
    )
    lines = otool.stdout.splitlines()

    # Genuine 128-bit NEON FP64 vector opcodes
    neon_lines = [ln for ln in lines if ".2d" in ln]
    assert len(neon_lines) >= 40, f"Expected >= 40 NEON .2d opcodes, got {len(neon_lines)}"

    # Forbidden NaN-swallowing or unordered FP branch instructions
    forbidden = re.compile(r"\b(fmaxnm|fminnm|b\.lt|b\.le)\b")
    bad_fp = [ln for ln in lines if forbidden.search(ln)]
    assert not bad_fp, "Forbidden FP instructions found:\n" + "\n".join(bad_fp[:10])

    # Full Reg-31 / SP / XZR / WZR misuse scan across entire disassembly:
    # - Disallow any unexpected xzr/wzr operand anywhere in disassembly
    # - Allow `sp` ONLY in standard stack prologue/epilogue/local-frame ops (`add/sub sp, sp, #imm`,
    #   `add xN, sp, #imm`, `ldr/str/stp/ldp ..., [sp...]`)
    insn_lines = [ln for ln in lines if ln.startswith("00000001") and "\t" in ln]
    bad_r31: list[str] = []
    zreg_re = re.compile(r"\b[xw]zr\b")
    sp_re = re.compile(r"\bsp\b")
    allowed_sp_re = re.compile(
        r"\t(?:(?:add|sub)\s+sp,\s*sp,\s*#0x[0-9a-f]+|"
        r"add\s+x\d+,\s*sp,\s*#0x[0-9a-f]+|"
        r"(?:ldr|str|stp|ldp)\s+[^[]+\[sp(?:,\s*#-?0x[0-9a-f]+)?\][!]?(?:,\s*#-?0x[0-9a-f]+)?)$"
    )
    for ln in insn_lines:
        if zreg_re.search(ln):
            bad_r31.append(f"unexpected zero-reg: {ln}")
        elif sp_re.search(ln) and not allowed_sp_re.search(ln):
            bad_r31.append(f"unexpected sp use: {ln}")
    assert not bad_r31, "Reg-31 / SP / XZR / WZR hazards found:\n" + "\n".join(bad_r31[:10])

    # Verify TOCTOU-free output open/fstat64/ftruncate path (NO SYS_STAT64=338 and NO O_TRUNC=0x601!)
    assert not any("#0x152" in ln for ln in insn_lines), "Racy SYS_STAT64 (338 / 0x152) must not be emitted"
    assert not any("#0x601" in ln for ln in insn_lines), "Racy O_WRONLY|O_CREAT|O_TRUNC (0x601) must not be emitted"
    assert any("#0xc9" in ln for ln in insn_lines), "SYS_FTRUNCATE (201 / 0xc9) missing from output writer"
    assert any("#0x153" in ln for ln in insn_lines), "SYS_FSTAT64 (339 / 0x153) missing from descriptor verification"

    # Reserved macOS platform register x18/w18 must never be touched
    x18_re = re.compile(r"\b[xw]18\b")
    bad_x18 = [ln for ln in lines if x18_re.search(ln)]
    assert not bad_x18, "Reserved platform register x18 used:\n" + "\n".join(bad_x18[:10])

    # No undecodable .long instruction words
    bad_long = [ln for ln in lines if ".long" in ln]
    assert not bad_long, "Undecodable .long words found:\n" + "\n".join(bad_long[:10])

    # Verify hardware timer instructions present
    assert any("CNTVCT_EL0" in ln for ln in lines), "CNTVCT_EL0 timer read missing"
    assert any("CNTFRQ_EL0" in ln for ln in lines), "CNTFRQ_EL0 frequency read missing"
    assert any("\tisb" in ln for ln in lines), "ISB pipeline barrier missing before timer read"


def test_manifest_pinned_hashes_readonly(tmp_path: pathlib.Path) -> None:
    from scripts.fetch_data import EXPECTED_PINNED_FILES, EXPECTED_RAW_SOURCES, verify_manifest

    manifest_path = REPO_ROOT / "data" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest["files"]
    assert set(files.keys()) == EXPECTED_PINNED_FILES
    assert set(manifest["sources"].keys()) == set(EXPECTED_RAW_SOURCES.keys())
    assert verify_manifest() == 0

    # Fail-closed check: incomplete manifest (missing 1 file) MUST fail
    incomplete = json.loads(manifest_path.read_text(encoding="utf-8"))
    incomplete["files"].pop("data/cms_inpatient_metadata.json")
    bad_m = tmp_path / "incomplete_manifest.json"
    bad_m.write_text(json.dumps(incomplete), encoding="utf-8")
    assert verify_manifest(bad_m) != 0

    # Fail-closed check: extra unexpected entry MUST fail
    extra = json.loads(manifest_path.read_text(encoding="utf-8"))
    extra["files"]["README.md"] = {"bytes": 1, "sha256": "0" * 64}
    extra_m = tmp_path / "extra_manifest.json"
    extra_m.write_text(json.dumps(extra), encoding="utf-8")
    assert verify_manifest(extra_m) != 0

    # Fail-closed check: corrupt raw CSV digest MUST fail
    bad_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_raw["sources"]["cms_inpatient_2023"]["raw_csv_sha256"] = "0" * 64
    bad_raw_m = tmp_path / "bad_raw_manifest.json"
    bad_raw_m.write_text(json.dumps(bad_raw), encoding="utf-8")
    assert verify_manifest(bad_raw_m) != 0

    # Fail-closed check: --verify --refresh MUST be mutually exclusive (argparse exit 2, no writes)
    mut = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify", "--refresh"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert mut.returncode == 2 and "not allowed with argument" in mut.stderr


def test_zero_workflows_and_zero_personal_leaks() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), ".github/workflows must not exist (CI Local rule)"

    # Build sensitive pattern dynamically so this test file itself contains zero literal leaks
    host_tokens = [
        "mac" + "mini",
        "dulal" + "m5",
        "dulal" + "m4",
        "agent" + "box",
        "mddeluair" + "hossen",
        "rat" + "na",
    ]
    leak_re = re.compile(
        r"/" + r"Users/[A-Za-z0-9_.-]+|"
        r"/" + r"home/[A-Za-z0-9_.-]+|"
        r"/" + r"Volumes/[A-Za-z0-9_.-]+|"
        r"@gmail\.com|"
        r"\$HOME/dotfiles|~/dotfiles|"
        + r"\b(?:" + "|".join(host_tokens) + r")\b",
        re.IGNORECASE,
    )
    exts = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh"}
    leaks: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in exts:
            continue
        if any(part in {".git", ".venv", "build", "__pycache__", ".pytest_cache"} for part in p.parts):
            continue
        if p.name == "test_binary_hygiene.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            if leak_re.search(line):
                leaks.append(f"{p.relative_to(REPO_ROOT)}:{idx}: {line.strip()[:120]}")
    assert not leaks, "Personal path, Gmail, or dotfiles leaks found:\n" + "\n".join(leaks)

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "deluair@users.noreply.github.com" in pyproject
