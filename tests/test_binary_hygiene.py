"""Binary hygiene, disassembly safety, manifest integrity, and leak audit tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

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

    # Reg-31 / SP / XZR / WZR misuse scan across entire disassembly
    reg31_bad = re.compile(
        r"\b(mov\s+[xw]\d+,\s*sp|orr\s+[^,]+,\s*[^,]+,\s*sp|sub\s+[xw]\d+,\s*[xw]\d+,\s*sp|"
        r"add\s+sp,\s*xzr|mov\s+sp,\s*xzr|str\s+[^,]+,\s*\[xzr|ldr\s+[^,]+,\s*\[xzr)\b"
    )
    bad_r31 = [ln for ln in lines if reg31_bad.search(ln)]
    assert not bad_r31, "Reg-31 / SP hazards found:\n" + "\n".join(bad_r31[:10])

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


def test_manifest_pinned_hashes_readonly() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) >= 4
    assert "data/cms_inpatient_2023_2024.bin" in files
    for rel, meta in files.items():
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing pinned file: {rel}"
        raw = p.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], f"SHA-256 mismatch for {rel}"
        assert len(raw) == meta["bytes"], f"Byte-length mismatch for {rel}"


def test_zero_workflows_and_zero_personal_leaks() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), ".github/workflows must not exist (CI Local rule)"

    leak_re = re.compile(
        r"/" + r"Users/[A-Za-z0-9_.-]+|"
        r"/" + r"Volumes/[A-Za-z0-9_.-]+|"
        r"@gmail\.com|"
        r"\$HOME/dotfiles|~/dotfiles"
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
