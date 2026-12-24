#!/usr/bin/env python3
"""Primary-source CMS Medicare Inpatient Hospitals data fetcher and SHA-256 verifier.

Primary sources (published national US Medicare Fee-for-Service Inpatient Hospitals —
by Provider and Service, CY 2023 & CY 2024, zero mock data; covers acute-care IPPS
hospitals plus IPPS-exempt Maryland hospitals; ~75% of IPPS discharges after CMS <11
cell suppression; peer groups are 51 state/jurisdiction hospital peer groups):
  1. CMS Medicare Inpatient Hospitals - by Provider and Service (DY23 / RY25, released 2025-05-22):
     https://data.cms.gov/sites/default/files/2025-05/ca1c9013-8c7c-4560-a4a1-28cf7e43ccc8/MUP_INP_RY25_P03_V10_DY23_PrvSvc.CSV
  2. CMS Medicare Inpatient Hospitals - by Provider and Service (DY24 / RY26, released 2026-04-23):
     https://data.cms.gov/sites/default/files/2026-04/828defb5-c9e6-4442-8c1b-f27bc0799daf/MUP_INP_RY26_P03_V10_DY24_PrvSvc.CSV

CMS data integrity & suppression rules enforced explicitly:
  - Cells with < 11 Medicare FFS discharges are suppressed by CMS prior to publication;
    this script verifies min(Tot_Dschrgs) == 11 and never imputes suppressed cells.
  - Discharges are never summed across MS-DRGs to claim unique patients/beneficiaries.
  - Submitted covered charges (`Avg_Submtd_Cvrd_Chrg`), total allowed payments
    (`Avg_Tot_Pymt_Amt`: Medicare + beneficiary coinsurance/deductible + primary payer),
    and Medicare program payments (`Avg_Mdcr_Pymt_Amt`) are stored strictly separately.

By default (no flags or `--verify`), this script runs strictly read-only and fails
closed if `data/manifest.json` is missing, incomplete, contains unexpected entries,
or any pinned raw/derived file or decompressed raw CSV fails LF or SHA-256 verification.
Pass `--refresh` (mutually exclusive with `--verify`) to re-download and rebuild.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import pathlib
import sys
import urllib.request
from datetime import UTC, datetime

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.protocol import pack_input_binary  # noqa: E402

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

CMS_INP_2023_URL = (
    "https://data.cms.gov/sites/default/files/2025-05/"
    "ca1c9013-8c7c-4560-a4a1-28cf7e43ccc8/MUP_INP_RY25_P03_V10_DY23_PrvSvc.CSV"
)
CMS_INP_2024_URL = (
    "https://data.cms.gov/sites/default/files/2026-04/"
    "828defb5-c9e6-4442-8c1b-f27bc0799daf/MUP_INP_RY26_P03_V10_DY24_PrvSvc.CSV"
)

TEXT_FILES = {
    "data/cms_inpatient_metadata.json",
}

EXPECTED_PINNED_FILES = frozenset(
    {
        "data/raw/MUP_INP_RY25_P03_V10_DY23_PrvSvc.csv.gz",
        "data/raw/MUP_INP_RY26_P03_V10_DY24_PrvSvc.csv.gz",
        "data/cms_inpatient_2023_2024.bin",
        "data/cms_inpatient_metadata.json",
    }
)

EXPECTED_RAW_SOURCES = {
    "cms_inpatient_2023": "data/raw/MUP_INP_RY25_P03_V10_DY23_PrvSvc.csv.gz",
    "cms_inpatient_2024": "data/raw/MUP_INP_RY26_P03_V10_DY24_PrvSvc.csv.gz",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "claimsbench-silicon/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


def _write_deterministic_gz(path: pathlib.Path, raw_bytes: bytes) -> None:
    """Write deterministic gzip (mtime=0, filename='') so repeated refreshes match byte-for-byte."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as gz:
        gz.write(raw_bytes)
    path.write_bytes(buf.getvalue())


def _parse_cms_inpatient_csv(raw_bytes: bytes) -> list[dict]:
    """Parse raw CMS Inpatient Provider-and-Service CSV with strict validation."""
    text = raw_bytes.decode("cp1252")
    reader = csv.DictReader(io.StringIO(text))
    rows: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    min_dschrg = float("inf")
    for rec in reader:
        ccn = rec["Rndrng_Prvdr_CCN"].strip()
        name = rec["Rndrng_Prvdr_Org_Name"].strip()
        city = rec["Rndrng_Prvdr_City"].strip()
        state = rec["Rndrng_Prvdr_State_Abrvtn"].strip()
        ruca = rec["Rndrng_Prvdr_RUCA"].strip()
        drg_cd = rec["DRG_Cd"].strip()
        drg_desc = rec["DRG_Desc"].strip()
        q = float(rec["Tot_Dschrgs"])
        p_sub = float(rec["Avg_Submtd_Cvrd_Chrg"])
        p_alw = float(rec["Avg_Tot_Pymt_Amt"])
        p_med = float(rec["Avg_Mdcr_Pymt_Amt"])
        assert ccn and state and drg_cd, f"Empty key field in row: {rec}"
        assert all(math.isfinite(v) for v in (q, p_sub, p_alw, p_med)), f"Non-finite value: {rec}"
        assert q >= 11.0, f"Unexpected discharge count < 11 (violates CMS suppression rule): {q}"
        assert p_sub > 0.0 and p_alw > 0.0 and p_med >= 0.0, f"Invalid payment value: {rec}"
        key = (ccn, drg_cd)
        assert key not in seen_keys, f"Duplicate (CCN, DRG) key: {key}"
        seen_keys.add(key)
        if q < min_dschrg:
            min_dschrg = q
        rows.append(
            {
                "ccn": ccn,
                "name": name,
                "city": city,
                "state": state,
                "ruca": ruca,
                "drg_cd": drg_cd,
                "drg_desc": drg_desc,
                "q": q,
                "p_sub": p_sub,
                "p_alw": p_alw,
                "p_med": p_med,
            }
        )
    assert min_dschrg == 11.0, f"Expected CMS min discharge == 11, got {min_dschrg}"
    return rows


def _build_period_arrays(
    rows: list[dict], svc_to_id: dict[str, int], grp_to_id: dict[str, int]
) -> tuple[dict[str, np.ndarray], list[dict]]:
    # Group rows by provider CCN sorted lexicographically; within each provider sort by svc_id ascending
    by_ccn: dict[str, list[dict]] = {}
    for r in rows:
        by_ccn.setdefault(r["ccn"], []).append(r)

    ccns_sorted = sorted(by_ccn.keys())
    n_prov = len(ccns_sorted)
    n_rows = len(rows)

    offsets = np.zeros(n_prov + 1, dtype="<u4")
    groups = np.zeros(n_prov, dtype="<u4")
    svc_id = np.zeros(n_rows, dtype="<u4")
    q = np.zeros(n_rows, dtype="<f8")
    p_alw = np.zeros(n_rows, dtype="<f8")
    p_sub = np.zeros(n_rows, dtype="<f8")
    p_med = np.zeros(n_rows, dtype="<f8")
    prov_meta: list[dict] = []

    cursor = 0
    for pid, ccn in enumerate(ccns_sorted):
        items = by_ccn[ccn]
        items.sort(key=lambda x: svc_to_id[x["drg_cd"]])
        state = items[0]["state"]
        assert all(x["state"] == state for x in items), f"Inconsistent state for CCN {ccn}"
        groups[pid] = grp_to_id[state]
        offsets[pid] = cursor
        prov_meta.append(
            {
                "pid": pid,
                "ccn": ccn,
                "name": items[0]["name"],
                "city": items[0]["city"],
                "state": state,
                "ruca": items[0]["ruca"],
                "n_drgs": len(items),
            }
        )
        prev_sid = -1
        for x in items:
            sid = svc_to_id[x["drg_cd"]]
            assert sid > prev_sid, f"Duplicate/unsorted service ID in CCN {ccn}"
            prev_sid = sid
            svc_id[cursor] = sid
            q[cursor] = x["q"]
            p_alw[cursor] = x["p_alw"]
            p_sub[cursor] = x["p_sub"]
            p_med[cursor] = x["p_med"]
            cursor += 1
    offsets[n_prov] = cursor
    assert cursor == n_rows
    return {
        "offsets": offsets,
        "groups": groups,
        "svc_id": svc_id,
        "q": q,
        "p_alw": p_alw,
        "p_sub": p_sub,
        "p_med": p_med,
    }, prov_meta


def verify_manifest(manifest_path: pathlib.Path | None = None) -> int:
    mpath = manifest_path or MANIFEST_PATH
    if not mpath.is_file():
        print(f"FAIL: missing manifest {mpath}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"FAIL: corrupt manifest JSON: {exc}", file=sys.stderr)
        return 1
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        print("FAIL: manifest has empty or missing 'files' map", file=sys.stderr)
        return 1

    # Fail closed on missing OR extra pinned file entries (exact-set coverage)
    got_keys = set(files.keys())
    if got_keys != EXPECTED_PINNED_FILES:
        missing = sorted(EXPECTED_PINNED_FILES - got_keys)
        extra = sorted(got_keys - EXPECTED_PINNED_FILES)
        print(
            f"FAIL: manifest 'files' set mismatch (missing={missing}, extra={extra})",
            file=sys.stderr,
        )
        return 1

    for rel in sorted(EXPECTED_PINNED_FILES):
        meta = files[rel]
        if not isinstance(meta, dict):
            print(f"FAIL: invalid metadata entry for {rel}", file=sys.stderr)
            return 1
        p = ROOT / rel
        if not p.is_file():
            print(f"FAIL: missing pinned file {rel}", file=sys.stderr)
            return 1
        raw = p.read_bytes()
        if rel in TEXT_FILES and b"\r" in raw:
            print(f"FAIL: non-LF line ending detected in {rel}", file=sys.stderr)
            return 1
        got_sha = sha256_bytes(raw)
        got_sz = len(raw)
        if got_sha != meta.get("sha256") or got_sz != meta.get("bytes"):
            print(
                f"FAIL: {rel} mismatch (bytes {got_sz} vs {meta.get('bytes')}, "
                f"sha256 {got_sha} vs {meta.get('sha256')})",
                file=sys.stderr,
            )
            return 1
        print(f"  OK {rel}: {got_sz:,} B sha256={got_sha[:16]}...")

    # Also verify decompressed raw CMS CSV byte counts and SHA-256 digests
    sources = manifest.get("sources")
    if not isinstance(sources, dict) or set(sources.keys()) != set(EXPECTED_RAW_SOURCES.keys()):
        print("FAIL: manifest 'sources' missing required CMS source entries", file=sys.stderr)
        return 1
    for src_key, gz_rel in sorted(EXPECTED_RAW_SOURCES.items()):
        src_meta = sources[src_key]
        if not isinstance(src_meta, dict):
            print(f"FAIL: invalid source metadata for {src_key}", file=sys.stderr)
            return 1
        try:
            raw_csv = gzip.decompress((ROOT / gz_rel).read_bytes())
        except Exception as exc:
            print(f"FAIL: could not decompress {gz_rel}: {exc}", file=sys.stderr)
            return 1
        raw_sha = sha256_bytes(raw_csv)
        raw_sz = len(raw_csv)
        if raw_sha != src_meta.get("raw_csv_sha256") or raw_sz != src_meta.get("raw_csv_bytes"):
            print(
                f"FAIL: raw CSV digest mismatch for {src_key} "
                f"(bytes {raw_sz} vs {src_meta.get('raw_csv_bytes')}, "
                f"sha256 {raw_sha} vs {src_meta.get('raw_csv_sha256')})",
                file=sys.stderr,
            )
            return 1
        print(f"  OK raw CSV {src_key}: {raw_sz:,} B sha256={raw_sha[:16]}...")

    print(
        f"PASS: verified exact set of {len(files)} pinned files + "
        f"{len(EXPECTED_RAW_SOURCES)} decompressed raw CMS CSV digests."
    )
    return 0


def refresh_data(local_csv_dir: pathlib.Path | None = None) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    gz_2023 = RAW_DIR / "MUP_INP_RY25_P03_V10_DY23_PrvSvc.csv.gz"
    gz_2024 = RAW_DIR / "MUP_INP_RY26_P03_V10_DY24_PrvSvc.csv.gz"

    if local_csv_dir is not None and (local_csv_dir / "inp_2023.csv").is_file():
        raw_2023 = (local_csv_dir / "inp_2023.csv").read_bytes()
    elif gz_2023.is_file():
        raw_2023 = gzip.decompress(gz_2023.read_bytes())
    else:
        print(f"Downloading CMS Inpatient 2023 from {CMS_INP_2023_URL} ...")
        raw_2023 = _download_bytes(CMS_INP_2023_URL)

    if local_csv_dir is not None and (local_csv_dir / "inp_2024.csv").is_file():
        raw_2024 = (local_csv_dir / "inp_2024.csv").read_bytes()
    elif gz_2024.is_file():
        raw_2024 = gzip.decompress(gz_2024.read_bytes())
    else:
        print(f"Downloading CMS Inpatient 2024 from {CMS_INP_2024_URL} ...")
        raw_2024 = _download_bytes(CMS_INP_2024_URL)

    raw_2023_sha = sha256_bytes(raw_2023)
    raw_2024_sha = sha256_bytes(raw_2024)
    _write_deterministic_gz(gz_2023, raw_2023)
    _write_deterministic_gz(gz_2024, raw_2024)

    rows_2023 = _parse_cms_inpatient_csv(raw_2023)
    rows_2024 = _parse_cms_inpatient_csv(raw_2024)

    # Unified sorted MS-DRG dictionary and State/Jurisdiction peer-group dictionary
    drg_desc_map: dict[str, str] = {}
    for r in rows_2023:
        drg_desc_map[r["drg_cd"]] = r["drg_desc"]
    for r in rows_2024:
        drg_desc_map[r["drg_cd"]] = r["drg_desc"]  # prefer 2024 label if updated
    drg_codes = sorted(drg_desc_map.keys())
    svc_to_id = {code: idx for idx, code in enumerate(drg_codes)}

    states = sorted({r["state"] for r in rows_2023} | {r["state"] for r in rows_2024})
    grp_to_id = {st: idx for idx, st in enumerate(states)}

    arr_0, prov_meta_0 = _build_period_arrays(rows_2023, svc_to_id, grp_to_id)
    arr_1, prov_meta_1 = _build_period_arrays(rows_2024, svc_to_id, grp_to_id)

    bin_bytes = pack_input_binary(
        p0_offsets=arr_0["offsets"],
        p0_groups=arr_0["groups"],
        p0_svc_id=arr_0["svc_id"],
        p0_q=arr_0["q"],
        p0_p_alw=arr_0["p_alw"],
        p0_p_sub=arr_0["p_sub"],
        p0_p_med=arr_0["p_med"],
        p1_offsets=arr_1["offsets"],
        p1_groups=arr_1["groups"],
        p1_svc_id=arr_1["svc_id"],
        p1_q=arr_1["q"],
        p1_p_alw=arr_1["p_alw"],
        p1_p_sub=arr_1["p_sub"],
        p1_p_med=arr_1["p_med"],
        n_services=len(drg_codes),
        n_groups=len(states),
        year_0=2023,
        year_1=2024,
    )
    bin_path = DATA_DIR / "cms_inpatient_2023_2024.bin"
    bin_path.write_bytes(bin_bytes)

    metadata = {
        "schema_version": 1,
        "years": [2023, 2024],
        "n_rows_2023": len(rows_2023),
        "n_rows_2024": len(rows_2024),
        "n_providers_2023": len(prov_meta_0),
        "n_providers_2024": len(prov_meta_1),
        "n_services": len(drg_codes),
        "n_groups": len(states),
        "groups": states,
        "services": [{"sid": i, "drg_cd": c, "drg_desc": drg_desc_map[c]} for i, c in enumerate(drg_codes)],
        "providers_2023": prov_meta_0,
        "providers_2024": prov_meta_1,
    }
    meta_path = DATA_DIR / "cms_inpatient_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    pinned_rels = [
        "data/raw/MUP_INP_RY25_P03_V10_DY23_PrvSvc.csv.gz",
        "data/raw/MUP_INP_RY26_P03_V10_DY24_PrvSvc.csv.gz",
        "data/cms_inpatient_2023_2024.bin",
        "data/cms_inpatient_metadata.json",
    ]
    files_meta = {}
    for rel in pinned_rels:
        raw = (ROOT / rel).read_bytes()
        files_meta[rel] = {"bytes": len(raw), "sha256": sha256_bytes(raw)}

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {
            "cms_inpatient_2023": {
                "name": "CMS Medicare Inpatient Hospitals - by Provider and Service (DY23 / RY25)",
                "url": CMS_INP_2023_URL,
                "release_date": "2025-05-22",
                "raw_csv_bytes": len(raw_2023),
                "raw_csv_sha256": raw_2023_sha,
                "n_rows": len(rows_2023),
                "n_providers": len(prov_meta_0),
                "min_discharges_suppression_floor": 11,
            },
            "cms_inpatient_2024": {
                "name": "CMS Medicare Inpatient Hospitals - by Provider and Service (DY24 / RY26)",
                "url": CMS_INP_2024_URL,
                "release_date": "2026-04-23",
                "raw_csv_bytes": len(raw_2024),
                "raw_csv_sha256": raw_2024_sha,
                "n_rows": len(rows_2024),
                "n_providers": len(prov_meta_1),
                "min_discharges_suppression_floor": 11,
            },
        },
        "files": files_meta,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} with {len(files_meta)} pinned files.")
    return verify_manifest()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Verify or refresh pinned CMS Medicare Inpatient Hospitals 2023-2024 datasets."
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Read-only exact-set SHA-256 & LF verification (default).")
    mode.add_argument("--refresh", action="store_true", help="Download primary sources and rebuild files.")
    ap.add_argument("--local-csv-dir", type=pathlib.Path, default=None, help="Optional cached CSV dir (--refresh only).")
    args = ap.parse_args()
    if args.local_csv_dir is not None and not args.refresh:
        ap.error("--local-csv-dir can only be used with --refresh")
    if args.refresh:
        return refresh_data(local_csv_dir=args.local_csv_dir)
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
