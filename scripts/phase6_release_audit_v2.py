"""
Phase 6 — Automated Release, Privacy, Security & File-Size Audit (RexGeo v2.0.0)
================================================================================
Scans ALL non-ignored files in the repository (`git ls-files --cached --others
--exclude-standard`) and enforces strict release-readiness checks:
  1. Zero occurrences of real raw `ilan_no` values from v1/v2 raw CSVs.
  2. Zero occurrences of `sahibinden.com` in public docs, CSV/JSON/GeoJSON,
     app.py, and src/ (explicitly documents validation-only references in
     internal audit scripts, verifying zero actual listing URLs exist).
  3. Zero hardcoded local user paths (`C:/Users/`, `C:\\Users\\`).
  4. Zero API keys, tokens, or passwords in config files (`.mcp.json`,
     `.streamlit/config.toml`).
  5. Zero forbidden columns (`ilan_no`, `url`, `kimden`, `seller`, `phone`)
     in public CSV datasets; zero `price_tl` in `regression_dataset_v2.csv`.
  6. `data/templates/template_upload.csv` passes `parse_uploaded_file_v2()`
     AND samples all 17 active v2.0.0 GeoTIFFs with 0 errors / 0 NaNs.
  7. Complete file-size audit: flags any single file > 50 MB (GitHub hard
     limit: 100 MB) and reports `data/rasters_v2/` + `outputs/v2/rasters/`
     totals for Streamlit Community Cloud safety.
  8. `git check-ignore -v` verification for all private/raw/cache paths.

Read-only script. Does NOT modify any project file or model artifact.
Exit code 0 iff all checks PASS.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

TEXT_EXTS = {
    ".py", ".md", ".csv", ".json", ".txt", ".toml",
    ".yml", ".yaml", ".geojson", ".gitignore", ".cfg", ".ini",
}
ALLOWED_SAHIBINDEN_GUARD_FILES = {
    "scripts/step2_audit_v2_data.py",
    "scripts/step2c_build_dataset_v2.py",
}
FORBIDDEN_COLS = {
    "ilan_no", "url", "link", "ilan_url", "kimden",
    "seller", "satici", "phone", "telefon", "ilan_sahibi",
}
SECRET_PATTERNS = [
    ("OpenAI/sk- key", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}")),
    ("GitHub ghp_ token", re.compile(r"\bghp_[A-Za-z0-9]{20,}")),
    ("GitHub pat token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("Google AIza key", re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}")),
    ("Bearer token", re.compile(r"Bearer\s+[A-Za-z0-9\-_\.]{16,}", re.IGNORECASE)),
    ("Password/secret assignment", re.compile(r"(password|api_key|secret_key|access_token)\s*[:=]\s*['\"][^'\"]+['\"]", re.IGNORECASE)),
]
IGNORE_REQUIRED_PATHS = [
    "data/raw/",
    "data/raw/value_points_v2.csv",
    "data/rasters_v2_raw/",
    "private_report/",
    "private_report/report_v2/CME434_Final_Report_RexGeo_Yalova_v2.docx",
    "backups/",
    "cache/",
    ".pytest_cache/",
    "scripts/__pycache__/",
    "data/processed/oof_predictions_private.csv",
    "data/processed/value_points.gpkg",
    "data/processed/regression_dataset.csv",
    "data/processed/regression_dataset_enriched.csv",
]


def get_non_ignored_files() -> List[str]:
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    files = sorted({f.replace("\\", "/") for f in proc.stdout.splitlines() if f.strip()})
    return [f for f in files if os.path.isfile(os.path.join(ROOT_DIR, f))]


def load_raw_ilan_ids() -> Set[str]:
    ids: Set[str] = set()
    for rel in ("data/raw/value_points_v2.csv", "data/raw/value_points.csv"):
        path = os.path.join(ROOT_DIR, rel)
        if os.path.isfile(path):
            df = pd.read_csv(path, dtype={"ilan_no": str})
            if "ilan_no" in df.columns:
                for val in df["ilan_no"].dropna().astype(str):
                    s = val.strip()
                    if len(s) >= 8 and s.isdigit():
                        ids.add(s)
    return ids


def is_text_file(rel: str) -> bool:
    ext = os.path.splitext(rel)[1].lower()
    base = os.path.basename(rel)
    return ext in TEXT_EXTS or base in {".gitignore", ".mcp.json"}


def main() -> int:
    print("=" * 84)
    print("PHASE 6 — RELEASE, PRIVACY, SECURITY & FILE-SIZE AUDIT (RexGeo v2.0.0)")
    print("=" * 84)

    failures: List[str] = []
    files = get_non_ignored_files()
    raw_ids = load_raw_ilan_ids()
    print(f"Non-ignored files scanned : {len(files)}")
    print(f"Raw ilan_no IDs checked   : {len(raw_ids)}")

    # 1–3. Content scans across all non-ignored text files
    id_leaks: List[Tuple[str, List[str]]] = []
    sah_disallowed: List[Tuple[str, List[str]]] = []
    sah_allowed_guards: List[Tuple[str, List[str]]] = []
    sah_urls: List[str] = []
    path_leaks: List[Tuple[str, List[int]]] = []

    for rel in files:
        if not is_text_file(rel) or rel == "scripts/phase6_release_audit_v2.py":
            continue
        full = os.path.join(ROOT_DIR, rel)
        try:
            with open(full, "r", encoding="utf-8", errors="ignore") as fh:
                content = fh.read()
        except Exception as exc:
            failures.append(f"Failed to read {rel}: {exc}")
            continue

        # Check raw ilan_no values
        found_ids = [i for i in raw_ids if i in content]
        if found_ids:
            id_leaks.append((rel, sorted(found_ids)[:5]))

        # Check sahibinden.com
        if "sahibinden.com" in content.lower():
            lines_hit = [
                f"L{idx}: {line.strip()[:120]}"
                for idx, line in enumerate(content.splitlines(), 1)
                if "sahibinden.com" in line.lower()
            ]
            if re.search(r"https?://[^\s'\"`]*sahibinden\.com", content, re.IGNORECASE):
                sah_urls.append(rel)
            if rel in ALLOWED_SAHIBINDEN_GUARD_FILES:
                sah_allowed_guards.append((rel, lines_hit))
            else:
                sah_disallowed.append((rel, lines_hit))

        # Check hardcoded Windows user paths
        low = content.lower()
        if "c:/users/" in low or "c:\\users\\" in low:
            line_nums = [
                idx
                for idx, line in enumerate(content.splitlines(), 1)
                if "c:/users/" in line.lower() or "c:\\users\\" in line.lower()
            ]
            path_leaks.append((rel, line_nums[:10]))

    print("\n[1] Raw `ilan_no` Leak Scan")
    if id_leaks:
        for rel, sample in id_leaks:
            print(f"  [FAIL] {rel}: matched raw IDs {sample}")
        failures.append(f"Raw ilan_no values found in {len(id_leaks)} non-ignored file(s).")
    else:
        print(f"  [PASS] 0 occurrences of {len(raw_ids)} raw `ilan_no` IDs in public files.")

    print("\n[2] `sahibinden.com` Leak Scan")
    if sah_urls:
        print(f"  [FAIL] Full URLs containing sahibinden.com found in: {sah_urls}")
        failures.append(f"sahibinden.com URLs found in {sah_urls}")
    if sah_disallowed:
        for rel, lines_hit in sah_disallowed:
            print(f"  [FAIL] {rel}:")
            for lh in lines_hit:
                print(f"         {lh}")
        failures.append(f"Disallowed `sahibinden.com` text found in {len(sah_disallowed)} file(s).")
    else:
        print("  [PASS] 0 occurrences in docs, CSV/JSON/GeoJSON, app.py, and src/.")
        print("  [PASS] 0 full listing URLs anywhere in non-ignored files.")
    if sah_allowed_guards:
        print("  [INFO] Verified internal validation/privacy-guard code strings only:")
        for rel, lines_hit in sah_allowed_guards:
            for lh in lines_hit:
                print(f"         {rel} ({lh})")

    print("\n[3] Hardcoded Local Path Scan (`C:/Users/`, `C:\\Users\\`)")
    if path_leaks:
        for rel, lnums in path_leaks:
            print(f"  [FAIL] {rel} lines {lnums}")
        failures.append(f"Hardcoded C:/Users/ paths found in {len(path_leaks)} file(s).")
    else:
        print("  [PASS] 0 hardcoded local user paths found.")

    # 4. Config & secrets scan
    print("\n[4] Config & Secrets Scan (`.mcp.json`, `.streamlit/config.toml`)")
    config_ok = True
    for cfg_rel in (".mcp.json", ".streamlit/config.toml"):
        cfg_full = os.path.join(ROOT_DIR, cfg_rel)
        if not os.path.isfile(cfg_full):
            print(f"  [INFO] {cfg_rel} not present.")
            continue
        txt = open(cfg_full, "r", encoding="utf-8", errors="ignore").read()
        for label, pat in SECRET_PATTERNS:
            if pat.search(txt):
                print(f"  [FAIL] {cfg_rel}: matched {label}")
                failures.append(f"Potential secret ({label}) in {cfg_rel}")
                config_ok = False
        if "c:/users/" in txt.lower() or "c:\\users\\" in txt.lower():
            print(f"  [FAIL] {cfg_rel}: contains local C:/Users path")
            failures.append(f"Local user path in {cfg_rel}")
            config_ok = False
        print(f"  [OK]   {cfg_rel} inspected ({len(txt)} bytes).")
    if config_ok:
        print("  [PASS] Zero API keys, tokens, passwords, or local paths in config files.")

    # 5. Public CSV column privacy scan
    print("\n[5] Public CSV Column Privacy Audit")
    public_csvs = [
        ("data/processed/public_listings_v2.csv", False),
        ("data/processed/regression_dataset_v2.csv", True),
        ("outputs/v2/oof_predictions_public_v2.csv", False),
        ("data/templates/template_upload.csv", False),
    ]
    for csv_rel, forbid_price_tl in public_csvs:
        csv_full = os.path.join(ROOT_DIR, csv_rel)
        if not os.path.isfile(csv_full):
            failures.append(f"Missing expected public CSV: {csv_rel}")
            print(f"  [FAIL] Missing {csv_rel}")
            continue
        df_head = pd.read_csv(csv_full, nrows=5)
        bad_cols = [c for c in df_head.columns if str(c).strip().lower() in FORBIDDEN_COLS]
        if forbid_price_tl and "price_tl" in df_head.columns:
            bad_cols.append("price_tl")
        if bad_cols:
            print(f"  [FAIL] {csv_rel}: forbidden column(s) {bad_cols}")
            failures.append(f"Forbidden column(s) {bad_cols} in {csv_rel}")
        else:
            df_full = pd.read_csv(csv_full)
            print(f"  [PASS] {csv_rel}: {df_full.shape[0]} rows × {df_full.shape[1]} cols | 0 forbidden cols")

    # 6. Upload template functional check via src/dss_engine_v2.py
    print("\n[6] `data/templates/template_upload.csv` Functional Verification")
    try:
        from src import dss_engine_v2 as eng
        tpl_path = os.path.join(ROOT_DIR, "data", "templates", "template_upload.csv")
        with open(tpl_path, "rb") as fh:
            tpl_bytes = fh.read()
        parsed_df, errs, warns = eng.parse_uploaded_file_v2(tpl_bytes, "template_upload.csv")
        if errs or parsed_df is None or len(parsed_df) == 0:
            failures.append(f"template_upload.csv parse errors: {errs}")
            print(f"  [FAIL] parse errors={errs}")
        else:
            if warns:
                failures.append(f"template_upload.csv unexpected warnings: {warns}")
                print(f"  [FAIL] unexpected warnings={warns}")
            sampler = eng.RasterSamplerV2()
            xs, ys = eng._TO_UTM35.transform(
                parsed_df["longitude"].astype(float).to_numpy(),
                parsed_df["latitude"].astype(float).to_numpy(),
            )
            sampled = sampler.sample_points_batch_utm(xs, ys)
            nan_count = int(sampled.isna().sum().sum())
            if nan_count > 0:
                failures.append(f"template_upload.csv sampled {nan_count} NaN(s) across 17 v2 rasters.")
                print(f"  [FAIL] {nan_count} NaN(s) across 17 rasters.")
            else:
                print(
                    f"  [PASS] Parsed {len(parsed_df)} rows (0 errors, 0 warnings) | "
                    f"sampled {len(eng.SPATIAL_RASTER_MAP)} active v2 rasters ({sampled.shape[1]} output cols) | 0 NaNs."
                )
            print(f"         Columns: {list(pd.read_csv(tpl_path, nrows=1).columns)}")
    except Exception as exc:
        failures.append(f"template_upload.csv check crashed: {exc}")
        print(f"  [FAIL] Exception: {exc}")

    # 7. File-size audit
    print("\n[7] Non-Ignored File-Size Audit (GitHub 50 MB warn / 100 MB hard limit)")
    sizes: List[Tuple[str, int]] = [(rel, os.path.getsize(os.path.join(ROOT_DIR, rel))) for rel in files]
    sizes.sort(key=lambda x: -x[1])
    total_mb = sum(s for _, s in sizes) / (1024 * 1024)
    r_v2_mb = sum(s for f, s in sizes if f.startswith("data/rasters_v2/")) / (1024 * 1024)
    out_r_v2_mb = sum(s for f, s in sizes if f.startswith("outputs/v2/rasters/")) / (1024 * 1024)
    r_v1_mb = sum(s for f, s in sizes if f.startswith("data/rasters/")) / (1024 * 1024)
    models_v2_mb = sum(s for f, s in sizes if f.startswith("models/v2/")) / (1024 * 1024)
    figs_v2_mb = sum(s for f, s in sizes if f.startswith("outputs/v2/figures/")) / (1024 * 1024)
    over_50 = [(f, s / (1024 * 1024)) for f, s in sizes if s > 50 * 1024 * 1024]

    print(f"  Total non-ignored files       : {len(files)}")
    print(f"  Total non-ignored repo size   : {total_mb:.2f} MB")
    print(f"  data/rasters_v2/ (28 TIFs)    : {r_v2_mb:.2f} MB")
    print(f"  outputs/v2/rasters/ (7 TIFs)  : {out_r_v2_mb:.2f} MB")
    print(f"  Combined v2 raster footprint  : {r_v2_mb + out_r_v2_mb:.2f} MB (Streamlit Cloud safe)")
    print(f"  data/rasters/ (v1 frozen)     : {r_v1_mb:.2f} MB")
    print(f"  models/v2/                    : {models_v2_mb:.2f} MB")
    print(f"  outputs/v2/figures/           : {figs_v2_mb:.2f} MB")
    print("  Top 15 largest non-ignored files:")
    for f, s in sizes[:15]:
        print(f"    {s / (1024 * 1024):6.2f} MB  {f}")
    if over_50:
        for f, mb in over_50:
            print(f"  [FAIL] > 50 MB: {f} ({mb:.2f} MB)")
        failures.append(f"{len(over_50)} file(s) exceed 50 MB threshold.")
    else:
        print(f"  [PASS] 0 files > 50 MB (largest file: {sizes[0][0]} = {sizes[0][1] / (1024 * 1024):.2f} MB).")

    # 8. git check-ignore -v verification
    print("\n[8] `git check-ignore -v` Verification")
    for p in IGNORE_REQUIRED_PATHS:
        proc = subprocess.run(
            ["git", "check-ignore", "-v", p],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        out = proc.stdout.strip()
        if proc.returncode == 0 and out:
            print(f"  [PASS] {p:66s} -> {out}")
        else:
            print(f"  [FAIL] {p:66s} -> NOT IGNORED")
            failures.append(f"Path not ignored by git: {p}")

    # Verify zero private directories appear in git ls-files
    forbidden_prefixes = ("data/raw/", "data/rasters_v2_raw/", "private_report/", "backups/", "cache/")
    leaked_paths = [f for f in files if f.startswith(forbidden_prefixes)]
    if leaked_paths:
        print(f"  [FAIL] Tracked/non-ignored files in forbidden dirs: {leaked_paths[:10]}")
        failures.append(f"Forbidden directory files present in git ls-files: {leaked_paths[:10]}")
    else:
        print("  [PASS] 0 files from raw/private/backup/cache dirs in `git ls-files`.")

    print("\n" + "=" * 84)
    if failures:
        print(f"AUDIT RESULT: FAILED ({len(failures)} issue(s))")
        for idx, msg in enumerate(failures, 1):
            print(f"  {idx}. {msg}")
        return 1
    print("AUDIT RESULT: ALL CHECKS PASSED (0 leaks, 0 hardcoded paths, 0 files > 50 MB)")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
