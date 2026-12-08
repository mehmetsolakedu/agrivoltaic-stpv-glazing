#!/usr/bin/env python3
"""
Step 1: Fetch, parse, checksum, and audit all open optical-constant and
standard reference-spectrum datasets for the agrivoltaic ST-PV project.

All datasets are downloaded verbatim from public open repositories:
- polyanskiy/refractiveindex.info-database (CC0 1.0 Public Domain)
- ASTM G173-03 AM1.5G Reference Solar Spectral Irradiance (SMARTS v2.9.2)
- CIE 1931 2-degree Standard Observer (colour-science/colour, BSD-3-Clause)
- McCree (1972) Tables III & IV Mean Photon Action Spectra (aphalo/photobiologyWavebands, GPL)
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

RI_BASE = "https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/"

OPTICAL_SOURCES: dict[str, dict[str, str]] = {
    # Substrate
    "glass_vogt_5ppm": {
        "rel_path": "glass/misc/soda-lime/nk/Vogt-5ppm.yml",
        "role": "Primary incoherent soda-lime low-iron glass substrate (0.30-1.69 um)",
    },
    "glass_rubin_clear": {
        "rel_path": "glass/misc/soda-lime/nk/Rubin-clear.yml",
        "role": "Sensitivity soda-lime clear glass substrate (0.31-4.60 um)",
    },
    # Bottom TCO
    "ito_minenkov": {
        "rel_path": "other/mixed crystals/In2O3-SnO2/nk/Minenkov-glass.yml",
        "role": "Primary ITO on glass (0.191-1.69 um, Minenkov et al. 2024)",
    },
    "ito_konig": {
        "rel_path": "other/mixed crystals/In2O3-SnO2/nk/Konig.yml",
        "role": "Sensitivity ITO (0.25-1.00 um, Konig et al. 2014)",
    },
    "azo_treharne": {
        "rel_path": "other/doped crystals/Al-ZnO/nk/Treharne.yml",
        "role": "AZO cathode for Wilken (2015) benchmark (0.30-0.90 um)",
    },
    # ETL / inner DMD dielectric (a-Si:H n-side and OPV cathode buffer)
    "zno_stelling": {
        "rel_path": "main/ZnO/nk/Stelling.yml",
        "role": "Primary thin-film ZnO ETL (0.302-1.685 um, Stelling et al. 2017)",
    },
    "zno_aguilar": {
        "rel_path": "main/ZnO/nk/Aguilar.yml",
        "role": "Sensitivity thin-film ZnO (0.30-3.20 um, Aguilar et al. 2019)",
    },
    # Active layers
    "asi_h_franta": {
        "rel_path": "main/Si/nk/Franta.yml",
        "role": "Arch A active layer: PECVD hydrogenated a-Si:H (0.138-26.9 um, Franta et al. 2013)",
    },
    "ptb7_pc71bm_stelling": {
        "rel_path": "other/mixed organic/PTB7-PC71BM/nk/Stelling.yml",
        "role": "Arch B active layer: PTB7:PC71BM (0.302-1.685 um, Stelling et al. 2017)",
    },
    "p3ht_pc61bm_stelling": {
        "rel_path": "other/mixed organic/P3HT-PC61BM/nk/Stelling.yml",
        "role": "Validation benchmark active layer: P3HT:PC61BM (0.247-1.685 um, Stelling et al. 2017)",
    },
    # HTL / inner DMD dielectric (OPV anode buffer)
    "moo3_lajaunie_alpha": {
        "rel_path": "main/MoO3/nk/Lajaunie-alpha.yml",
        "role": "Full-spectrum MoO3 (0.019-24.8 um, Lajaunie et al. 2013; zero NIR extrapolation)",
    },
    "moo3_stelling": {
        "rel_path": "main/MoO3/nk/Stelling.yml",
        "role": "Amorphous thin-film MoO3 for VIS/validation & sensitivity (0.301-0.899 um, Stelling et al. 2017)",
    },
    # Outer DMD capping dielectric
    "tio2_siefke": {
        "rel_path": "main/TiO2/nk/Siefke.yml",
        "role": "Primary outer DMD high-index dielectric TiO2 (0.120-125 um, Siefke et al. 2016)",
    },
    "wo3_kulikova": {
        "rel_path": "main/WO3/nk/Kulikova.yml",
        "role": "Cross-check outer DMD dielectric WO3 (0.300-1.000 um, Kulikova et al. 2020)",
    },
    # Ultrathin metal electrodes
    "ag_yang": {
        "rel_path": "main/Ag/nk/Yang.yml",
        "role": "Primary thin-film Ag (0.270-24.9 um, Yang et al. 2015)",
    },
    "ag_johnson": {
        "rel_path": "main/Ag/nk/Johnson.yml",
        "role": "Sensitivity Ag (0.188-1.94 um, Johnson & Christy 1972)",
    },
    "ag_mcpeak": {
        "rel_path": "main/Ag/nk/McPeak.yml",
        "role": "Sensitivity Ag (0.300-1.70 um, McPeak et al. 2015)",
    },
    "au_johnson": {
        "rel_path": "main/Au/nk/Johnson.yml",
        "role": "Benchmark Au electrode for Wilken (2015) (0.188-1.94 um, Johnson & Christy 1972)",
    },
}

SPECTRUM_SOURCES: dict[str, dict[str, str]] = {
    "astm_g173_am15g.csv": {
        "url": "https://raw.githubusercontent.com/frssp/atlc/master/ASTMG173.csv",
        "role": "ASTM G173-03 AM1.5G Reference Solar Spectral Irradiance (280-4000 nm)",
    },
    "mccree_1972_tables_iii_iv.txt": {
        "url": "https://raw.githubusercontent.com/aphalo/photobiologyWavebands/master/data-raw/McCree1972a/tables_IV_III_photon_action_spectra.txt",
        "role": "McCree (1972) Tables IV (field mean) and III (chamber mean) relative photon action spectra",
    },
    "mccree_1972_lettuce.txt": {
        "url": "https://raw.githubusercontent.com/aphalo/photobiologyPlants/master/data-raw/A_McCree_1972a_Lettuce.txt",
        "role": "McCree (1972) Table III species 12 (Lactuca sativa / Lettuce) action spectrum",
    },
    "colour_cmfs.py": {
        "url": "https://raw.githubusercontent.com/colour-science/colour/develop/colour/colorimetry/datasets/cmfs.py",
        "role": "CIE 1931 2-Degree Standard Observer color matching functions (x_bar, y_bar=V(lambda), z_bar)",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_url(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "agrivoltaic-stpv-research/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


def parse_ri_yaml(yml_text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Parse a RefractiveIndex.INFO YAML file (tabulated nk, tabulated n + k, or formula 5 + tabulated k)."""
    doc = yaml.safe_load(yml_text)
    data_blocks = doc.get("DATA", [])
    wl_n = n_vals = wl_k = k_vals = None
    formula_n_block = None

    for blk in data_blocks:
        btype = blk.get("type", "").strip().lower()
        if btype == "tabulated nk":
            rows = [list(map(float, line.split())) for line in blk["data"].strip().splitlines() if line.strip()]
            arr = np.asarray(rows, dtype=float)
            wl_n = arr[:, 0] * 1000.0  # um -> nm
            n_vals = arr[:, 1]
            wl_k = wl_n.copy()
            k_vals = arr[:, 2]
        elif btype == "tabulated n":
            rows = [list(map(float, line.split())) for line in blk["data"].strip().splitlines() if line.strip()]
            arr = np.asarray(rows, dtype=float)
            wl_n = arr[:, 0] * 1000.0
            n_vals = arr[:, 1]
        elif btype == "tabulated k":
            rows = [list(map(float, line.split())) for line in blk["data"].strip().splitlines() if line.strip()]
            arr = np.asarray(rows, dtype=float)
            wl_k = arr[:, 0] * 1000.0
            k_vals = arr[:, 1]
        elif btype == "formula 5":
            formula_n_block = blk

    if wl_n is None and formula_n_block is not None and wl_k is not None:
        # Cauchy formula 5: n(lam_um) = C1 + C2*lam^C3 + C4*lam^C5 + ...
        coeffs = list(map(float, formula_n_block["coefficients"].split()))
        lam_um = wl_k / 1000.0
        n_calc = np.full_like(lam_um, coeffs[0], dtype=float)
        for i in range(1, len(coeffs), 2):
            n_calc = n_calc + coeffs[i] * (lam_um ** coeffs[i + 1])
        wl_n = wl_k.copy()
        n_vals = n_calc

    if wl_n is None or n_vals is None:
        raise ValueError("Failed to parse n(lambda) from YAML.")
    if wl_k is None or k_vals is None:
        wl_k = wl_n.copy()
        k_vals = np.zeros_like(n_vals)

    # Sort and unify onto wl_n grid if different
    idx_n = np.argsort(wl_n)
    wl_n, n_vals = wl_n[idx_n], n_vals[idx_n]
    idx_k = np.argsort(wl_k)
    wl_k, k_vals = wl_k[idx_k], k_vals[idx_k]

    if not np.array_equal(wl_n, wl_k):
        lo = max(wl_n[0], wl_k[0])
        hi = min(wl_n[-1], wl_k[-1])
        mask = (wl_n >= lo) & (wl_n <= hi)
        wl_out = wl_n[mask]
        n_out = n_vals[mask]
        k_out = np.interp(wl_out, wl_k, k_vals)
    else:
        wl_out, n_out, k_out = wl_n, n_vals, k_vals

    meta = {
        "references": str(doc.get("REFERENCES", "")).strip(),
        "comments": str(doc.get("COMMENTS", "")).strip(),
        "n_rows": int(len(wl_out)),
        "wl_min_nm": float(wl_out[0]),
        "wl_max_nm": float(wl_out[-1]),
        "n_min": float(np.min(n_out)),
        "n_max": float(np.max(n_out)),
        "k_min": float(np.min(k_out)),
        "k_max": float(np.max(k_out)),
        "has_nan_or_inf": bool(not (np.all(np.isfinite(wl_out)) and np.all(np.isfinite(n_out)) and np.all(np.isfinite(k_out)))),
    }
    return wl_out, n_out, k_out, meta


def extract_cie1931_2deg(cmfs_py_text: str) -> pd.DataFrame:
    """Extract CIE 1931 2 Degree Standard Observer table from colour-science cmfs.py."""
    marker = '"CIE 1931 2 Degree Standard Observer": {'
    start = cmfs_py_text.find(marker)
    if start == -1:
        raise ValueError("Could not find CIE 1931 2 Degree Standard Observer in cmfs.py")
    brace_start = cmfs_py_text.index("{", start)
    depth = 0
    end = brace_start
    for i in range(brace_start, len(cmfs_py_text)):
        ch = cmfs_py_text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    dict_src = cmfs_py_text[brace_start:end]
    parsed = ast.literal_eval(dict_src)
    rows = []
    for wl in sorted(parsed.keys()):
        x, y, z = parsed[wl]
        rows.append((float(wl), float(x), float(y), float(z)))
    return pd.DataFrame(rows, columns=["wavelength_nm", "x_bar", "y_bar", "z_bar"])


def main() -> None:
    manifest: dict[str, Any] = {"optical_constants": {}, "reference_spectra": {}, "audit_summary": {}}

    print("=== 1. Fetching and auditing CC0 RefractiveIndex.INFO optical constants ===")
    for key, info in OPTICAL_SOURCES.items():
        rel_path = info["rel_path"]
        url = RI_BASE + urllib.parse.quote(rel_path)
        raw_bytes = fetch_url(url)
        raw_file = RAW_DIR / f"{key}.yml"
        raw_file.write_bytes(raw_bytes)

        wl, n, k, meta = parse_ri_yaml(raw_bytes.decode("utf-8"))
        assert not meta["has_nan_or_inf"], f"NaN/Inf in {key}"
        assert meta["n_min"] > 0.0, f"Non-positive n in {key}: {meta['n_min']}"
        assert meta["k_min"] >= 0.0, f"Negative k in {key}: {meta['k_min']}"

        df = pd.DataFrame({"wavelength_nm": wl, "n": n, "k": k})
        proc_file = PROC_DIR / f"nk_{key}.csv"
        df.to_csv(proc_file, index=False)

        manifest["optical_constants"][key] = {
            "url": url,
            "role": info["role"],
            "raw_file": str(raw_file.relative_to(ROOT)),
            "processed_file": str(proc_file.relative_to(ROOT)),
            "sha256_raw": sha256_bytes(raw_bytes),
            **meta,
        }
        print(
            f"  [OK] {key:22s} | rows={meta['n_rows']:4d} | "
            f"wl=[{meta['wl_min_nm']:6.1f}, {meta['wl_max_nm']:8.1f}] nm | "
            f"n=[{meta['n_min']:.3f}, {meta['n_max']:.3f}] | "
            f"k=[{meta['k_min']:.4f}, {meta['k_max']:.3f}]"
        )

    print("\n=== 2. Fetching and auditing reference solar, human-eye, and plant spectra ===")
    for fname, info in SPECTRUM_SOURCES.items():
        raw_bytes = fetch_url(info["url"])
        raw_file = RAW_DIR / fname
        raw_file.write_bytes(raw_bytes)
        manifest["reference_spectra"][fname] = {
            "url": info["url"],
            "role": info["role"],
            "raw_file": str(raw_file.relative_to(ROOT)),
            "sha256_raw": sha256_bytes(raw_bytes),
        }
        print(f"  [OK] {fname:32s} | bytes={len(raw_bytes):7d} | sha256={sha256_bytes(raw_bytes)[:12]}")

    # Process ASTM G173-03 AM1.5G
    am15_raw = pd.read_csv(RAW_DIR / "astm_g173_am15g.csv", skiprows=1)
    am15_raw.columns = ["wavelength_nm", "etr_W_m2_nm", "global_tilt_W_m2_nm", "direct_W_m2_nm"]
    am15_raw.to_csv(PROC_DIR / "astm_g173_am15g.csv", index=False)
    total_irr = float(np.trapezoid(am15_raw["global_tilt_W_m2_nm"], am15_raw["wavelength_nm"]))
    irr_305_1600 = float(
        np.trapezoid(
            am15_raw.loc[(am15_raw["wavelength_nm"] >= 305) & (am15_raw["wavelength_nm"] <= 1600), "global_tilt_W_m2_nm"],
            am15_raw.loc[(am15_raw["wavelength_nm"] >= 305) & (am15_raw["wavelength_nm"] <= 1600), "wavelength_nm"],
        )
    )
    assert 999.0 <= total_irr <= 1001.5, f"Unexpected AM1.5G total irradiance: {total_irr}"
    print(f"  [AUDIT] ASTM G173 AM1.5G total (280-4000 nm) = {total_irr:.2f} W/m^2 | (305-1600 nm) = {irr_305_1600:.2f} W/m^2")

    # Process CIE 1931 2-deg Standard Observer
    cie_df = extract_cie1931_2deg((RAW_DIR / "colour_cmfs.py").read_text(encoding="utf-8"))
    cie_df.to_csv(PROC_DIR / "cie_1931_2deg.csv", index=False)
    v_555 = float(cie_df.loc[cie_df["wavelength_nm"] == 555.0, "y_bar"].iloc[0])
    v_380 = float(cie_df.loc[cie_df["wavelength_nm"] == 380.0, "y_bar"].iloc[0])
    assert abs(v_555 - 1.0) < 1e-6, f"CIE V(555) mismatch: {v_555}"
    assert abs(v_380 - 0.000039) < 1e-6, f"CIE V(380) mismatch (not 2-deg!): {v_380}"
    print(f"  [AUDIT] CIE 1931 2-deg rows={len(cie_df)} [{cie_df['wavelength_nm'].min():.0f}-{cie_df['wavelength_nm'].max():.0f} nm], V(555)={v_555:.6f}, V(380)={v_380:.6f}")

    # Process McCree 1972 Tables IV (field) and III (chamber) + Lettuce
    mc_lines = [
        l.strip()
        for l in (RAW_DIR / "mccree_1972_tables_iii_iv.txt").read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.startswith("#")
    ]
    mc_rows = [list(map(float, l.split())) for l in mc_lines[1:]]
    mc_df = pd.DataFrame(mc_rows, columns=["wavelength_nm", "mccree_field_mean", "mccree_chamber_mean"])
    mc_df.to_csv(PROC_DIR / "mccree_1972_mean.csv", index=False)

    let_lines = [
        l.strip()
        for l in (RAW_DIR / "mccree_1972_lettuce.txt").read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.startswith("#")
    ]
    let_rows = [list(map(float, l.split())) for l in let_lines[1:]]
    let_df = pd.DataFrame(let_rows, columns=["wavelength_nm", "mccree_lettuce"])
    let_df.to_csv(PROC_DIR / "mccree_1972_lettuce.csv", index=False)
    print(f"  [AUDIT] McCree (1972) field mean rows={len(mc_df)} [{mc_df['wavelength_nm'].min():.0f}-{mc_df['wavelength_nm'].max():.0f} nm], peak={mc_df['mccree_field_mean'].max():.2f} at {mc_df.loc[mc_df['mccree_field_mean'].idxmax(), 'wavelength_nm']:.0f} nm")

    # Verify zero-extrapolation common wavelength span for primary full-spectrum stacks
    primary_arch_a = ["glass_vogt_5ppm", "ito_minenkov", "asi_h_franta", "zno_stelling", "ag_yang", "tio2_siefke"]
    primary_arch_b = ["glass_vogt_5ppm", "ito_minenkov", "zno_stelling", "ptb7_pc71bm_stelling", "moo3_lajaunie_alpha", "ag_yang", "tio2_siefke"]
    for label, keys in [("Arch_A_aSiH", primary_arch_a), ("Arch_B_PTB7", primary_arch_b)]:
        lo = max(manifest["optical_constants"][k]["wl_min_nm"] for k in keys)
        hi = min(manifest["optical_constants"][k]["wl_max_nm"] for k in keys)
        assert lo <= 305.0 and hi >= 1600.0, f"{label} common span [{lo}, {hi}] does not cover [305, 1600] nm!"
        manifest["audit_summary"][label] = {"common_wl_min_nm": lo, "common_wl_max_nm": hi, "layers": keys}
        print(f"  [AUDIT] {label} zero-extrapolation common span: [{lo:.2f}, {hi:.2f}] nm -> covers [305, 1600] nm cleanly!")

    manifest["audit_summary"]["am15g_total_W_m2"] = total_irr
    manifest["audit_summary"]["am15g_305_1600_W_m2"] = irr_305_1600
    manifest["audit_summary"]["cie_1931_2deg_v555"] = v_555

    manifest_path = ROOT / "data" / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
