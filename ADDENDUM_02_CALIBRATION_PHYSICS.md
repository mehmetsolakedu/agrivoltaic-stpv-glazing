# Addendum 02 — Calibration Physics Audit (Ultrathin Ag Percolation & Planar a-Si:H Anchor)
**Date:** 2026-12-07  
**Parent Spec:** `RESEARCH_SPEC.md` (untouched)  
**Trigger:** Calibration audit (`scripts/03_calibrate_and_validate.py`)

## Findings Audited & Corrected Before Optimization
1. **Ultrathin Ag percolation pole (`d_p = 4.5 nm -> 3.0 nm`, `d_scale = 5.5 -> 8.2 nm`):**
   - In the initial `R_sh(d_Ag)` parameterization, placing the percolation asymptote at `d_p = 4.5 nm` produced an unphysical singularity (`~1500 Ω/□`) at `d_Ag = 5 nm` on the out-of-sample `Cokduygulular (2024)` `AVT_max` stack (`MoO3 10 nm / Ag 5 nm`), collapsing simulated FF whereas the measured cell retained `FF = 69.1%`.
   - Re-anchoring the wetting-layer percolation parameters (`d_p = 3.0 nm`, `d_scale = 8.2 nm`) directly to experimental `MoO3`-nucleated ultrathin Ag films (Shi et al., 2018, *Nanomaterials* 8, 473: `~20 Ω/□` at `9 nm`, `~36 Ω/□` at `7 nm`, `~11 Ω/□` at `12 nm`, `~6.4 Ω/□` at `15 nm`) preserves realistic lateral series-resistance coupling across `[7, 18] nm` without an unphysical pole at `5 nm`.
2. **Planar `a-Si:H` `Voc` integrity and front `p`-layer optical equivalent (`10 nm -> 5 nm`):**
   - Unconstrained fitting of flat-planar TMM against Cho et al. (2019)'s *textured* TCO bifacial cells pushed simulated `a-Si:H` `Voc` to an unphysical `1.00–1.01 V` to compensate for `~4.8 mA/cm²` flat-interface reflection and `1.83 mA/cm²` parasitic loss in a `10 nm` `i-a-Si:H` proxy dead layer.
   - To maintain strict physical honesty, `Arch A` diode parameters are anchored to physically realistic single-junction PECVD `a-Si:H` (`Voc ≈ 0.88 V`, `FF ≈ 0.69–0.71`, `L_c = 1500 nm`, `eta_0 = 0.92`), the wide-bandgap `p-a-SiC:H` window loss is modeled via a `5 nm` optical-equivalent dead layer (`~1.0 mA/cm²`, with `0/5/10 nm` sensitivity audited in Study 5), and the residual planar-vs-textured optical gap (`~1.2–1.5 pp` PCE below Cho 2019's hazy TCO devices) is reported transparently as a conservative planar bound.
