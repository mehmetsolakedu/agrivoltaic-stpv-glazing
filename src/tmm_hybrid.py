"""
Vectorized Hybrid Optical Engine:
- Coherent multilayer thin-film stack via 2x2 Redheffer Scattering Matrix (S-matrix)
  with strictly bounded propagation exponentials |exp(i k_z d)| <= 1 (overflow-proof
  for arbitrary absorbing metal thickness).
- Exact per-layer absorption A_m(lambda) via normal Poynting-flux difference across
  layer interfaces, guaranteeing R + T + sum(A_m) == 1 to machine precision (~1e-15).
- Exact incoherent thick glass substrate coupling for both glass-side (bottom) and
  air-side (top) illumination, TE (s) and TM (p) polarizations, 0-85 deg incidence.

Time-harmonic convention: exp(-i omega t), passive media Im(n_tilde) = k >= 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OpticalResult:
    R: np.ndarray            # (N_wl,) total reflectance
    T: np.ndarray            # (N_wl,) total transmittance
    A_glass: np.ndarray      # (N_wl,) glass substrate absorption
    A_layers: np.ndarray     # (M, N_wl) per-thin-layer absorption (ordered glass -> air)


def _kz_branch(n_tilde: np.ndarray, sin_theta_inc: np.ndarray) -> np.ndarray:
    """
    Compute n_tilde * cos(theta_tilde) = sqrt(n_tilde^2 - (n_inc * sin(theta_0))^2)
    on the physical passive branch: Im >= 0, and if Im == 0 then Re >= 0.
    """
    val = np.sqrt(n_tilde * n_tilde - sin_theta_inc * sin_theta_inc + 0j)
    # Enforce Im >= 0; when Im == 0 (or tiny negative due to float roundoff), Re >= 0
    neg_im = val.imag < -1e-15
    tiny_im_neg_re = (np.abs(val.imag) <= 1e-15) & (val.real < 0.0)
    flip = neg_im | tiny_im_neg_re
    return np.where(flip, -val, val)


def _admittance(n_tilde: np.ndarray, ncos: np.ndarray, pol: str) -> np.ndarray:
    """
    Effective Fresnel admittance / impedance for the tangential field variable:
    - TE ('s'): u = E_y, eta = n_tilde * cos(theta_tilde)
    - TM ('p'): u = H_y, zeta = cos(theta_tilde) / n_tilde = (n_tilde*cos) / n_tilde^2
    In both cases: r_{j,k} = (Y_j - Y_k)/(Y_j + Y_k), t_{j,k} = 2 Y_j / (Y_j + Y_k).
    """
    if pol == "s":
        return ncos
    elif pol == "p":
        return ncos / (n_tilde * n_tilde)
    else:
        raise ValueError(f"Unknown polarization: {pol}")


def _poynting_normal(Y: np.ndarray, u_plus: np.ndarray, u_minus: np.ndarray, pol: str) -> np.ndarray:
    """
    Normalized normal Poynting flux S_z (up to a common constant Z_0/2 or 1/(2 Z_0)):
    - TE ('s'): S_z = Re[ (u+ + u-) * (Y * (u+ - u-))^* ]
    - TM ('p'): S_z = Re[ Y * (u+ - u-) * (u+ + u-)^* ]
    Both satisfy S_z > 0 for forward wave in lossless medium, and continuity across interfaces.
    """
    u_tot = u_plus + u_minus
    u_diff = u_plus - u_minus
    if pol == "s":
        return np.real(u_tot * np.conj(Y * u_diff))
    else:
        return np.real((Y * u_diff) * np.conj(u_tot))


def _redheffer_star(
    A11: np.ndarray, A12: np.ndarray, A21: np.ndarray, A22: np.ndarray,
    B11: np.ndarray, B12: np.ndarray, B21: np.ndarray, B22: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Redheffer star product A * B for 2x2 scalar scattering matrices (vectorized over wavelength)."""
    denom = 1.0 - A22 * B11
    C11 = A11 + (A12 * B11 * A21) / denom
    C12 = (A12 * B12) / denom
    C21 = (B21 * A21) / denom
    C22 = B22 + (B21 * A22 * B12) / denom
    return C11, C12, C21, C22


def solve_coherent_smatrix(
    n_all: np.ndarray,
    d_inner_nm: np.ndarray,
    wl_nm: np.ndarray,
    theta_inc_rad: float,
    pol: str,
    n_inc_real: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve coherent multilayer stack with semi-infinite incident medium n_all[0],
    M finite layers n_all[1..M] of thicknesses d_inner_nm[0..M-1], and semi-infinite
    exit medium n_all[M+1].

    Parameters
    ----------
    n_all : (M+2, N_wl) complex array
    d_inner_nm : (M,) float array in nm
    wl_nm : (N_wl,) float array in nm
    theta_inc_rad : incidence angle in ambient air (or incident medium if n_inc_real is None)
    pol : 's' or 'p'
    n_inc_real : real refractive index defining Snell invariant n_inc_real * sin(theta_inc_rad).
                 If None, uses Re(n_all[0]).

    Returns
    -------
    R : (N_wl,) power reflectance into incident medium
    T : (N_wl,) power transmittance into exit medium
    A_layers : (M, N_wl) exact per-layer Poynting absorption
    """
    M = len(d_inner_nm)
    N_wl = len(wl_nm)
    n_ref = np.real(n_all[0]) if n_inc_real is None else n_inc_real
    sin_inv = n_ref * np.sin(theta_inc_rad)

    ncos = _kz_branch(n_all, sin_inv)          # (M+2, N_wl)
    Y = _admittance(n_all, ncos, pol)          # (M+2, N_wl)
    k0 = 2.0 * np.pi / wl_nm                   # (N_wl,) in nm^-1

    # Interface scattering matrices I_j between medium j and j+1 (j = 0..M)
    # Incoming: (u_j^+, u_{j+1}^-), Outgoing: (u_j^-, u_{j+1}^+)
    # I11 = r_{j,j+1}, I12 = t_{j+1,j}, I21 = t_{j,j+1}, I22 = r_{j+1,j} = -r_{j,j+1}
    Yj = Y[:-1]
    Yk = Y[1:]
    denom_y = Yj + Yk
    r_f = (Yj - Yk) / denom_y       # (M+1, N_wl)
    t_f = (2.0 * Yj) / denom_y      # (M+1, N_wl)
    t_b = (2.0 * Yk) / denom_y      # (M+1, N_wl)
    r_b = -r_f                      # (M+1, N_wl)

    # Propagation factors p_m = exp(i * k0 * ncos[m] * d_m), strictly |p_m| <= 1
    p = np.exp(1j * k0[None, :] * ncos[1 : M + 1] * d_inner_nm[:, None])  # (M, N_wl)

    # Prefix S-matrices L[m]: stack from medium 0 up to left interior of layer m (m=1..M),
    # i.e. interfaces 0..m-1 and propagations 1..m-1 (ending just right of interface m-1 -> m).
    L11 = np.empty((M + 1, N_wl), dtype=np.complex128)
    L12 = np.empty((M + 1, N_wl), dtype=np.complex128)
    L21 = np.empty((M + 1, N_wl), dtype=np.complex128)
    L22 = np.empty((M + 1, N_wl), dtype=np.complex128)

    # Start with interface 0 (0 -> 1): this is L[1] (stored at index 0 for m=1)
    c11, c12, c21, c22 = r_f[0], t_b[0], t_f[0], r_b[0]
    L11[0], L12[0], L21[0], L22[0] = c11, c12, c21, c22

    for m in range(1, M + 1):
        # Propagate through layer m (index m-1 in p), then interface m (m -> m+1)
        pm = p[m - 1]
        # Star product with pure propagation P_m: S_P = (0, p_m; p_m, 0)
        # C * P = (C11, C12*p, p*C21, p^2*C22)
        c12p = c12 * pm
        c21p = c21 * pm
        c22p = c22 * pm * pm
        c11, c12, c21, c22 = _redheffer_star(
            c11, c12p, c21p, c22p,
            r_f[m], t_b[m], t_f[m], r_b[m],
        )
        L11[m], L12[m], L21[m], L22[m] = c11, c12, c21, c22

    # Total stack reflection and transmission amplitudes (L[M] is complete stack 0 -> M+1)
    r_tot = L11[M]
    t_tot = L21[M]

    # Suffix reflection r_right_after[m-1]: reflection seen inside layer m at z = d_m
    # looking toward interface m -> m+1 and beyond (m = 1..M).
    r_after = np.empty((M, N_wl), dtype=np.complex128)
    r_cur = r_f[M]  # at z = d_M looking into interface M -> M+1
    r_after[M - 1] = r_cur
    for m in range(M - 1, 0, -1):
        # Propagate backward through layer m+1 (index m in p): reflection at left of m+1 is r_cur * p_{m+1}^2
        r_prop = r_cur * p[m] * p[m]
        # Combine with interface m (m -> m+1): S = I_m * (r_prop)
        r_cur = r_f[m] + (t_b[m] * r_prop * t_f[m]) / (1.0 - r_b[m] * r_prop)
        r_after[m - 1] = r_cur

    # Incident flux in medium 0 (assuming medium 0 is lossless or weakly absorbing:
    # use pure forward wave flux S_inc = Re(Y[0]) for |u_0^+|^2 = 1)
    S_inc = _poynting_normal(Y[0], np.ones(N_wl, dtype=np.complex128), np.zeros(N_wl, dtype=np.complex128), pol)
    S_ref_in = _poynting_normal(Y[0], np.ones(N_wl, dtype=np.complex128), r_tot, pol)
    S_out = _poynting_normal(Y[M + 1], t_tot, np.zeros(N_wl, dtype=np.complex128), pol)

    # Exact total reflectance and transmittance (for weakly absorbing glass incident medium,
    # 1 - S_ref_in/S_inc is exact net power entering stack; when k_0 == 0, S_ref_in/S_inc == 1 - |r_tot|^2)
    R = np.abs(r_tot) ** 2
    # When incident medium has tiny k_0 > 0 (glass), interference between u0+ and u0- at boundary
    # is tiny (~1e-6); exact flux entering layer 1 is S_in_1 / S_inc.
    T = S_out / S_inc

    # Exact per-layer absorption via Poynting flux at left (z=0) and right (z=d_m) interior of layer m
    A_layers = np.empty((M, N_wl), dtype=np.float64)
    for idx in range(M):
        # Layer m = idx + 1:
        # L[idx] maps (0+, m-(0)) -> (0-, m+(0))
        # At z = 0 of layer m: m-(0) = r_after[idx] * p[idx]^2 * m+(0)
        pm = p[idx]
        r_m0 = r_after[idx] * pm * pm
        u_plus_0 = L21[idx] / (1.0 - L22[idx] * r_m0)
        u_minus_0 = r_m0 * u_plus_0

        # At z = d_m of layer m (strictly bounded! NO growing exponential!):
        u_plus_d = u_plus_0 * pm
        u_minus_d = r_after[idx] * u_plus_d

        S_left = _poynting_normal(Y[idx + 1], u_plus_0, u_minus_0, pol)
        S_right = _poynting_normal(Y[idx + 1], u_plus_d, u_minus_d, pol)
        A_layers[idx] = (S_left - S_right) / S_inc

    # For slightly absorbing incident medium (like real soda-lime glass with k ~ 1e-5),
    # ensure exact net-flux reflectance R_flux = 1 - S_ref_in / S_inc = |r|^2 + O(k_0)
    # so R_flux + T + sum(A_layers) == 1 identically.
    R_flux = 1.0 - S_ref_in / S_inc
    return R_flux, T, A_layers


def _single_interface_RT(
    n_a: np.ndarray, n_b: np.ndarray, sin_inv: float, pol: str
) -> tuple[np.ndarray, np.ndarray]:
    """Power reflectance and transmittance across a single planar interface a -> b."""
    ncos_a = _kz_branch(n_a, sin_inv)
    ncos_b = _kz_branch(n_b, sin_inv)
    Ya = _admittance(n_a, ncos_a, pol)
    Yb = _admittance(n_b, ncos_b, pol)
    r = (Ya - Yb) / (Ya + Yb)
    t = (2.0 * Ya) / (Ya + Yb)
    one = np.ones_like(r)
    zero = np.zeros_like(r)
    S_inc = _poynting_normal(Ya, one, zero, pol)
    S_in = _poynting_normal(Ya, one, r, pol)
    S_tr = _poynting_normal(Yb, t, zero, pol)
    R_ab = 1.0 - S_in / S_inc
    T_ab = S_tr / S_inc
    return R_ab, T_ab


def solve_hybrid_stack(
    n_glass: np.ndarray,
    d_glass_nm: float,
    n_layers: np.ndarray,
    d_layers_nm: np.ndarray,
    wl_nm: np.ndarray,
    theta_deg: float = 0.0,
    illumination: str = "glass",
    pol: str = "unpolarized",
) -> OpticalResult:
    """
    Solve hybrid incoherent-glass + coherent-thin-film stack in ambient air (n=1).

    Layer order (fixed physically): Air | Glass (incoherent) | layer_0 | ... | layer_{M-1} | Air.
    - illumination='glass': light enters from Air -> Glass -> thin layers -> Air (superstrate / bottom).
    - illumination='top':   light enters from Air -> layer_{M-1} -> ... -> layer_0 -> Glass -> Air.
    - pol: 's', 'p', or 'unpolarized' (0.5 * (s + p)).
    """
    if pol == "unpolarized":
        if abs(theta_deg) < 1e-12:
            # At normal incidence TE == TM identically; save 2x compute!
            return solve_hybrid_stack(
                n_glass, d_glass_nm, n_layers, d_layers_nm, wl_nm,
                theta_deg=0.0, illumination=illumination, pol="s",
            )
        res_s = solve_hybrid_stack(
            n_glass, d_glass_nm, n_layers, d_layers_nm, wl_nm,
            theta_deg=theta_deg, illumination=illumination, pol="s",
        )
        res_p = solve_hybrid_stack(
            n_glass, d_glass_nm, n_layers, d_layers_nm, wl_nm,
            theta_deg=theta_deg, illumination=illumination, pol="p",
        )
        return OpticalResult(
            R=0.5 * (res_s.R + res_p.R),
            T=0.5 * (res_s.T + res_p.T),
            A_glass=0.5 * (res_s.A_glass + res_p.A_glass),
            A_layers=0.5 * (res_s.A_layers + res_p.A_layers),
        )

    N_wl = len(wl_nm)
    n_air = np.ones(N_wl, dtype=np.complex128)
    theta_rad = np.deg2rad(theta_deg)
    sin_inv = float(np.sin(theta_rad))  # ambient air n_0 = 1.0

    # Single-pass power attenuation inside thick incoherent glass slab
    ncos_g = _kz_branch(n_glass, sin_inv)
    P_g = np.exp(-4.0 * np.pi * np.maximum(ncos_g.imag, 0.0) * d_glass_nm / wl_nm)

    # Air <-> Glass single-interface Fresnel power coefficients
    R_0g, T_0g = _single_interface_RT(n_air, n_glass, sin_inv, pol)
    R_g0, T_g0 = _single_interface_RT(n_glass, n_air, sin_inv, pol)

    # Coherent stack ordered Glass -> layer_0 .. layer_{M-1} -> Air
    n_fwd = np.vstack([n_glass[None, :], n_layers, n_air[None, :]])

    if illumination == "glass":
        R_st, T_st, A_st = solve_coherent_smatrix(
            n_fwd, d_layers_nm, wl_nm, theta_rad, pol=pol, n_inc_real=1.0
        )
        denom = 1.0 - R_g0 * R_st * P_g * P_g
        I_eff = (T_0g * P_g) / denom
        R_tot = R_0g + I_eff * R_st * P_g * T_g0
        T_tot = I_eff * T_st
        A_tot = I_eff[None, :] * A_st
        A_glass = 1.0 - R_tot - T_tot - np.sum(A_tot, axis=0)
        return OpticalResult(R=R_tot, T=T_tot, A_glass=A_glass, A_layers=A_tot)

    elif illumination == "top":
        # Light enters coherent stack from Air -> layer_{M-1} -> ... -> layer_0 -> Glass
        n_rev = np.vstack([n_air[None, :], n_layers[::-1], n_glass[None, :]])
        d_rev = d_layers_nm[::-1]
        R_f, T_f, A_f_rev = solve_coherent_smatrix(
            n_rev, d_rev, wl_nm, theta_rad, pol=pol, n_inc_real=1.0
        )
        A_f = A_f_rev[::-1]  # map back to physical layer_0 .. layer_{M-1} ordering

        # Internal reflections from Glass -> coherent stack -> Air
        R_b, T_b, A_b = solve_coherent_smatrix(
            n_fwd, d_layers_nm, wl_nm, theta_rad, pol=pol, n_inc_real=1.0
        )
        denom = 1.0 - R_b * R_g0 * P_g * P_g
        I_back = (T_f * P_g * P_g * R_g0) / denom
        T_tot = (T_f * P_g * T_g0) / denom
        R_tot = R_f + I_back * T_b
        A_tot = A_f + I_back[None, :] * A_b
        A_glass = 1.0 - R_tot - T_tot - np.sum(A_tot, axis=0)
        return OpticalResult(R=R_tot, T=T_tot, A_glass=A_glass, A_layers=A_tot)

    else:
        raise ValueError(f"Unknown illumination direction: {illumination}")


def compute_field_profile_1d(
    n_all: np.ndarray,
    d_inner_nm: np.ndarray,
    wl_nm_scalar: float,
    dz_nm: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute normal-incidence normalized electric-field intensity |E(z)|^2 and local
    optical dissipation density Q(z) [nm^-1] across the coherent thin-film stack at a
    single wavelength, for diagnostic plotting and independent verification of A_m.
    """
    M = len(d_inner_nm)
    wl_arr = np.array([wl_nm_scalar], dtype=float)
    n_col = n_all[:, None] if n_all.ndim == 1 else n_all
    k0 = 2.0 * np.pi / wl_nm_scalar
    n0 = n_col[0, 0]

    # Reuse S-matrix recursion for normal incidence (pol='s', Y = n)
    Y = n_col[:, 0]
    r_f = (Y[:-1] - Y[1:]) / (Y[:-1] + Y[1:])
    t_f = (2.0 * Y[:-1]) / (Y[:-1] + Y[1:])
    t_b = (2.0 * Y[1:]) / (Y[:-1] + Y[1:])
    r_b = -r_f
    p = np.exp(1j * k0 * Y[1 : M + 1] * d_inner_nm)

    L21 = np.empty(M, dtype=np.complex128)
    L22 = np.empty(M, dtype=np.complex128)
    c11, c12, c21, c22 = r_f[0], t_b[0], t_f[0], r_b[0]
    L21[0], L22[0] = c21, c22
    for m in range(1, M):
        pm = p[m - 1]
        c11, c12, c21, c22 = _redheffer_star(
            c11, c12 * pm, c21 * pm, c22 * pm * pm,
            r_f[m], t_b[m], t_f[m], r_b[m],
        )
        L21[m], L22[m] = c21, c22

    r_after = np.empty(M, dtype=np.complex128)
    r_cur = r_f[M]
    r_after[M - 1] = r_cur
    for m in range(M - 1, 0, -1):
        r_prop = r_cur * p[m] * p[m]
        r_cur = r_f[m] + (t_b[m] * r_prop * t_f[m]) / (1.0 - r_b[m] * r_prop)
        r_after[m - 1] = r_cur

    zs, e2s, qs = [], [], []
    z_offset = 0.0
    for idx in range(M):
        dm = float(d_inner_nm[idx])
        nm = Y[idx + 1]
        pm = p[idx]
        r_m0 = r_after[idx] * pm * pm
        u_plus_0 = L21[idx] / (1.0 - L22[idx] * r_m0)
        u_plus_d = u_plus_0 * pm
        u_minus_d = r_after[idx] * u_plus_d

        n_steps = max(int(round(dm / dz_nm)), 10)
        z_loc = np.linspace(0.0, dm, n_steps + 1)
        # Bounded evaluation from both ends: u+(z) = u+(0)*exp(i k z), u-(z) = u-(d)*exp(i k (d-z))
        e_z = u_plus_0 * np.exp(1j * k0 * nm * z_loc) + u_minus_d * np.exp(1j * k0 * nm * (dm - z_loc))
        e2 = np.abs(e_z) ** 2
        # Local power dissipation per unit length normalized to incident flux:
        # Q(z) = (4*pi*n*k / (lambda * Re(n0))) * |E(z)|^2
        q_z = (4.0 * np.pi * nm.real * nm.imag / (wl_nm_scalar * n0.real)) * e2
        zs.append(z_offset + z_loc)
        e2s.append(e2)
        qs.append(q_z)
        z_offset += dm

    return np.concatenate(zs), np.concatenate(e2s), np.concatenate(qs)
