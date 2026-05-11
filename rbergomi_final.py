"""
╔══════════════════════════════════════════════════════════════════╗
║          rBergomi  ×  SPY Market Data  —  Full Pipeline          ║
║          Bayer, Friz & Gatheral (2016)                           ║
╠══════════════════════════════════════════════════════════════════╣
║  STAGE 1  — Model maths & parameters                            ║
║  STAGE 2  — Covariance matrix + Cholesky                        ║
║  STAGE 3  — Joint (W̃, Z) path simulation                       ║
║  STAGE 4  — Variance & stock price paths                        ║
║  STAGE 5  — Implied vol engine (BS inversion)                   ║
║  STAGE 6  — Live SPY market data  (yfinance)                    ║
║  STAGE 7  — Market implied vols  (bid / ask / mid)              ║
║  STAGE 8  — ATM skew & vol term structure  (Fig 6 & 7 style)    ║
║  STAGE 9  — rBergomi smile vs SPY market  (one expiry)          ║
╚══════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.interpolate import UnivariateSpline
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from functools import lru_cache
import warnings, time
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════
#  STAGE 1  —  MODEL PARAMETERS
# ══════════════════════════════════════════════════════════════════
#
#  The rBergomi model:
#
#    S_t = S_0 · ε( ∫₀ᵗ √v_u dZ_u )
#
#    v_u = ξ₀(u) · exp( η·W̃_u  − ½η²·u^{2H} )
#
#  where W̃ is the Volterra process:
#    W̃_u = √(2H) ∫₀ᵘ (u−s)^{H−½} dW_s
#
#  Key properties:
#    Var[W̃_u] = u^{2H}
#    E[W̃_v W̃_u] = min(u,v)^{2H} · G(max/min)
#
#  SPX calibrated values (February 4, 2010 in the paper):
H   = 0.075     # roughness  (H → 0  =  rougher)
eta = 2.5     # vol-of-vol
rho = -0.95      # spot–vol correlation
xi0 = 0.015      # flat forward variance  → σ₀ ≈ 20%
r   = 0.04      # risk-free rate (for discounting)

gamma = 0.5 - H                           # γ = ½ − H
D_H   = np.sqrt(2.0 * H) / (H + 0.5)     # D_H = √(2H)/(H+½)

print("═" * 65)
print("  rBergomi Pipeline  |  Bayer, Friz, Gatheral (2016)")
print(f"  H={H}  η={eta}  ρ={rho}  ξ₀={xi0}  r={r}")
print(f"  γ={gamma:.4f}   D_H={D_H:.4f}")
print("═" * 65)


# ══════════════════════════════════════════════════════════════════
#  STAGE 2  —  COVARIANCE BUILDING BLOCKS
# ══════════════════════════════════════════════════════════════════
#
#  Three blocks needed for the joint (W̃, Z) covariance:
#
#  (a) Var-Var:  Cov(W̃_v, W̃_u) = min(u,v)^{2H} · G(max/min)
#
#       G(x) = 2H ∫₀¹ (1−s)^{−γ}(x−s)^{−γ} ds,   x ≥ 1
#
#  (b) Var-BM:   Cov(W̃_v, Z_u) = ρ·D_H·{ v^{H+½} − max(v−u,0)^{H+½} }
#
#  (c) BM-BM:    Cov(Z_u, Z_v) = min(u, v)

@lru_cache(maxsize=500_000)
def G_kernel(x: float) -> float:
    """
    G(x) = 2H ∫₀¹ (1−s)^{−γ}(x−s)^{−γ} ds
    Cached because the same ratios repeat across time grid.
    """
    val, _ = quad(
        lambda s: (1.0 - s) ** (-gamma) * (x - s) ** (-gamma),
        0.0, 1.0,
        limit=600, epsabs=1e-12, epsrel=1e-12
    )
    return 2.0 * H * val


def build_covariance_matrix(times: np.ndarray) -> np.ndarray:
    """
    Build the (2m × 2m) joint covariance Σ for:
        [ W̃_{t₁}, …, W̃_{tₘ},  Z_{t₁}, …, Z_{tₘ} ]

    Block layout:
        Σ = | C_WW   C_WZ |
            | C_ZW   C_ZZ |
    """
    m  = len(times)
    C  = np.zeros((2 * m, 2 * m))
    ti = times[:, None]   # (m,1)
    tj = times[None, :]   # (1,m)

    # ── Block (c): BM–BM ─────────────────────────────────────
    C[m:, m:] = np.minimum(ti, tj)

    # ── Block (b): W̃–Z cross-covariance ─────────────────────
    cross = rho * D_H * (
        ti ** (H + 0.5) - np.maximum(ti - tj, 0.0) ** (H + 0.5)
    )
    C[:m, m:] = cross
    C[m:, :m] = cross.T

    # ── Block (a): W̃–W̃  (requires G kernel) ─────────────────
    u_mat   = np.minimum(ti, tj)                        # min(tᵢ, tⱼ)
    v_mat   = np.maximum(ti, tj)                        # max(tᵢ, tⱼ)
    ratio   = np.round(v_mat / u_mat, 10)               # x = v/u ≥ 1

    # Warm the LRU cache for all unique ratios
    unique_x = np.unique(ratio)
    print(f"  Pre-computing G kernel for {len(unique_x)} unique ratios …", end="", flush=True)
    t0 = time.time()
    for x in unique_x:
        G_kernel(x)
    print(f" {time.time()-t0:.1f}s")

    G_mat = np.vectorize(lambda x: G_kernel(round(x, 10)))(ratio)
    C[:m, :m] = u_mat ** (2.0 * H) * G_mat

    # Small regularisation to ensure positive definiteness
    C += 1e-8 * np.eye(2 * m)
    return C


# ══════════════════════════════════════════════════════════════════
#  STAGE 3  —  JOINT PATH SIMULATION  (Cholesky)
# ══════════════════════════════════════════════════════════════════
#
#  Algorithm (§4 of the paper):
#    1.  Build Σ  (Stage 2)
#    2.  Cholesky: Σ = L Lᵀ
#    3.  Draw Z ~ N(0, I_{2m})  for each path
#    4.  X = L Z  →  correlated Gaussian with covariance Σ
#    5.  Split X into W̃ and Z marginals

def simulate_joint_paths(
    times:   np.ndarray,
    n_paths: int,
    seed:    int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns
    -------
    W_tilde : (m, n_paths)   Volterra process values
    dZ      : (m, n_paths)   BM increments  ΔZᵢ = Zᵢ − Zᵢ₋₁
    L       : (2m, 2m)       Cholesky factor (for inspection)
    """
    print("\n[Stage 3] Building covariance matrix …")
    C = build_covariance_matrix(times)

    print("  Cholesky decomposition …", end="", flush=True)
    t0 = time.time()
    L  = np.linalg.cholesky(C)
    print(f" {time.time()-t0:.2f}s")

    m = len(times)
    print(f"  Simulating {n_paths:,} paths …", end="", flush=True)
    t0 = time.time()
    np.random.seed(seed)
    X = L @ np.random.standard_normal((2 * m, n_paths))   # (2m, n_paths)
    print(f" {time.time()-t0:.2f}s")

    W_tilde = X[:m, :]    # Volterra  (m, n_paths)
    Z_bm    = X[m:, :]    # BM values (m, n_paths)

    # Convert BM levels → increments  (ΔZᵢ = Zᵢ − Zᵢ₋₁,  Z₀ = 0)
    dZ = np.diff(Z_bm, axis=0, prepend=np.zeros((1, n_paths)))

    return W_tilde, dZ, L


# ══════════════════════════════════════════════════════════════════
#  STAGE 4  —  VARIANCE PROCESS  &  STOCK PRICE PATHS
# ══════════════════════════════════════════════════════════════════
#
#  Variance:  v_u = ξ₀ · exp( η·W̃_u − ½η²·u^{2H} )
#
#  ── LEFT-ENDPOINT EULER  (critical for martingale property) ───
#  Right-endpoint uses v_{tᵢ} and ΔZᵢ.  But:
#    Cov(W̃_{tᵢ}, ΔZᵢ) = ρ·D_H·dt^{H+½}  ≠  0
#  This injects a spurious drift  ∝ η·ρ·D_H  each step.
#  For η=1.9, ρ=−0.9 the cumulative error is catastrophic.
#
#  Left-endpoint uses v_{tᵢ₋₁} and ΔZᵢ:
#    Cov(W̃_{tᵢ₋₁}, ΔZᵢ) = 0  →  E[S_T] ≈ 1  ✓

# Updated Stage 4 function signature
def build_variance_paths(
    W_tilde: np.ndarray,
    times:   np.ndarray,
  
) -> np.ndarray:
    tc = times[:, None]
    return xi0 * np.exp(
        eta * W_tilde - 0.5 * eta**2 * tc ** (2.0 * H)
    )





def build_stock_paths(
    dZ:  np.ndarray,
    V:   np.ndarray,
    times: np.ndarray,
    S0:  float = 1.0
) -> np.ndarray:
    """
    log(Sₜ/S₀) = Σ [ √v_{tᵢ₋₁} ΔZᵢ − ½ v_{tᵢ₋₁} dt ]
                         ↑ LEFT endpoint

    Returns  S : (m, n_paths)
    """
    m  = V.shape[0]
    dt = np.diff(times, prepend=0.0)[:, None]       # (m,1)

    # Left-endpoint: prepend v₀ = ξ₀, drop last row of V
    V_left = np.vstack([xi0 * np.ones((1, V.shape[1])), V[:-1]])

    inc   = np.sqrt(np.maximum(V_left, 0.0)) * dZ - 0.5 * V_left * dt
    log_S = np.cumsum(inc, axis=0)
    return S0 * np.exp(log_S)                        # (m, n_paths)


# ══════════════════════════════════════════════════════════════════
#  STAGE 5  —  IMPLIED VOLATILITY ENGINE
# ══════════════════════════════════════════════════════════════════

def bs_call(F: float, K: float, T: float, sigma: float) -> float:
    """Undiscounted Black-Scholes call price (r=0, F = S·e^{rT})."""
    if sigma < 1e-10 or T < 1e-10:
        return max(F - K, 0.0)
    sqT = np.sqrt(T)
    d1  = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * sqT)
    d2  = d1 - sigma * sqT
    return F * norm.cdf(d1) - K * norm.cdf(d2)


def implied_vol(
    price: float,
    F: float,
    K: float,
    T: float,
    lo: float = 1e-6,
    hi: float = 10.0
) -> float:
    """Implied vol via Brent's method on BS call (forward measure)."""
    intrinsic = max(F - K, 0.0)
    if price <= intrinsic + 1e-12 or price >= F - 1e-12:
        return np.nan
    try:
        return brentq(
            lambda s: bs_call(F, K, T, s) - price,
            lo, hi, xtol=1e-8, maxiter=300
        )
    except Exception:
        return np.nan


def compute_smile(
    S_mat:  np.ndarray,   # (m, n_paths) full paths
    times:  np.ndarray,   # (m,)
    F_emp:  np.ndarray,   # (m,) empirical forwards for bias correction
    log_strikes: np.ndarray = np.linspace(-0.5, 0.1, 25)
) -> dict:
    """
    Compute the implied vol smile at every maturity in `times`.
    Uses empirical forward F_emp[i] as the ATM point (removes small MC bias).
    """
    m     = len(times)
    n_k   = len(log_strikes)
    iv_grid = np.full((m, n_k), np.nan)

    for i in range(m):
        T_i  = times[i]
        S_T  = S_mat[i]
        F_i  = F_emp[i]

        for j, lk in enumerate(log_strikes):
            K     = F_i * np.exp(lk)
            price = np.mean(np.maximum(S_T - K, 0.0))
            iv_grid[i, j] = implied_vol(price, F_i, K, T_i)

    return {
        "log_strikes": log_strikes,
        "iv_grid":     iv_grid,   # (m, n_k)
        "times":       times,
    }


# ══════════════════════════════════════════════════════════════════
#  STAGE 6  —  LIVE SPY MARKET DATA
# ══════════════════════════════════════════════════════════════════

def fetch_spy_data(min_days: int = 3) -> dict:
    """
    Pull live SPY option chain.
    Skips 0DTE / near-expiry (< min_days) because those have essentially
    zero bid/ask across most strikes, making IV computation impossible.
    Picks the first expiry with T >= min_days calendar days out.
    """
    print("\n[Stage 6] Fetching SPY market data …")
    try:
        import yfinance as yf
        from datetime import datetime, date

        spy      = yf.Ticker("SPY")
        S0_mkt   = spy.history(period="1d")["Close"].iloc[-1]
        expiries = spy.options

        # Find first expiry at least min_days out
        today   = date.today()
        expiry  = None
        T_mkt   = None
        for exp in expiries:
            exp_dt = datetime.strptime(exp, "%Y-%m-%d").date()
            days   = (exp_dt - today).days
            if days >= min_days:
                expiry = exp
                T_mkt  = days / 365.0
                break

        if expiry is None:
            # All expiries are within min_days — just take the furthest one
            expiry = expiries[-1]
            T_mkt  = (datetime.strptime(expiry, "%Y-%m-%d").date() - today).days / 365.0

        opt   = spy.option_chain(expiry)
        calls = opt.calls

        print(f"  SPY spot:  ${S0_mkt:.2f}")
        print(f"  Expiry:    {expiry}  (T = {T_mkt:.4f} yr  /  {T_mkt*365:.0f} days)")
        print(f"  Strikes:   {len(calls)} calls,  {len(opt.puts)} puts")
        print(f"  [skipped expiries with T < {min_days} days to avoid 0DTE IV failure]")

        return {
            "S0":       S0_mkt,
            "calls":    calls,
            "puts":     opt.puts,
            "expiry":   expiry,
            "T":        T_mkt,
            "available": True,
        }
    except Exception as e:
        print(f"  ⚠  yfinance failed: {e}")
        print("  → Using synthetic market data instead")
        return {"available": False}


# ══════════════════════════════════════════════════════════════════
#  STAGE 7  —  MARKET IMPLIED VOLS
# ══════════════════════════════════════════════════════════════════

def compute_market_ivols(mkt: dict) -> dict:
    if not mkt["available"]: return _synthetic_market_ivols(mkt)

    S0 = mkt["S0"]
    T = mkt["T"]
    F_mkt = S0 * np.exp(r * T)
    df_factor = np.exp(r * T)

    calls = mkt["calls"]
    puts  = mkt["puts"]

    otm_calls = calls[calls['strike'] >= S0].copy()
    otm_puts  = puts[puts['strike']  <  S0].copy()

    def get_ivs(df, is_call=True):
        iv_b, iv_a, iv_m = [], [], []
        for _, row in df.iterrows():
            K   = row['strike']
            bid = float(row['bid'])
            ask = float(row['ask'])
            mid = 0.5 * (bid + ask)
            if is_call:
                b_iv = implied_vol(bid * df_factor, F_mkt, K, T) if bid > 0 else np.nan
                a_iv = implied_vol(ask * df_factor, F_mkt, K, T) if ask > 0 else np.nan
                m_iv = implied_vol(mid * df_factor, F_mkt, K, T) if mid > 0 else np.nan
            else:
                # Put → call via put-call parity in forward space: C = P + F - K
                b_iv = implied_vol(bid * df_factor + F_mkt - K, F_mkt, K, T) if (bid * df_factor + F_mkt - K) > 0 else np.nan
                a_iv = implied_vol(ask * df_factor + F_mkt - K, F_mkt, K, T) if (ask * df_factor + F_mkt - K) > 0 else np.nan
                m_iv = implied_vol(mid * df_factor + F_mkt - K, F_mkt, K, T) if (mid * df_factor + F_mkt - K) > 0 else np.nan
            iv_b.append(b_iv); iv_a.append(a_iv); iv_m.append(m_iv)
        return np.array(iv_b), np.array(iv_a), np.array(iv_m)

    cb_iv, ca_iv, cm_iv = get_ivs(otm_calls, is_call=True)
    pb_iv, pa_iv, pm_iv = get_ivs(otm_puts,  is_call=False)

    logK   = np.concatenate([np.log(otm_puts['strike'] / F_mkt),
                              np.log(otm_calls['strike'] / F_mkt)])
    bid_iv = np.concatenate([pb_iv, cb_iv])
    ask_iv = np.concatenate([pa_iv, ca_iv])
    mid_iv = np.concatenate([pm_iv, cm_iv])   # computed directly from mid-price

    # For bid/ask display: fall back to ± half-spread around mid when bid=0
    spread_fallback = 0.005   # 0.5 vol-point fallback half-spread
    bid_iv_plot = np.where(np.isfinite(bid_iv), bid_iv,
                           np.where(np.isfinite(mid_iv), mid_iv - spread_fallback, np.nan))
    ask_iv_plot = np.where(np.isfinite(ask_iv), ask_iv,
                           np.where(np.isfinite(mid_iv), mid_iv + spread_fallback, np.nan))

    # Loose mask: only require mid_iv to be valid
    mask = np.isfinite(mid_iv) & (mid_iv > 0.005) & (logK > -0.4) & (logK < 0.2)
    idx  = np.argsort(logK[mask])

    print(f"  Market IVs: {mask.sum()} strikes after filtering  "
          f"(bid finite: {np.isfinite(bid_iv[mask]).sum()}, "
          f"ask finite: {np.isfinite(ask_iv[mask]).sum()})")

    return {
        "logK":   logK[mask][idx],
        "bid_iv": bid_iv_plot[mask][idx],
        "ask_iv": ask_iv_plot[mask][idx],
        "mid_iv": mid_iv[mask][idx],
        "S0": S0, "T": T, "F": F_mkt, "source": "yfinance",
    }


def _synthetic_market_ivols(mkt: dict) -> dict:
    """Fallback: generate a plausible SPX-style market smile."""
    print("\n[Stage 7] Generating synthetic market smile …")
    S0   = 560.0
    T    = 30 / 365
    F    = S0 * np.exp(r * T)
    logK = np.linspace(-0.25, 0.10, 30)

    # Quadratic + skew smile (SVI-ish)
    mid_iv  = 0.20 + 0.12 * (-logK) + 0.25 * logK**2
    bid_iv  = mid_iv - 0.008
    ask_iv  = mid_iv + 0.008

    return {
        "logK":   logK,
        "bid_iv": bid_iv,
        "ask_iv": ask_iv,
        "mid_iv": mid_iv,
        "S0":     S0,
        "T":      T,
        "F":      F,
        "source": "synthetic",
    }


# ══════════════════════════════════════════════════════════════════
#  STAGE 8  —  ATM SKEW & VOL TERM STRUCTURE  (Fig 6 & 7)
# ══════════════════════════════════════════════════════════════════

def compute_atm_metrics(
    S_mat:  np.ndarray,
    times:  np.ndarray,
    F_emp:  np.ndarray,
    dk:     float = 0.01
) -> dict:
    """
    ATM implied vol  σ_ATM(τ)  and  ATM skew  ψ(τ) at every maturity.

    ψ(τ) = ∂σ/∂k|_{k=0}  ≈  [σ(+dk) − σ(−dk)] / (2·dk)

    Note: ρ < 0  →  ψ < 0  (negative skew → left-leaning smile)
          We plot |ψ| for comparison with the paper.
    """
    print("\n[Stage 8] Computing ATM vol & skew term structure …", flush=True)
    m = len(times)
    atm_vol  = np.full(m, np.nan)
    atm_skew = np.full(m, np.nan)

    t0 = time.time()
    for i in range(m):
        T_i  = times[i]
        S_T  = S_mat[i]
        F_i  = F_emp[i]

        K0   = F_i
        Kup  = F_i * np.exp(+dk)
        Kdn  = F_i * np.exp(-dk)

        C0   = np.mean(np.maximum(S_T - K0,  0.0))
        Cup  = np.mean(np.maximum(S_T - Kup, 0.0))
        Cdn  = np.mean(np.maximum(S_T - Kdn, 0.0))

        iv0  = implied_vol(C0,  F_i, K0,  T_i)
        ivup = implied_vol(Cup, F_i, Kup, T_i)
        ivdn = implied_vol(Cdn, F_i, Kdn, T_i)

        atm_vol[i] = iv0
        if not (np.isnan(ivup) or np.isnan(ivdn)):
            atm_skew[i] = (ivup - ivdn) / (2.0 * dk)

    print(f"  done  ({time.time()-t0:.1f}s)")
    return {
        "times":    times,
        "atm_vol":  atm_vol,
        "atm_skew": atm_skew,         # negative for ρ<0
    }


# ══════════════════════════════════════════════════════════════════
#  STAGE 9  —  rBERGOMI SMILE vs SPY  (one expiry)
# ══════════════════════════════════════════════════════════════════

def compute_model_smile_for_expiry(
    T_target:    float,
    n_paths:     int,
    log_strikes: np.ndarray = np.linspace(-0.30, 0.12, 30),
    m_fine:      int  = 50,
    seed:        int  = 43,
) -> dict:
    """
    Compute the rBergomi smile at T_target using a *dedicated* fine-grid
    simulation instead of borrowing from the coarse term-structure grid.

    Why this matters
    ----------------
    The term-structure grid uses dt = T_max / m_ts ≈ 0.03 yr per step.
    When T_target is also ~0.03 yr (nearest market expiry), index i_match=0,
    and V_left at step 0 is the *deterministic* ξ₀ for every path.
    ⇒  zero vol–spot correlation  ⇒  zero skew  ⇒  flat orange line.

    Running m_fine=50 steps inside [0, T_target] gives the Volterra process
    time to develop correlation with Z, recovering the proper rBergomi skew.
    """
    times_fine = np.linspace(T_target / m_fine, T_target, m_fine)

    print(f"\n[Stage 9] Fine-grid smile simulation  T={T_target:.4f} yr  "
          f"(m_fine={m_fine} steps, dt={T_target/m_fine:.5f} yr) …")

    W_tilde_f, dZ_f, _ = simulate_joint_paths(times_fine, n_paths, seed=seed)
    V_f  = build_variance_paths(W_tilde_f, times_fine)
    S_f  = build_stock_paths(dZ_f, V_f, times_fine, S0=1.0)

    S_T  = S_f[-1]          # terminal stock prices
    F_i  = S_T.mean()       # empirical forward (bias-corrected ATM)
    T_i  = times_fine[-1]

    print(f"  Martingale check: E[S_T] = {F_i:.5f}  (target 1.0)")

    ivols = np.array([
        implied_vol(
            np.mean(np.maximum(S_T - F_i * np.exp(lk), 0.0)),
            F_i, F_i * np.exp(lk), T_i,
        )
        for lk in log_strikes
    ])

    # Smooth spline through model IVs
    valid = np.isfinite(ivols) & (ivols > 0.005) & (ivols < 2.0)
    if valid.sum() >= 4:
        spl = UnivariateSpline(log_strikes[valid], ivols[valid], s=0.0002)
        lk_smooth = np.linspace(log_strikes[valid].min(),
                                log_strikes[valid].max(), 300)
        iv_smooth = np.clip(spl(lk_smooth), 0.001, 2.0)
    else:
        lk_smooth = log_strikes[valid]
        iv_smooth = ivols[valid]

    return {
        "log_strikes": log_strikes,
        "ivols":       ivols,
        "lk_smooth":   lk_smooth,
        "iv_smooth":   iv_smooth,
        "T":           T_i,
        "F":           F_i,
    }


# ══════════════════════════════════════════════════════════════════
#  PLOTS  —  Fig 6 & 7 style  +  Market comparison
# ══════════════════════════════════════════════════════════════════

BG     = "#e8edf5"    # subplot background (matches paper)
RED    = "#c0392b"    # rBergomi line
ORANGE = "darkorange"
BLUE   = "steelblue"
NAVY   = "navy"


def plot_all(atm: dict, smile_model: dict, mkt_iv: dict, n_paths: int, m: int):
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#f0f2f5")
    gs  = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.35,
                            left=0.07, right=0.97, top=0.90, bottom=0.10)

    title = (
        f"rBergomi Model  ×  SPY Market Data\n"
        f"H={H},  η={eta},  ρ={rho},  ξ₀={xi0}  |  "
        f"n={n_paths:,} paths,  m={m} steps  |  "
        f"Market: {mkt_iv['source'].upper()}"
    )
    fig.suptitle(title, fontsize=12, fontweight="bold")

    def _style(ax, title):
        ax.set_facecolor(BG)
        ax.grid(True, alpha=0.4, color="white")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=9)

    def _param_box(ax):
        ax.annotate(f"H={H}  η={eta}  ρ={rho}",
                    xy=(0.97, 0.96), xycoords="axes fraction",
                    ha="right", va="top", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    # ── (1,1)  ATM skew ψ(τ)  — Fig 6 style ─────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    _style(ax, "Fig 6 style\nATM Skew  |ψ(τ)|")
    vs = ~np.isnan(atm["atm_skew"])
    ax.plot(atm["times"][vs], -atm["atm_skew"][vs],
            color=RED, lw=2.2, label="rBergomi")
    ax.set_xlabel("Expiry  τ  (years)", fontsize=10)
    ax.set_ylabel("|ATM skew|  ψ(τ)", fontsize=10)
    ax.set_xlim(0, atm["times"][-1]);  ax.set_ylim(bottom=0)
    ax.legend(fontsize=9);  _param_box(ax)

    # ── (1,2)  ATM vol σ_ATM(τ)  — Fig 7 style ───────────────────────
    ax = fig.add_subplot(gs[0, 1])
    _style(ax, "Fig 7 style\nATM Implied Vol σ_ATM(τ)")
    vv = ~np.isnan(atm["atm_vol"])
    ax.plot(atm["times"][vv], atm["atm_vol"][vv],
            color=RED, lw=2.2, label="rBergomi")
    ax.axhline(np.sqrt(xi0), color="gray", ls="--", lw=1.2,
               label=f"√ξ₀ = {np.sqrt(xi0):.2f}")
    ax.set_xlabel("Expiry  τ  (years)", fontsize=10)
    ax.set_ylabel("ATM Implied Vol", fontsize=10)
    ax.set_xlim(0, atm["times"][-1]);  ax.set_ylim(bottom=0)
    ax.legend(fontsize=9);  _param_box(ax)

    # ── (1,3)  Skew scaling — log-log check ──────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    _style(ax, "Power-law check\n|ψ(τ)| vs τ  (log–log)")
    mask = vs & (atm["times"] > 0.05) & (atm["times"] < 2.0)
    t_  = atm["times"][mask]
    sk_ = -atm["atm_skew"][mask]
    ax.loglog(t_, sk_, "o", color=RED, ms=3, alpha=0.7, label="rBergomi")
    # Fit power law  ψ ∝ τ^{H − ½}
    log_t  = np.log(t_[sk_ > 0])
    log_sk = np.log(sk_[sk_ > 0])
    if len(log_t) > 2:
        coef = np.polyfit(log_t, log_sk, 1)
        t_fit = np.exp(np.linspace(log_t.min(), log_t.max(), 100))
        ax.loglog(t_fit, np.exp(np.polyval(coef, np.log(t_fit))),
                  color="gray", ls="--", lw=1.5,
                  label=f"fit: slope={coef[0]:.2f}\n(theory: {H-0.5:.2f})")
    ax.set_xlabel("τ  (log scale)", fontsize=10)
    ax.set_ylabel("|ψ(τ)|  (log scale)", fontsize=10)
    ax.legend(fontsize=8);  _param_box(ax)

    # ── (2,1–3)  rBergomi vs SPY market  (full width) ────────────────
    ax = fig.add_subplot(gs[1, :])
    _style(ax, f"rBergomi vs SPY Market Smile  |  T = {smile_model['T']:.4f} yr  "
               f"|  S₀ = ${mkt_iv['S0']:.1f}  |  Market: {mkt_iv['source'].upper()}")

    # bid-ask shading
    ax.fill_between(
        mkt_iv["logK"], mkt_iv["bid_iv"], mkt_iv["ask_iv"],
        alpha=0.20, color=BLUE, label="Bid-Ask spread"
    )
    ax.scatter(mkt_iv["logK"], mkt_iv["bid_iv"],
               color=BLUE, s=20, alpha=0.8, zorder=3, label="Bid IV")
    ax.scatter(mkt_iv["logK"], mkt_iv["ask_iv"],
               color=NAVY, s=20, alpha=0.8, zorder=3, label="Ask IV")
    ax.plot(mkt_iv["logK"], mkt_iv["mid_iv"],
            color=BLUE, lw=1.5, ls="--", marker="o", ms=4,
            zorder=3, label="Market mid IV")

    # rBergomi smooth line
    ax.plot(smile_model["lk_smooth"], smile_model["iv_smooth"],
            color=ORANGE, lw=2.8, zorder=5, label="rBergomi model")

    ax.axvline(0, color="gray", ls="--", lw=1.0, alpha=0.6)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_xlabel("log(K / S₀)", fontsize=11)
    ax.set_ylabel("Implied Volatility", fontsize=11)
    ax.set_xlim(-0.32, 0.14)
    ax.legend(fontsize=10, ncol=2)
    _param_box(ax)

    plt.savefig("rbergomi_full_pipeline_new.png",
                dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("\nSaved → /mnt/user-data/outputs/rbergomi_full_pipeline.png")
    plt.show()
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  MAIN  —  RUN THE FULL PIPELINE
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # Grid for the term-structure runs (Stages 8 & 9)
    m_ts    = 100
    T_max   = 3.0
    times_ts = np.linspace(T_max / m_ts, T_max, m_ts)
    n_paths  = 30_000

    # ── Stage 3: simulate joint paths ──────────────────────────────
    W_tilde, dZ, L = simulate_joint_paths(times_ts, n_paths, seed=42)

    # ── Stage 4: variance & stock paths ────────────────────────────
    print("\n[Stage 4] Building variance & stock paths …")
    V   = build_variance_paths(W_tilde, times_ts)
    S   = build_stock_paths(dZ, V, times_ts, S0=1.0)
    F_emp = S.mean(axis=1)         # (m,) empirical forwards

    print("\n── Martingale check (E[S_T] ≈ 1.0) ────────────────────")
    for k in [3, 9, 24, 49, 99]:
        print(f"  T={times_ts[k]:.2f}  →  E[S]={F_emp[k]:.4f}")

    # ── Stage 5 + 8: ATM metrics ────────────────────────────────────
    atm = compute_atm_metrics(S, times_ts, F_emp)

    print("\n── ATM Summary ─────────────────────────────────────────")
    print(f"{'Expiry':>7}  {'σ_ATM':>8}  {'|ψ(τ)|':>8}")
    print("-" * 30)
    for i in [1, 3, 5, 9, 15, 24, 32, 49, 66, 83, 99]:
        v  = atm["atm_vol"][i]
        sk = -atm["atm_skew"][i]
        print(f"  {times_ts[i]:.3f}  {v:>8.4f}  {sk:>8.4f}")

    # ── Stage 6 & 7: market data ────────────────────────────────────
    mkt    = fetch_spy_data(min_days=3)   # skip 0DTE / 1DTE
    mkt_iv = compute_market_ivols(mkt)

    # Use market T if available, else default to 30 days
    T_match = mkt_iv.get("T", 30 / 365)

    # ── Stage 9: model smile at market expiry ───────────────────────
    # Uses a dedicated fine-grid re-simulation (m_fine=50 steps inside
    # [0, T_match]) so the Volterra process develops proper skew even
    # for very short maturities (T ~ 0.03 yr).
    model_smile = compute_model_smile_for_expiry(
        T_target=T_match,
        n_paths=n_paths,
        log_strikes=np.linspace(-0.32, 0.12, 35),
        m_fine=50,
    )

    # ── Plots ────────────────────────────────────────────────────────
    print("\n[Plots] Generating figures …")
    plot_all(atm, model_smile, mkt_iv, n_paths, m_ts)

    print("\n✓  Pipeline complete.")
