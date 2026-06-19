import numpy as np
import pandas as pd

from rrg.config import load_config
from rrg.validation import bootstrap, cscv_pbo, deflated_sharpe, plateau, walkforward


def _noise_matrix(T=500, N=20, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=T)
    return pd.DataFrame(rng.normal(0, 0.01, (T, N)),
                        index=idx, columns=[f"c{i}" for i in range(N)])


def test_effective_n_trials_identical_columns():
    base = _noise_matrix(N=1)["c0"]
    M = pd.DataFrame({f"c{i}": base for i in range(10)})
    assert deflated_sharpe.effective_n_trials(M) < 1.5   # all identical -> ~1


def test_effective_n_trials_independent_columns():
    M = _noise_matrix(T=1000, N=10, seed=5)
    n_eff = deflated_sharpe.effective_n_trials(M)
    assert n_eff > 6   # near-independent -> close to N=10


def test_pbo_low_for_dominant_strategy():
    M = _noise_matrix(T=600, N=8, seed=2)
    M["c0"] = M["c0"] + 0.004     # a genuinely dominant config
    res = cscv_pbo.compute_pbo(M, n_groups=8)
    assert 0 <= res.pbo <= 1
    assert res.pbo < 0.30 and res.passed


def test_pbo_high_for_pure_noise():
    M = _noise_matrix(T=600, N=12, seed=7)
    res = cscv_pbo.compute_pbo(M, n_groups=8)
    assert res.pbo > 0.30   # selection carries no OOS information


def test_deflated_sharpe_rejects_best_of_noise():
    M = _noise_matrix(T=500, N=30, seed=9)
    best = M.mean().div(M.std()).idxmax()
    res = deflated_sharpe.deflated_sharpe_ratio(M[best], M, confidence=0.90)
    assert not res.passed and res.dsr < 0.90


def test_deflated_sharpe_accepts_real_edge():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2010-01-01", periods=500)
    base = rng.normal(0.003, 0.01, 500)
    M = pd.DataFrame({f"c{i}": base + rng.normal(0, 0.0003, 500) for i in range(5)}, index=idx)
    res = deflated_sharpe.deflated_sharpe_ratio(M["c0"], M, confidence=0.90)
    assert res.passed and res.dsr > 0.90


def test_bootstrap_positive_drift_passes():
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0015, 0.01, 800))
    res = bootstrap.bootstrap_sharpe(r, n_boot=400, min_sharpe=0.20)
    assert res.mean_block >= 2 and res.sharpe_p05 > 0


def test_walk_forward_runs():
    M = _noise_matrix(T=800, N=6, seed=8)
    M["c0"] = M["c0"] + 0.002
    res = walkforward.walk_forward(M, n_folds=4, purge=10, embargo=2, min_wfe=0.0)
    assert res.n_folds >= 1 and np.isfinite(res.is_sharpe_mean)


def test_plateau_pass_on_flat_region():
    cfg = load_config()
    pbk = {p.key: p for p in cfg.expand_grid()}
    grid_sharpes = {k: 1.0 for k in pbk}     # perfectly flat -> plateau
    best = next(k for k in pbk if k.startswith("V1_base|N50|k2.0"))
    res = plateau.plateau_test(grid_sharpes, pbk, best,
                               n_break_vals=[50, 100], k_vol_vals=[1.5, 2.0, 2.5])
    assert res.passed and res.max_drop <= 0.30
