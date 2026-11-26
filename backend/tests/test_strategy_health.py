import numpy as np

from backend.app.core import strategy_health as H


def test_kalman_tracks_a_mean_shift():
    rng = np.random.default_rng(0)
    x = np.concatenate((rng.normal(50, 200, 400), rng.normal(-80, 200, 150)))
    k = H.kalman_edge(x)
    assert k["now"] < 0 < k["path"][380]
    assert k["now_hi"] > k["now"] > k["now_lo"]


def test_kalman_flat_on_constant_edge():
    x = np.random.default_rng(1).normal(30, 200, 600)
    k = H.kalman_edge(x)
    assert abs(k["now"] - 30) < 40 and k["q_ratio"] <= 0.01


def test_markov_detects_dependence_and_not_noise():
    alt = np.array([1, -1] * 150, dtype=float)
    assert H.markov_streaks(alt)["p_value"] < 0.001
    noise = np.random.default_rng(2).normal(0, 1, 600)
    assert H.markov_streaks(noise)["p_value"] > 0.01


def test_health_flags_broken_strategy():
    rng = np.random.default_rng(3)
    good = rng.normal(40, 200, 500)
    broken = np.concatenate((rng.normal(40, 200, 440), rng.normal(-150, 200, 60)))
    other = rng.normal(20, 150, 500)
    out = H.portfolio_health(np.vstack([good, broken, other]), ["good", "broken", "other"])
    by = {r["name"]: r for r in out["strategies"]}
    assert by["broken"]["status"] in ("watch", "stop") and by["good"]["status"] == "ok"
    assert -1 <= by["good"]["corr_rest"] <= 1 and abs(sum(r["risk_share"] for r in out["strategies"]) - 1) < 1e-6
