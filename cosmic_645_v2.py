#!/usr/bin/env python3
# COSMIC 6/45 - reproducible walk-forward research model
# Requires: Python 3.9+, numpy, pandas, requests
# Run: python cosmic_645.py
# Optional: python cosmic_645.py --test-draws 300 --half-life 80

import argparse
import json
import math
import re
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import requests

URL = "https://raw.githubusercontent.com/vietvudanh/vietlott-data/main/data/power645.jsonl"
OUT = Path("cosmic_645_output")
N_NUMBERS = 45
PICK = 6

def load_draws(url):
    r = requests.get(url, timeout=45)
    r.raise_for_status()
    rows = []
    for line in r.text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            nums = sorted(set(int(x) for x in obj["result"]))
            if len(nums) != 6 or min(nums) < 1 or max(nums) > 45:
                continue
            rows.append({
                "date": obj.get("date", ""),
                "id": str(obj.get("id", "")),
                "numbers": nums
            })
        except (ValueError, KeyError, TypeError):
            continue
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Không đọc được bản ghi hợp lệ từ JSONL.")
    df = df.drop_duplicates(subset=["id", "date"]).sort_values(["date", "id"]).reset_index(drop=True)
    return df

def zscore(x):
    x = np.asarray(x, dtype=float)
    sd = x.std()
    if sd < 1e-12:
        return np.zeros_like(x)
    return (x - x.mean()) / sd

def cosmic_scores(history, half_life=80):
    """
    Chỉ dùng các kỳ trong history (không nhìn trước).
    F: tần suất dài hạn đã chuẩn hóa.
    R: tần suất suy giảm mũ theo tuổi kỳ quay.
    C: tổng liên kết đồng xuất hiện vượt kỳ vọng (log-lift có làm trơn).
    """
    n = len(history)
    if n == 0:
        return np.zeros(45), np.zeros(45), np.zeros(45), np.zeros((45, 45))

    counts = np.zeros(45)
    recent = np.zeros(45)
    pair = np.zeros((45, 45))
    decay = math.log(2) / max(float(half_life), 1.0)

    for age, draw in enumerate(reversed(history)):
        w = math.exp(-decay * age)
        idx = np.array(draw, dtype=int) - 1
        counts[idx] += 1.0
        recent[idx] += w
        for a, b in combinations(idx, 2):
            pair[a, b] += w
            pair[b, a] += w

    # Standardized number frequency and recent momentum.
    F = zscore(counts)
    R = zscore(recent)

    # Smoothed association: compare weighted pair rate with independent expectation.
    # The +1 smoothing prevents unstable huge values for rare pairs.
    total_w = sum(math.exp(-decay * age) for age in range(n))
    p = (recent + 0.5) / (6.0 * total_w + 0.5 * 45)
    expected = np.outer(p, p)
    np.fill_diagonal(expected, 0.0)
    # Empirical pair rate shrunk toward the independent expectation.
    # This avoids unstable "gravity" from pairs seen only once.
    prior_strength = 10.0
    pair_prob = (pair + prior_strength * expected) / (total_w + prior_strength)
    lift = np.log((pair_prob + 1e-12) / (expected + 1e-12))
    np.fill_diagonal(lift, 0.0)
    # Positive affinity only; normalize centrality across all 45 nodes.
    affinity = np.maximum(lift, 0.0)
    C = zscore(affinity.sum(axis=1))

    score = 0.35 * F + 0.35 * R + 0.30 * C
    return score, F, R, affinity

def frequency_baseline(history):
    counts = np.zeros(45)
    for draw in history:
        counts[np.array(draw, dtype=int) - 1] += 1
    return counts

def evaluate(df, test_draws=300, half_life=80):
    total = len(df)
    start = max(100, total - test_draws)
    if start >= total:
        raise RuntimeError(f"Chỉ có {total} kỳ; cần tối thiểu 101 kỳ để kiểm định.")
    rows = []
    for t in range(start, total):
        history = df.loc[:t-1, "numbers"].tolist()
        actual = set(df.iloc[t]["numbers"])
        cosmic, F, R, affinity = cosmic_scores(history, half_life)
        freq = frequency_baseline(history)

        cosmic_pick = set((np.argsort(cosmic)[-6:] + 1).tolist())
        freq_pick = set((np.argsort(freq)[-6:] + 1).tolist())
        hits_cosmic = len(cosmic_pick & actual)
        hits_freq = len(freq_pick & actual)

        rows.append({
            "date": df.iloc[t]["date"],
            "draw_id": df.iloc[t]["id"],
            "actual": " ".join(map(str, sorted(actual))),
            "cosmic_pick": " ".join(map(str, sorted(cosmic_pick))),
            "cosmic_hits": hits_cosmic,
            "frequency_pick": " ".join(map(str, sorted(freq_pick))),
            "frequency_hits": hits_freq,
        })

    result = pd.DataFrame(rows)
    # Exact random-pick expectation: 6*6/45 = 0.8 hits per draw.
    random_expected = 6 * 6 / 45
    summary = {
        "dataset_draws": total,
        "first_date": df.iloc[0]["date"],
        "last_date": df.iloc[-1]["date"],
        "test_draws": len(result),
        "cosmic_mean_hits": result["cosmic_hits"].mean(),
        "frequency_mean_hits": result["frequency_hits"].mean(),
        "random_expected_hits": random_expected,
        "cosmic_hit_rate_per_selected_number": result["cosmic_hits"].sum() / (len(result) * 6),
        "cosmic_exact_6_rate": (result["cosmic_hits"] == 6).mean(),
        "cosmic_3plus_rate": (result["cosmic_hits"] >= 3).mean(),
        "frequency_3plus_rate": (result["frequency_hits"] >= 3).mean(),
    }
    return result, summary

def latest_universe(df, half_life=80):
    history = df["numbers"].tolist()
    score, F, R, affinity = cosmic_scores(history, half_life)
    order = np.argsort(score)[::-1]
    rows = []
    for rank, ix in enumerate(order, 1):
        rows.append({
            "rank": rank,
            "number": ix + 1,
            "status": "PLANET" if rank <= 6 else "SATELLITE",
            "cosmic_mass_score": score[ix],
            "long_frequency_z": F[ix],
            "recent_momentum_z": R[ix],
            "gravity_centrality_z": zscore(affinity.sum(axis=1))[ix],
        })
    return pd.DataFrame(rows)



def universe_snapshot(history, half_life=80):
    """Return rank, score components, and orbit-change indicators for one date."""
    score, F, R, affinity = cosmic_scores(history, half_life)
    centrality = zscore(affinity.sum(axis=1))
    # Momentum acceleration: recent momentum minus its slower-window counterpart.
    _, _, R_slow, _ = cosmic_scores(history, half_life=max(half_life * 2.5, 120))
    accel = R - R_slow
    order = np.argsort(score)[::-1]
    ranks = np.empty(45, dtype=int)
    ranks[order] = np.arange(1, 46)
    return pd.DataFrame({
        "number": np.arange(1, 46),
        "rank": ranks,
        "mass_score": score,
        "frequency": F,
        "momentum": R,
        "momentum_acceleration": accel,
        "gravity_centrality": centrality,
    })

def planet_transition_predictor(history, half_life=80, lookback=30):
    """
    Planet Transition Predictor (PTP).
    Rank all 45 numbers using six descriptive signals; the six latest-draw planets remain the official planets.
    Scores are research rankings, not calibrated draw probabilities.
    """
    if len(history) < 2:
        raise ValueError("Cần ít nhất hai kỳ quay để tính dự báo chuyển hành tinh.")

    current = universe_snapshot(history, half_life)

    # The black-hole analogue is a shared force term in the formation model.
    # It is recomputed from past data only at each forecast origin.
    if len(history) >= 40:
        bh_state, _, _ = black_hole_snapshot(history, half_life, core_count=3)
        bh_influence = bh_state.set_index("number")["black_hole_influence_score"]
        current["black_hole_influence_component"] = current["number"].map(bh_influence).fillna(0.0)
    else:
        current["black_hole_influence_component"] = 0.0

    old_history = history[:-min(lookback, max(1, len(history)//3))]
    if len(old_history) < 40:
        old_history = history[:max(1, len(history)-1)]
    previous = universe_snapshot(old_history, half_life)
    prev_rank = previous.set_index("number")["rank"]
    current["rank_gain"] = current["number"].map(prev_rank) - current["rank"]

    # Number of draws since each number last appeared. This is a descriptive
    # cycle feature only; it does not mean a number is "due".
    last_seen = {n: None for n in range(1, N_NUMBERS + 1)}
    for age, draw in enumerate(reversed(history)):
        for n in draw:
            if last_seen[int(n)] is None:
                last_seen[int(n)] = age
    current["draws_since_seen"] = current["number"].map(
        lambda n: last_seen[int(n)] if last_seen[int(n)] is not None else len(history)
    ).astype(int)

    # Six transparent components, standardized across all 45 numbers.
    current["ptp_momentum_component"] = zscore(current["momentum"])
    current["ptp_frequency_component"] = zscore(current["frequency"])
    current["ptp_cycle_component"] = zscore(np.log1p(current["draws_since_seen"]))
    current["ptp_gravity_component"] = zscore(current["gravity_centrality"])
    current["ptp_acceleration_component"] = zscore(current["momentum_acceleration"])
    current["ptp_black_hole_component"] = zscore(current["black_hole_influence_component"])

    # Integrated cosmic formation score: black-hole influence is one of six
    # interacting statistical factors, not a guaranteed physical force.
    current["ptp_score"] = (
        0.22 * current["ptp_momentum_component"] +
        0.17 * current["ptp_frequency_component"] +
        0.13 * current["ptp_cycle_component"] +
        0.18 * current["ptp_gravity_component"] +
        0.15 * current["ptp_acceleration_component"] +
        0.15 * current["ptp_black_hole_component"]
    )
    current["formation_score"] = current["ptp_score"]
    current["distance_to_planet"] = np.maximum(current["rank"] - 6, 0)
    current["status"] = np.where(current["rank"] <= 6, "PLANET", "SATELLITE")
    # Variable-size research tiers: never force the candidate pool to six.
    current["candidate_status"] = np.select(
        [
            (current["rank"] > 6) & (current["ptp_score"] >= 0.50),
            (current["rank"] > 6) & (current["ptp_score"] >= 0.00),
        ],
        ["HIGH_POTENTIAL", "WATCHLIST"],
        default="LOW_SIGNAL"
    )
    current["formation_stage"] = current["candidate_status"]
    satellites = current[current["rank"] > 6].sort_values(
        ["ptp_score", "mass_score", "number"], ascending=[False, False, True]
    ).copy().reset_index(drop=True)
    satellites["ptp_rank"] = np.arange(1, len(satellites) + 1)
    current = current.merge(satellites[["number", "ptp_rank"]], on="number", how="left")
    current["ptp_rank"] = current["ptp_rank"].fillna(0).astype(int)
    return current.sort_values(["rank"]).reset_index(drop=True)


def formation_forecast(history, half_life=80, lookback=30):
    """Backward-compatible name for the six-factor PTP ranking."""
    return planet_transition_predictor(history, half_life, lookback)


def planet_transition_backtest(df, test_draws=300, half_life=80):
    """
    Walk-forward one-draw-ahead test: at each origin, rank the 39 satellites,
    select the top six PTP candidates, then compare with the actual next draw.
    Random six-number baseline expectation is 0.8 matches per draw.
    """
    total = len(df)
    start = max(100, total - test_draws)
    if start >= total:
        return pd.DataFrame(), {}
    rows = []
    rng = np.random.default_rng(645)
    for t in range(start, total):
        history = df.loc[:t-1, "numbers"].tolist()
        actual = set(int(n) for n in df.iloc[t]["numbers"])
        snap = planet_transition_predictor(history, half_life)
        satellites = snap[snap["rank"] > 6].sort_values("ptp_score", ascending=False)
        selected = set(satellites.head(6)["number"].astype(int))
        random_pick = set(rng.choice(satellites["number"].to_numpy(), size=6, replace=False).astype(int))
        rows.append({
            "date": df.iloc[t]["date"],
            "draw_id": df.iloc[t]["id"],
            "ptp_pick": " ".join(f"{n:02d}" for n in sorted(selected)),
            "actual": " ".join(f"{n:02d}" for n in sorted(actual)),
            "ptp_hits": len(selected & actual),
            "random_pick": " ".join(f"{n:02d}" for n in sorted(random_pick)),
            "random_hits": len(random_pick & actual),
        })
    result = pd.DataFrame(rows)
    summary = {
        "ptp_test_draws": int(len(result)),
        "ptp_mean_hits": float(result["ptp_hits"].mean()),
        "random_mean_hits": float(result["random_hits"].mean()),
        "random_expected_hits": 6 * 6 / 45,
        "ptp_3plus_rate": float((result["ptp_hits"] >= 3).mean()),
        "ptp_exact_6_rate": float((result["ptp_hits"] == 6).mean()),
    }
    return result, summary

def formation_backtest(df, test_draws=300, half_life=80, horizons=(5, 10, 20)):
    """
    At each historical origin, rank the non-planets by formation_score.
    Measure whether a satellite enters the top-six planet set within H future draws.
    Each future universe is computed once per origin to keep the backtest practical.
    """
    total = len(df)
    start = max(140, total - test_draws)
    rows = []
    rng = np.random.default_rng(645)
    max_h = max(horizons)
    for t in range(start, total - max_h):
        history = df.loc[:t-1, "numbers"].tolist()
        snap = formation_forecast(history, half_life)
        satellites = snap[snap["rank"] > 6].copy()
        candidate_numbers = satellites["number"].astype(int).tolist()
        random_six = set(rng.choice(candidate_numbers, size=min(6, len(candidate_numbers)), replace=False).tolist())
        entered_by_step = {n: {} for n in candidate_numbers}

        # Walk forward once, updating the whole 45-body universe at each step.
        for j in range(max_h):
            future_history = history + df.loc[t:t+j, "numbers"].tolist()
            future_rank = universe_snapshot(future_history, half_life).set_index("number")["rank"]
            for n in candidate_numbers:
                entered_by_step[n][j + 1] = int(int(future_rank.loc[n]) <= 6)

        for _, candidate in satellites.iterrows():
            n = int(candidate["number"])
            row = {
                "origin_date": df.iloc[t-1]["date"],
                "number": n,
                "rank_at_origin": int(candidate["rank"]),
                "formation_score": float(candidate["formation_score"]),
                "random_control_pick": int(n in random_six),
            }
            for h in horizons:
                row[f"entered_{h}"] = max(entered_by_step[n][j] for j in range(1, h + 1))
            rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out, {}
    summaries = {}
    for h in horizons:
        col = f"entered_{h}"
        summaries[f"satellite_to_planet_rate_{h}_draws"] = float(out[col].mean())
        top = out.sort_values("formation_score", ascending=False).groupby("origin_date").head(6)
        summaries[f"top6_candidate_entry_rate_{h}_draws"] = float(top[col].mean())
        random_control = out[out["random_control_pick"] == 1]
        summaries[f"random6_control_entry_rate_{h}_draws"] = float(random_control[col].mean())
    return out, summaries


def self_learning_backtest(df, test_draws=150, half_life=80, horizons=(1, 3, 5)):
    """
    Reproducible walk-forward evaluation of the variable-size candidate pool.
    At each origin, candidates are selected using past data only. For each
    horizon, compare the candidate pool with a random pool of exactly equal size.
    This is retrospective replay, not a persistent pre-draw forecast ledger.
    """
    total = len(df)
    max_h = max(horizons)
    start = max(100, total - int(test_draws))
    stop = total - max_h + 1
    if start >= stop:
        return pd.DataFrame(), {}

    rows = []
    for t in range(start, stop):
        history = df.loc[:t-1, "numbers"].tolist()
        snap = planetary_universe(history, half_life)
        satellites = snap[snap["rank"] > 6].copy()
        candidates = satellites[
            (satellites["ptp_score"] >= 0.50) |
            ((satellites["planetary_status"] == "FORMER_PLANET") &
             (satellites["rebirth_score"] >= 0.35))
        ].copy()
        candidates = candidates.sort_values(
            ["ptp_score", "rebirth_score", "mass_score", "number"],
            ascending=[False, False, False, True]
        )
        candidate_set = set(candidates["number"].astype(int).tolist())
        pool_size = len(candidate_set)
        top6 = set(satellites.sort_values(
            ["ptp_score", "mass_score", "number"],
            ascending=[False, False, True]
        ).head(6)["number"].astype(int).tolist())
        rng = np.random.default_rng(645000 + t)
        random_pool = set(rng.choice(np.arange(1, 46), size=pool_size,
                                     replace=False).astype(int).tolist()) if pool_size else set()
        random6 = set(rng.choice(np.arange(1, 46), size=6,
                                 replace=False).astype(int).tolist())
        future = [set(int(n) for n in df.iloc[t+j]["numbers"])
                  for j in range(max_h)]
        row = {
            "origin_date": str(df.iloc[t-1]["date"]),
            "target_date": str(df.iloc[t]["date"]),
            "candidate_count": pool_size,
            "candidate_numbers": " ".join(f"{n:02d}" for n in sorted(candidate_set)),
            "ptp_top6_hits_next_draw": len(top6 & future[0]),
            "random_top6_hits_next_draw": len(random6 & future[0]),
        }
        for h in horizons:
            actual_union = set().union(*future[:h])
            candidate_hits = len(candidate_set & actual_union)
            random_hits = len(random_pool & actual_union)
            row[f"candidate_hits_{h}d"] = candidate_hits
            row[f"random_hits_{h}d"] = random_hits
            row[f"candidate_precision_{h}d"] = candidate_hits / pool_size if pool_size else np.nan
            row[f"candidate_recall_{h}d"] = candidate_hits / len(actual_union) if actual_union else np.nan
        rows.append(row)

    result = pd.DataFrame(rows)
    summary = {
        "origins_tested": int(len(result)),
        "mean_candidate_pool_size": float(result["candidate_count"].mean()),
        "mean_ptp_top6_hits_next_draw": float(result["ptp_top6_hits_next_draw"].mean()),
        "mean_random_top6_hits_next_draw": float(result["random_top6_hits_next_draw"].mean()),
        "theoretical_random_top6_hits": 0.8,
    }
    for h in horizons:
        summary[f"candidate_mean_hits_{h}_draws"] = float(result[f"candidate_hits_{h}d"].mean())
        summary[f"matched_random_mean_hits_{h}_draws"] = float(result[f"random_hits_{h}d"].mean())
        summary[f"candidate_precision_{h}_draws"] = float(result[f"candidate_precision_{h}d"].mean())
        summary[f"candidate_recall_{h}_draws"] = float(result[f"candidate_recall_{h}d"].mean())
    return result, summary



def orbit_trajectory(df, number, half_life=80, max_points=250, min_history=40):
    """
    Reconstruct one number's path through statistical state space.
    Coordinates are descriptive features, not physical positions or forces.
    Every point uses only draws available before that point (no look-ahead).
    """
    number = int(number)
    if number < 1 or number > N_NUMBERS:
        raise ValueError("Số cần xem phải nằm trong khoảng 1-45.")
    total = len(df)
    start = max(int(min_history), total - int(max_points))
    rows = []
    for t in range(start, total + 1):
        history = df.loc[:t-1, "numbers"].tolist()
        score, freq, recent, affinity = cosmic_scores(history, half_life)
        centrality = zscore(affinity.sum(axis=1))
        _, _, slow_recent, _ = cosmic_scores(history, max(half_life * 2.5, 120))
        seen_gap = len(history)
        for age, draw in enumerate(reversed(history)):
            if number in draw:
                seen_gap = age
                break
        ix = number - 1
        rows.append({
            "origin_index": t,
            "date": str(df.iloc[t-1]["date"]) if t > 0 else "",
            "frequency_state": float(freq[ix]),
            "momentum_state": float(recent[ix]),
            "gravity_state": float(centrality[ix]),
            "acceleration_state": float(recent[ix] - slow_recent[ix]),
            "draws_since_seen": int(seen_gap),
            "mass_state": float(score[ix]),
        })
    out = pd.DataFrame(rows)
    out["x_orbit"] = out["momentum_state"]
    out["y_orbit"] = out["frequency_state"]
    return out


def orbit_randomness_audit(df, test_draws=300, permutations=399, max_lag=5):
    """
    Test temporal dependence in consecutive draw overlap.
    Permuting whole draw order preserves each draw's six-number composition and
    marginal frequencies while breaking chronological order.
    The max-deviation statistic controls the family of tested lags 1..max_lag.
    """
    total = len(df)
    start = max(1, total - int(test_draws))
    draws = [set(int(n) for n in xs) for xs in df.loc[start-1:, "numbers"].tolist()]
    if len(draws) <= max_lag + 5:
        raise ValueError("Chưa đủ số kỳ để kiểm định quỹ đạo thời gian.")
    def lag_means(seq):
        return np.array([
            np.mean([len(seq[i] & seq[i-lag]) for i in range(lag, len(seq))])
            for lag in range(1, max_lag + 1)
        ], dtype=float)
    observed = lag_means(draws)
    expected = 6.0 * 6.0 / 45.0
    observed_stat = float(np.max(np.abs(observed - expected)))
    rng = np.random.default_rng(6452026)
    null_stats = np.empty(int(permutations), dtype=float)
    for b in range(int(permutations)):
        order = rng.permutation(len(draws))
        shuffled = [draws[i] for i in order]
        null_stats[b] = np.max(np.abs(lag_means(shuffled) - expected))
    p_value = float((1 + np.sum(null_stats >= observed_stat)) / (len(null_stats) + 1))
    table = pd.DataFrame({
        "lag": np.arange(1, max_lag + 1),
        "observed_mean_overlap": observed,
        "random_theoretical_overlap": expected,
        "difference_from_random": observed - expected,
    })
    return table, {
        "draws_tested": int(len(draws)),
        "permutations": int(permutations),
        "max_abs_deviation": observed_stat,
        "permutation_p_value": p_value,
        "interpretation": (
            "Chưa thấy bằng chứng đủ mạnh về phụ thuộc theo thời gian ở các độ trễ đã kiểm tra."
            if p_value >= 0.05 else
            "Có tín hiệu lệch khỏi mô hình hoán vị; cần kiểm tra lại dữ liệu và xác nhận trên giai đoạn độc lập."
        ),
    }






def adaptive_next_draw_backtest(df, test_draws=100, half_life=80,
                                train_window=200, ridge_alpha=30.0):
    """
    Expanding walk-forward next-draw model.
    Learns feature weights only from earlier origins and predicts all 45 numbers,
    including the six numbers in the latest draw (which may repeat).
    At each origin, the target is the immediately following actual draw.
    A fixed PTP all-45 ranking is retained as a comparator.
    """
    total = len(df)
    test_draws = int(test_draws)
    train_window = int(train_window)
    test_start = max(100, total - test_draws)
    min_train = 60
    train_start = max(40, test_start - train_window)
    if test_start - train_start < min_train:
        raise ValueError(
            f"Cần tối thiểu {min_train} kỳ huấn luyện trước giai đoạn kiểm định; "
            "hãy dùng dữ liệu dài hơn hoặc giảm số kỳ kiểm định."
        )

    feature_names = [
        "ptp_momentum_component",
        "ptp_frequency_component",
        "ptp_cycle_component",
        "ptp_gravity_component",
        "ptp_acceleration_component",
        "ptp_black_hole_component",
        "rank_gain",
        "is_current_planet",
        "planet_age",
    ]
    snapshots = {}
    labels = {}
    for t in range(train_start, total):
        history = df.loc[:t-1, "numbers"].tolist()
        snap = planetary_universe(history, half_life).sort_values("number").reset_index(drop=True)
        # Normalize every continuous feature within each origin so changing
        # scales over time do not dominate the learned coefficients.
        features = []
        for name in feature_names:
            if name == "is_current_planet":
                values = (snap["planetary_status"].astype(str) == "PLANET").to_numpy(dtype=float)
            else:
                values = pd.to_numeric(snap[name], errors="coerce").fillna(0).to_numpy(dtype=float)
            if name != "is_current_planet":
                values = zscore(values)
            features.append(values)
        X = np.column_stack(features)
        snapshots[t] = X
        actual = set(int(n) for n in df.iloc[t]["numbers"])
        labels[t] = np.array([int(n in actual) for n in snap["number"].astype(int)], dtype=float)

    rows = []
    coef_rows = []
    for t in range(test_start, total):
        prior_origins = [u for u in snapshots if u < t]
        prior_origins = prior_origins[-train_window:]
        X_train = np.vstack([snapshots[u] for u in prior_origins])
        y_train = np.concatenate([labels[u] for u in prior_origins])
        # Intercept is not penalized; ridge stabilizes coefficients under
        # correlated signals and avoids fitting an unrestricted model.
        X_design = np.column_stack([np.ones(len(X_train)), X_train])
        penalty = np.eye(X_design.shape[1]) * float(ridge_alpha)
        penalty[0, 0] = 0.0
        beta = np.linalg.solve(X_design.T @ X_design + penalty,
                                X_design.T @ y_train)

        X_test = snapshots[t]
        scores = beta[0] + X_test @ beta[1:]
        learned_pick = set((np.argsort(scores)[-6:] + 1).astype(int).tolist())
        ptp_values = X_test[:, :6] @ np.array([0.22, 0.17, 0.13, 0.18, 0.15, 0.15])
        ptp_pick = set((np.argsort(ptp_values)[-6:] + 1).astype(int).tolist())
        actual = set(int(n) for n in df.iloc[t]["numbers"])
        random_rng = np.random.default_rng(6457000 + t)
        random_pick = set(random_rng.choice(np.arange(1, 46), size=6, replace=False).astype(int).tolist())
        rows.append({
            "target_date": str(df.iloc[t]["date"]),
            "target_draw_id": str(df.iloc[t]["id"]),
            "adaptive_pick": " ".join(f"{n:02d}" for n in sorted(learned_pick)),
            "adaptive_hits": len(learned_pick & actual),
            "ptp_all45_pick": " ".join(f"{n:02d}" for n in sorted(ptp_pick)),
            "ptp_all45_hits": len(ptp_pick & actual),
            "random_pick": " ".join(f"{n:02d}" for n in sorted(random_pick)),
            "random_hits": len(random_pick & actual),
            "training_origins": len(prior_origins),
        })
        coef_rows.append({"target_date": str(df.iloc[t]["date"]), **{
            name: float(value) for name, value in zip(feature_names, beta[1:])
        }})

    result = pd.DataFrame(rows)
    if result.empty:
        return result, pd.DataFrame(), {}
    diff_ptp = (result["adaptive_hits"] - result["ptp_all45_hits"]).to_numpy(dtype=float)
    diff_random = (result["adaptive_hits"] - result["random_hits"]).to_numpy(dtype=float)
    rng_ci = np.random.default_rng(645812)
    def block_bootstrap_ci(values, block_len=5, reps=1000):
        values = np.asarray(values, dtype=float)
        n = len(values)
        if n < 2:
            return [float("nan"), float("nan")]
        block_len = min(int(block_len), n)
        estimates = np.empty(reps, dtype=float)
        for b in range(reps):
            sampled = []
            while len(sampled) < n:
                start_idx = int(rng_ci.integers(0, n))
                sampled.extend(values[(start_idx + j) % n] for j in range(block_len))
            estimates[b] = float(np.mean(sampled[:n]))
        return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]
    summary = {
        "test_origins": int(len(result)),
        "first_target_date": str(result.iloc[0]["target_date"]),
        "last_target_date": str(result.iloc[-1]["target_date"]),
        "training_window_max": int(train_window),
        "minimum_training_origins": int(min_train),
        "ridge_alpha": float(ridge_alpha),
        "adaptive_mean_hits": float(result["adaptive_hits"].mean()),
        "ptp_all45_mean_hits": float(result["ptp_all45_hits"].mean()),
        "random_mean_hits": float(result["random_hits"].mean()),
        "random_theoretical_mean_hits": 0.8,
        "adaptive_minus_ptp_mean": float(np.mean(diff_ptp)),
        "adaptive_minus_ptp_block_bootstrap_ci95": block_bootstrap_ci(diff_ptp),
        "adaptive_minus_random_mean": float(np.mean(diff_random)),
        "adaptive_minus_random_block_bootstrap_ci95": block_bootstrap_ci(diff_random),
        "adaptive_3plus_rate": float((result["adaptive_hits"] >= 3).mean()),
        "adaptive_exact6_rate": float((result["adaptive_hits"] == 6).mean()),
        "adaptive_win_rate_vs_ptp": float((result["adaptive_hits"] > result["ptp_all45_hits"]).mean()),
        "warning": "Trọng số chỉ học từ các kỳ trước mỗi dự báo. Khoảng tin cậy bootstrap theo khối là ước lượng mô tả; kết quả vẫn cần xác nhận ở một giai đoạn tương lai chưa dùng để chọn mô hình. Không có bảo đảm dự báo trúng."
    }
    return result, pd.DataFrame(coef_rows), summary



def adaptive_next_draw_forecast(df, half_life=80, train_window=200, ridge_alpha=30.0):
    """
    Fit the adaptive ridge model on completed historical next-draw outcomes,
    then rank all 45 numbers for the draw after the latest available result.
    Scores are ranking scores, not calibrated probabilities.
    """
    total = len(df)
    if total < 102:
        raise ValueError("Cần ít nhất 102 kỳ dữ liệu để huấn luyện dự báo thích nghi.")

    feature_names = [
        "ptp_momentum_component", "ptp_frequency_component",
        "ptp_cycle_component", "ptp_gravity_component",
        "ptp_acceleration_component", "ptp_black_hole_component",
        "rank_gain", "is_current_planet", "planet_age",
    ]

    def feature_matrix(history):
        snap = planetary_universe(history, half_life).sort_values("number").reset_index(drop=True)
        columns = []
        for name in feature_names:
            if name == "is_current_planet":
                values = (snap["planetary_status"].astype(str) == "PLANET").to_numpy(dtype=float)
            else:
                values = pd.to_numeric(snap[name], errors="coerce").fillna(0).to_numpy(dtype=float)
            if name != "is_current_planet":
                values = zscore(values)
            columns.append(values)
        return snap, np.column_stack(columns)

    # A training origin t has features from draws before t and label from draw t.
    start = max(40, total - int(train_window) - 1)
    train_X, train_y = [], []
    for t in range(start, total):
        snap, X = feature_matrix(df.loc[:t-1, "numbers"].tolist())
        actual = set(int(n) for n in df.iloc[t]["numbers"])
        y = np.array([int(n in actual) for n in snap["number"].astype(int)], dtype=float)
        train_X.append(X)
        train_y.append(y)

    X_train = np.vstack(train_X)
    y_train = np.concatenate(train_y)
    X_design = np.column_stack([np.ones(len(X_train)), X_train])
    penalty = np.eye(X_design.shape[1]) * float(ridge_alpha)
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(X_design.T @ X_design + penalty, X_design.T @ y_train)

    latest_snap, X_live = feature_matrix(df["numbers"].tolist())
    latest_snap["adaptive_score"] = beta[0] + X_live @ beta[1:]
    latest_snap["adaptive_rank"] = latest_snap["adaptive_score"].rank(
        method="first", ascending=False
    ).astype(int)
    latest_snap["ptp_rank_all45"] = latest_snap["ptp_score"].rank(
        method="first", ascending=False
    ).astype(int)
    latest_snap["ptp_score_all45"] = latest_snap["ptp_score"]
    latest_snap["forecast_group"] = np.where(
        latest_snap["adaptive_rank"] <= 6, "ADAPTIVE_TOP6",
        np.where(latest_snap["adaptive_rank"] <= 15, "WATCHLIST", "OTHER")
    )
    latest_snap = latest_snap.sort_values(
        ["adaptive_rank", "ptp_rank_all45", "number"]
    ).reset_index(drop=True)
    weights = {"intercept": float(beta[0]), **{
        name: float(value) for name, value in zip(feature_names, beta[1:])
    }}
    meta = {
        "training_origins": int(len(train_X)),
        "first_training_target": str(df.iloc[start]["date"]),
        "last_training_target": str(df.iloc[-1]["date"]),
        "source_draw_id": str(df.iloc[-1]["id"]),
        "source_date": str(df.iloc[-1]["date"]),
        "next_draw_number": int(str(df.iloc[-1]["id"])) + 1 if str(df.iloc[-1]["id"]).isdigit() else None,
        "ridge_alpha": float(ridge_alpha),
        "warning": "Xếp hạng thử nghiệm học từ các kỳ đã hoàn tất. Điểm không phải xác suất trúng; xổ số công bằng và độc lập thì lịch sử không làm thay đổi xác suất cơ bản của mỗi số."
    }
    return latest_snap, weights, meta


def signal_predictive_audit(df, test_draws=200, half_life=80):
    """
    Walk-forward audit of each COSMIC signal against the next actual draw.
    At every origin, all features are computed from history strictly before
    the target draw. For each feature, rank the 39 satellites and select its
    top six; also calculate pooled number-level AUC over all 45 numbers.
    This is an evaluation, not a probability forecast.
    """
    total = len(df)
    test_draws = int(test_draws)
    start = max(100, total - test_draws)
    if start >= total:
        raise ValueError("Cần tối thiểu 101 kỳ dữ liệu để kiểm định walk-forward.")
    feature_labels = {
        "ptp_score": "PTP tổng hợp",
        "ptp_momentum_component": "Động lượng",
        "ptp_frequency_component": "Tần suất dài hạn",
        "ptp_cycle_component": "Chu kỳ vắng mặt",
        "ptp_gravity_component": "Liên kết đồng xuất hiện",
        "ptp_acceleration_component": "Gia tốc",
        "ptp_black_hole_component": "Ảnh hưởng hố đen",
        "rebirth_score": "Tái sinh",
        "mass_score": "Khối lượng thống kê",
        "gravity_centrality": "Trung tâm liên kết",
    }
    hits = {key: [] for key in feature_labels}
    rows = []
    pooled_scores = {key: [] for key in feature_labels}
    pooled_labels = []
    for t in range(start, total):
        history = df.loc[:t-1, "numbers"].tolist()
        actual = set(int(n) for n in df.iloc[t]["numbers"])
        snap = planetary_universe(history, half_life)
        target = snap["number"].astype(int).map(lambda n: int(n in actual)).to_numpy()
        pooled_labels.extend(target.tolist())
        for key in feature_labels:
            pooled_scores[key].extend(pd.to_numeric(snap[key], errors="coerce").fillna(0).astype(float).tolist())
        satellites = snap[snap["rank"] > 6].copy()
        for key in feature_labels:
            sat_values = pd.to_numeric(satellites[key], errors="coerce").fillna(0)
            chosen = set(satellites.assign(_v=sat_values).sort_values(
                ["_v", "number"], ascending=[False, True]
            ).head(6)["number"].astype(int))
            h = len(chosen & actual)
            hits[key].append(h)
            if key == "ptp_score":
                rows.append({
                    "target_date": str(df.iloc[t]["date"]),
                    "target_draw_id": str(df.iloc[t]["id"]),
                    "ptp_top6_satellites": " ".join(f"{n:02d}" for n in sorted(chosen)),
                    "actual_numbers": " ".join(f"{n:02d}" for n in sorted(actual)),
                    "ptp_hits": h,
                })

    def auc_binary(scores, labels):
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels, dtype=int)
        pos, neg = scores[labels == 1], scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        # Pairwise Mann-Whitney AUC with half credit for ties.
        return float((np.sum(pos[:, None] > neg[None, :]) +
                      0.5 * np.sum(pos[:, None] == neg[None, :])) /
                     (len(pos) * len(neg)))

    summary_rows = []
    for key, label in feature_labels.items():
        auc = auc_binary(pooled_scores[key], pooled_labels)
        mean_hits = float(np.mean(hits[key]))
        summary_rows.append({
            "signal": label,
            "mean_hits_top6_satellites": mean_hits,
            "difference_vs_random_0_8": mean_hits - 0.8,
            "pooled_auc": auc,
            "origins_tested": len(hits[key]),
        })
    summary = pd.DataFrame(summary_rows).sort_values(
        ["mean_hits_top6_satellites", "pooled_auc"], ascending=False
    ).reset_index(drop=True)
    per_draw = pd.DataFrame(rows)
    meta = {
        "origins_tested": int(total - start),
        "first_target_date": str(df.iloc[start]["date"]),
        "last_target_date": str(df.iloc[-1]["date"]),
        "random_expected_hits_top6": 0.8,
        "number_level_auc_chance": 0.5,
        "method": "Walk-forward; tại mỗi kỳ chỉ dùng lịch sử trước kỳ mục tiêu. Top 6 được chọn trong 39 vệ tinh.",
        "warning": "AUC gộp và số trùng trung bình là chỉ số mô tả ngoài mẫu; cần kiểm định lặp lại ở giai đoạn độc lập và hiệu chỉnh khi so sánh nhiều tín hiệu."
    }
    return summary, per_draw, meta


def individual_cycle_audit(df, test_draws=500, permutations=999, max_lag=20):
    """
    Family-wise audit for apparent cycles in each number's binary appearance
    series. Permuting whole draw order preserves each six-number draw and each
    number's total count while destroying chronology. The max-statistic across
    all 45 numbers and tested lags controls family-wise false positives.
    This tests serial structure in appearances, not predictive skill.
    """
    test_draws = min(int(test_draws), len(df))
    max_lag = int(max_lag)
    permutations = int(permutations)
    if test_draws <= max_lag + 10:
        raise ValueError("Cần nhiều hơn số kỳ kiểm định cộng khoảng trễ ít nhất 10 kỳ.")
    if permutations < 99:
        raise ValueError("Cần ít nhất 99 lần hoán vị.")

    selected = df.tail(test_draws)
    matrix = np.zeros((len(selected), N_NUMBERS), dtype=np.int8)
    for i, numbers in enumerate(selected["numbers"].tolist()):
        matrix[i, np.asarray(numbers, dtype=int) - 1] = 1

    def correlations(x):
        result = np.zeros((N_NUMBERS, max_lag), dtype=float)
        for lag in range(1, max_lag + 1):
            left = x[:-lag].astype(float)
            right = x[lag:].astype(float)
            left_sd = left.std(axis=0)
            right_sd = right.std(axis=0)
            numerator = ((left - left.mean(axis=0)) *
                         (right - right.mean(axis=0))).mean(axis=0)
            denom = left_sd * right_sd
            result[:, lag - 1] = np.divide(
                numerator, denom, out=np.zeros(N_NUMBERS), where=denom > 1e-12
            )
        return result

    observed_corr = correlations(matrix)
    observed_abs = np.abs(observed_corr)
    observed_max = observed_abs.max(axis=1)
    observed_lag = observed_abs.argmax(axis=1) + 1
    rng = np.random.default_rng(645451)
    null_max = np.empty(permutations, dtype=float)
    null_by_number = np.empty((permutations, N_NUMBERS), dtype=float)
    for b in range(permutations):
        shuffled = matrix[rng.permutation(len(matrix)), :]
        null_abs = np.abs(correlations(shuffled))
        null_by_number[b, :] = null_abs.max(axis=1)
        null_max[b] = null_abs.max()

    # Family-wise adjusted p-values: compare each number to the maximum
    # statistic across all 45 numbers and all tested lags under the null.
    adjusted_p = (1 + np.sum(null_max[:, None] >= observed_max[None, :], axis=0)) / (permutations + 1)
    global_observed = float(observed_max.max())
    global_p = float((1 + np.sum(null_max >= global_observed)) / (permutations + 1))
    counts = matrix.sum(axis=0)
    table = pd.DataFrame({
        "number": np.arange(1, N_NUMBERS + 1),
        "appearances": counts.astype(int),
        "max_abs_autocorrelation": observed_max,
        "lag_at_max": observed_lag.astype(int),
        "autocorrelation_at_max": observed_corr[
            np.arange(N_NUMBERS), observed_lag - 1
        ],
        "familywise_adjusted_p": adjusted_p,
    }).sort_values(["familywise_adjusted_p", "max_abs_autocorrelation"],
                   ascending=[True, False]).reset_index(drop=True)
    return table, {
        "draws_tested": int(test_draws),
        "permutations": int(permutations),
        "max_lag_tested": int(max_lag),
        "global_max_abs_autocorrelation": global_observed,
        "global_familywise_p_value": global_p,
        "numbers_below_0_05_after_familywise_correction": int((adjusted_p < 0.05).sum()),
        "null_method": "Hoán vị nguyên kỳ quay; giữ nguyên bộ 6 số mỗi kỳ và tần suất biên của 45 số.",
        "interpretation": (
            "Có dấu hiệu phụ thuộc thời gian cần được xác minh trên giai đoạn độc lập; "
            "chưa phải bằng chứng về khả năng dự báo."
            if global_p < 0.05 else
            "Chưa thấy bằng chứng về tự tương quan chuỗi xuất hiện sau hiệu chỉnh 45 số và nhiều độ trễ."
        )
    }

def black_hole_snapshot(history, half_life=80, core_count=3):
    """
    Exploratory statistical black-hole analogue.
    Core bodies are selected by combined mass and co-occurrence centrality.
    Pull is measured from shrunk pair affinity to the core; the event horizon
    is a relative percentile boundary, not a physical boundary or probability.
    """
    if len(history) < 40:
        raise ValueError("Cần tối thiểu 40 kỳ để dựng mô hình hố đen.")
    snap = universe_snapshot(history, half_life)
    _, _, _, affinity = cosmic_scores(history, half_life)
    core_count = int(np.clip(core_count, 1, 6))
    core_score = zscore(snap["mass_score"]) + zscore(snap["gravity_centrality"])
    core_idx = np.argsort(core_score)[-core_count:]
    core_numbers = (core_idx + 1).tolist()

    # Average shrunk association to the core; exclude self-links.
    pull = np.zeros(N_NUMBERS, dtype=float)
    for i in range(N_NUMBERS):
        valid = [j for j in core_idx if j != i]
        pull[i] = float(np.mean(affinity[i, valid])) if valid else 0.0
    # A core member is part of the core by definition.
    pull[core_idx] = np.maximum(pull[core_idx], np.max(pull) if len(pull) else 0.0)
    pull_z = zscore(pull)

    state = snap[["momentum", "frequency", "gravity_centrality"]].to_numpy(dtype=float)
    core_state = state[core_idx]
    distances = np.sqrt(((state[:, None, :] - core_state[None, :, :]) ** 2).sum(axis=2))
    distance = distances.min(axis=1)
    proximity = -zscore(distance)
    influence_score = 0.65 * pull_z + 0.35 * proximity

    noncore = np.array([i for i in range(N_NUMBERS) if i not in set(core_idx)], dtype=int)
    positive_pull = pull[noncore]
    horizon = float(np.quantile(positive_pull, 0.90)) if len(positive_pull) else 0.0
    influence_zone = float(np.quantile(positive_pull, 0.75)) if len(positive_pull) else 0.0

    out = snap.copy()
    out["black_hole_core"] = out["number"].isin(core_numbers)
    out["black_hole_pull"] = pull
    out["black_hole_distance"] = distance
    out["black_hole_influence_score"] = influence_score
    out["event_horizon_threshold"] = horizon
    out["black_hole_status"] = np.select(
        [out["black_hole_core"], pull >= horizon, pull >= influence_zone],
        ["BLACK_HOLE_CORE", "EVENT_HORIZON_ZONE", "INFLUENCE_ZONE"],
        default="OUTSIDE_INFLUENCE"
    )
    return out.sort_values(["black_hole_core", "black_hole_influence_score"],
                           ascending=[False, False]).reset_index(drop=True), core_numbers, horizon


def black_hole_backtest(df, test_draws=150, half_life=80, core_count=3):
    """Walk-forward test: top six non-core satellites by black-hole pull vs random six."""
    total = len(df)
    start = max(100, total - int(test_draws))
    if start >= total:
        return pd.DataFrame(), {}
    rows = []
    for t in range(start, total):
        history = df.loc[:t-1, "numbers"].tolist()
        model, core_numbers, horizon = black_hole_snapshot(history, half_life, core_count)
        satellites = model[~model["black_hole_core"]].sort_values(
            ["black_hole_influence_score", "black_hole_pull"], ascending=False
        )
        chosen = set(satellites.head(6)["number"].astype(int))
        rng = np.random.default_rng(6459000 + t)
        random_pick = set(rng.choice(satellites["number"].to_numpy(), size=6, replace=False).astype(int))
        actual = set(int(n) for n in df.iloc[t]["numbers"])
        rows.append({
            "origin_date": str(df.iloc[t-1]["date"]),
            "target_date": str(df.iloc[t]["date"]),
            "black_hole_core": " ".join(f"{n:02d}" for n in sorted(core_numbers)),
            "black_hole_pick": " ".join(f"{n:02d}" for n in sorted(chosen)),
            "black_hole_hits": len(chosen & actual),
            "random_pick": " ".join(f"{n:02d}" for n in sorted(random_pick)),
            "random_hits": len(random_pick & actual),
            "event_horizon_threshold": horizon,
        })
    result = pd.DataFrame(rows)
    diff = result["black_hole_hits"] - result["random_hits"]
    summary = {
        "test_draws": int(len(result)),
        "black_hole_mean_hits": float(result["black_hole_hits"].mean()),
        "random_mean_hits": float(result["random_hits"].mean()),
        "random_theoretical_mean_hits": 0.8,
        "mean_hit_difference": float(diff.mean()),
        "positive_difference_rate": float((diff > 0).mean()),
        "black_hole_3plus_rate": float((result["black_hole_hits"] >= 3).mean()),
        "black_hole_exact_6_rate": float((result["black_hole_hits"] == 6).mean()),
    }
    return result, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    ap.add_argument("--test-draws", type=int, default=300)
    ap.add_argument("--half-life", type=float, default=80)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    print("Đang tải dữ liệu:", args.url)
    df = load_draws(args.url)
    backtest, summary = evaluate(df, args.test_draws, args.half_life)
    universe = formation_forecast(df["numbers"].tolist(), args.half_life)
    formation_test, formation_summary = formation_backtest(df, args.test_draws, args.half_life)
    summary.update(formation_summary)

    df.drop(columns=["numbers"]).to_csv(OUT / "draw_history.csv", index=False, encoding="utf-8-sig")
    backtest.to_csv(OUT / "walk_forward_backtest.csv", index=False, encoding="utf-8-sig")
    universe.to_csv(OUT / "current_universe.csv", index=False, encoding="utf-8-sig")
    formation_test.to_csv(OUT / "planet_formation_backtest.csv", index=False, encoding="utf-8-sig")
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== COSMIC 2.0 - KIỂM ĐỊNH CHỌN 6 ===")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    print("\n=== 6 HÀNH TINH HIỆN TẠI ===")
    print(universe.head(6).to_string(index=False))
    print("\n=== VỆ TINH CÓ TRIỂN VỌNG HÌNH THÀNH HÀNH TINH ===")
    print(universe[universe["rank"] > 6].sort_values("formation_score", ascending=False).head(12).to_string(index=False))
    print("\nĐã lưu báo cáo trong:", OUT.resolve())
    print("Formation score là điểm xếp hạng nghiên cứu, không phải xác suất trúng Vietlott.")
    print("Mô hình không làm thay đổi xác suất toán học của một kỳ quay công bằng.")


def planetary_universe(history, half_life=80):
    """
    Build the live 6-planet / 39-satellite system from the latest draw.
    The six numbers in the most recent draw are always the active planets.
    All other numbers are satellites, ordered by the formation research score.
    Previous-draw planets that are no longer active are marked FORMER_PLANET.
    """
    if not history:
        raise ValueError("Cần ít nhất một kỳ quay để dựng hệ hành tinh.")

    # Keep the existing statistical engine for satellite mass and formation scores.
    scored = formation_forecast(history, half_life).copy()
    latest_planets = [int(n) for n in history[-1]]
    if len(set(latest_planets)) != PICK or any(n < 1 or n > N_NUMBERS for n in latest_planets):
        raise ValueError("Kỳ quay gần nhất phải có đúng 6 số khác nhau trong khoảng 1-45.")
    previous_planets = set(int(n) for n in history[-2]) if len(history) >= 2 else set()
    active = set(latest_planets)

    # Count consecutive draws in which each current planet has appeared.
    streaks = {}
    for n in latest_planets:
        streak = 0
        for draw in reversed(history):
            if n in set(int(x) for x in draw):
                streak += 1
            else:
                break
        streaks[n] = streak

    scored["previous_planet"] = scored["number"].isin(previous_planets)
    scored["planet_age"] = scored["number"].map(streaks).fillna(0).astype(int)
    scored["planetary_status"] = np.where(
        scored["number"].isin(active), "PLANET",
        np.where(scored["number"].isin(previous_planets), "FORMER_PLANET", "SATELLITE")
    )

    # The actual latest draw defines the planets. Their display order follows the
    # sorted draw data; satellites are ordered by formation score, not called predictions.
    planet_rows = scored[scored["number"].isin(active)].copy()
    planet_order = {n: i + 1 for i, n in enumerate(latest_planets)}
    planet_rows["rank"] = planet_rows["number"].map(planet_order).astype(int)
    planet_rows["status"] = "PLANET"
    planet_rows["candidate_status"] = "ACTIVE_PLANET"

    satellite_rows = scored[~scored["number"].isin(active)].copy()
    satellite_rows = satellite_rows.sort_values(
        ["ptp_score", "mass_score", "number"], ascending=[False, False, True]
    ).reset_index(drop=True)
    satellite_rows["ptp_rank"] = np.arange(1, len(satellite_rows) + 1)
    satellite_rows["formation_rank"] = satellite_rows["ptp_rank"]
    satellite_rows["rank"] = np.arange(7, N_NUMBERS + 1)
    planet_rows["ptp_rank"] = 0
    satellite_rows["status"] = "SATELLITE"
    satellite_rows.loc[satellite_rows["planetary_status"] == "FORMER_PLANET", "status"] = "FORMER_PLANET"

    result = pd.concat([planet_rows, satellite_rows], ignore_index=True)
    result["rank"] = result["rank"].astype(int)

    # Planet Rebirth: preserve each number's historical identity and evaluate
    # whether a former planet is rebuilding momentum/gravitational links.
    prior_numbers = set(
        int(n) for draw in history[:-1] for n in draw
    )
    result["has_been_planet_before"] = result["number"].isin(prior_numbers)
    result["former_planet"] = (
        result["has_been_planet_before"] & ~result["number"].isin(active)
    )
    result["last_seen_gap"] = result["draws_since_seen"].astype(int)

    # Rebirth score emphasizes current kinetic signals and co-occurrence gravity.
    # All components are standardized research indicators, not probabilities.
    result["rebirth_score"] = (
        0.25 * result["ptp_momentum_component"] +
        0.20 * result["ptp_gravity_component"] +
        0.18 * result["ptp_acceleration_component"] +
        0.12 * result["ptp_frequency_component"] +
        0.10 * zscore(result["mass_score"]) +
        0.15 * result["ptp_black_hole_component"]
    )
    result["rebirth_status"] = np.select(
        [
            result["number"].isin(active),
            result["former_planet"] & (result["rebirth_score"] >= 0.35),
            (result["rank"] > 6) & (result["ptp_momentum_component"] >= 0.35) &
                (result["ptp_acceleration_component"] > 0),
            result["rank"] > 6,
        ],
        ["ACTIVE_PLANET", "REBIRTH_CANDIDATE", "RISING_SATELLITE", "DORMANT_OR_STABLE"],
        default="SATELLITE"
    )
    result["rebirth_rank"] = 0
    rebirth_order = result[result["rank"] > 6].sort_values(
        ["rebirth_score", "ptp_score", "number"], ascending=[False, False, True]
    )
    result.loc[rebirth_order.index, "rebirth_rank"] = np.arange(1, len(rebirth_order) + 1)

    return result.sort_values("rank").reset_index(drop=True)


if __name__ == "__main__":
    main()
