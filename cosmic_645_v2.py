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

def formation_forecast(history, half_life=80, lookback=30):
    """
    Candidate planet formation score.
    It is a research ranking, NOT a calibrated probability.
    A satellite is promising when it is near top 6, gaining momentum,
    has positive gravitational centrality, and has improved rank recently.
    """
    current = universe_snapshot(history, half_life)
    old_history = history[:-min(lookback, max(1, len(history)//3))]
    if len(old_history) < 40:
        old_history = history[:max(1, len(history)-1)]
    previous = universe_snapshot(old_history, half_life)
    prev_rank = previous.set_index("number")["rank"]
    current["rank_gain"] = current["number"].map(prev_rank) - current["rank"]
    # Lower rank is better. A positive gain means movement toward the six planets.
    current["distance_to_planet"] = np.maximum(current["rank"] - 6, 0)
    # Normalize interpretable ingredients to comparable scales.
    current["formation_score"] = (
        0.40 * zscore(-current["distance_to_planet"]) +
        0.25 * zscore(current["momentum_acceleration"]) +
        0.20 * zscore(current["gravity_centrality"]) +
        0.15 * zscore(current["rank_gain"])
    )
    current["status"] = np.where(current["rank"] <= 6, "PLANET", "SATELLITE")
    current["candidate_status"] = np.select(
        [
            (current["rank"] > 6) & (current["formation_score"] >= 0.75),
            (current["rank"] > 6) & (current["formation_score"] >= 0.0),
        ],
        ["FORMING_CANDIDATE", "WATCH"],
        default="DORMANT"
    )
    return current.sort_values(["rank"]).reset_index(drop=True)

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

if __name__ == "__main__":
    main()
