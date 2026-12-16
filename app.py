import math
import sys
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
LEARNING_LOG = ROOT / "cosmic_learning_log.jsonl"
sys.path.insert(0, str(ROOT))

# Load the engine explicitly from this app's directory. This avoids accidentally
# importing a different module with the same name from the Python path.
import importlib.util
ENGINE_PATH = ROOT / "cosmic_645_v2.py"
if not ENGINE_PATH.is_file():
    st.error(f"Không tìm thấy tệp bộ máy COSMIC: {ENGINE_PATH}")
    st.stop()

_ENGINE_SPEC = importlib.util.spec_from_file_location("cosmic_645_v2", ENGINE_PATH)
if _ENGINE_SPEC is None or _ENGINE_SPEC.loader is None:
    st.error(f"Không thể khởi tạo bộ nạp mô-đun: {ENGINE_PATH}")
    st.stop()

cosmic_engine = importlib.util.module_from_spec(_ENGINE_SPEC)
sys.modules["cosmic_645_v2"] = cosmic_engine
try:
    _ENGINE_SPEC.loader.exec_module(cosmic_engine)
except Exception as exc:
    st.error(f"Lỗi khi nạp cosmic_645_v2.py: {type(exc).__name__}: {exc}")
    st.exception(exc)
    st.stop()

# Resolve the public engine API explicitly so a missing function is reported
# as a clear app-side diagnostic rather than a generic ImportError.
_ENGINE_EXPORTS = (
    "URL", "load_draws", "planetary_universe", "evaluate", "formation_backtest",
    "planet_transition_backtest", "self_learning_backtest", "orbit_trajectory",
    "orbit_randomness_audit", "individual_cycle_audit", "signal_predictive_audit",
    "adaptive_next_draw_backtest", "adaptive_next_draw_forecast", "black_hole_snapshot", "black_hole_backtest",
)
_missing_exports = [name for name in _ENGINE_EXPORTS if not hasattr(cosmic_engine, name)]
if _missing_exports:
    st.error("Bộ máy COSMIC thiếu thành phần: " + ", ".join(_missing_exports))
    st.stop()

(
    URL, load_draws, planetary_universe, evaluate, formation_backtest,
    planet_transition_backtest, self_learning_backtest, orbit_trajectory,
    orbit_randomness_audit, individual_cycle_audit, signal_predictive_audit,
    adaptive_next_draw_backtest, adaptive_next_draw_forecast, black_hole_snapshot, black_hole_backtest,
) = (getattr(cosmic_engine, name) for name in _ENGINE_EXPORTS)

st.set_page_config(
    page_title="COSMIC 6/45",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
.cosmic-sub {color: #9aa4b2; letter-spacing: .12em; font-size: .76rem;}
.metric-card {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 14px 16px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=300, show_spinner=False)
def get_data(source_url):
    return load_draws(source_url)

@st.cache_data(ttl=3600, show_spinner=False)
def get_adaptive_forecast_cached(draw_records, half_life):
    forecast_input = pd.DataFrame([
        {"date": date, "id": draw_id, "numbers": list(numbers)}
        for date, draw_id, numbers in draw_records
    ])
    return adaptive_next_draw_forecast(forecast_input, half_life=half_life, train_window=200, ridge_alpha=30.0)


import json
from datetime import datetime, timezone

LEARNING_LOG = ROOT / "cosmic_learning_log.jsonl"

def read_learning_log():
    if not LEARNING_LOG.exists(): return []
    out = []
    try:
        for line in LEARNING_LOG.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                if isinstance(row, dict) and row.get("record_id"): out.append(row)
            except json.JSONDecodeError: pass
    except OSError: pass
    return out

def write_learning_log(rows):
    tmp = LEARNING_LOG.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    tmp.replace(LEARNING_LOG)

def update_learning_log(draws, universe, half_life):
    # Event-sourced ledger: forecast events are immutable; outcomes are new events.
    rows = read_learning_log()
    forecast_events = [r for r in rows if r.get("record_type", "forecast") == "forecast"]
    evaluated = {r.get("forecast_record_id") for r in rows if r.get("record_type") == "evaluation"}
    ids = draws["id"].astype(str).tolist()
    for i in range(len(ids) - 1):
        source_id = ids[i]
        for forecast in forecast_events:
            if str(forecast.get("source_draw_id")) != source_id: continue
            if forecast.get("forecast_record_id", forecast.get("record_id")) in evaluated: continue
            actual = [int(n) for n in draws.iloc[i + 1]["numbers"]]
            rows.append({"record_type":"evaluation", "record_id":f"evaluation|{forecast.get('forecast_record_id', forecast.get('record_id'))}", "forecast_record_id":forecast.get("forecast_record_id", forecast.get("record_id")), "source_draw_id":source_id, "actual_draw_id":ids[i+1], "actual_date":str(draws.iloc[i+1]["date"]), "actual_numbers":actual, "hits_top6":len(set(forecast.get("predicted_top6", [])).intersection(actual)), "evaluated_at_utc":datetime.now(timezone.utc).isoformat()})
            evaluated.add(forecast.get("forecast_record_id", forecast.get("record_id")))
    source_id = str(draws.iloc[-1]["id"])
    rid = f"{source_id}|half-life={int(half_life)}|model=cosmic-ptp-2"
    if not any(r.get("record_id") == rid for r in forecast_events):
        ordered = universe.sort_values(["ptp_score", "rebirth_score", "mass_score", "number"], ascending=[False, False, False, True])
        cols = [c for c in ["number", "rank", "status", "planetary_status", "ptp_rank", "ptp_score", "rebirth_score", "ptp_momentum_component", "ptp_frequency_component", "ptp_cycle_component", "ptp_gravity_component", "ptp_acceleration_component", "ptp_black_hole_component", "draws_since_seen", "mass_score", "gravity_centrality", "momentum", "momentum_acceleration", "frequency"] if c in ordered.columns]
        snapshot = ordered[cols].replace({np.nan: None}).to_dict("records")
        rows.append({"record_type":"forecast", "record_id":rid, "forecast_record_id":rid, "model_version":"cosmic-ptp-2", "created_at_utc":datetime.now(timezone.utc).isoformat(), "source_draw_id":source_id, "source_date":str(draws.iloc[-1]["date"]), "half_life":int(half_life), "input_draw_count":int(len(draws)), "predicted_top6":[int(n) for n in ordered[ordered["rank"] > 6].head(6)["number"]], "ranked_universe":snapshot})
    write_learning_log(rows)
    return rows

def orbit_figure(universe):
    df = universe.copy()
    # Inner orbit for the six planets; outer rings for satellites.
    angle = (df["number"].to_numpy() * 2.399963229728653) % (2 * math.pi)
    radius = np.where(
        df["rank"].to_numpy() <= 6,
        1.0 + (df["rank"].to_numpy() - 1) * 0.055,
        2.0 + ((df["rank"].to_numpy() - 7) / 38.0) * 2.3
    )
    df["x"] = radius * np.cos(angle)
    df["y"] = radius * np.sin(angle)
    planets = df[df["rank"] <= 6]
    satellites = df[df["rank"] > 6]
    fig = go.Figure()
    # Orbital guides
    for r in [1.15, 2.0, 3.0, 4.3]:
        theta = np.linspace(0, 2*np.pi, 240)
        fig.add_trace(go.Scatter(
            x=r*np.cos(theta), y=r*np.sin(theta), mode="lines",
            line=dict(color="rgba(130,150,180,.18)", width=1),
            hoverinfo="skip", showlegend=False
        ))
    fig.add_trace(go.Scatter(
        x=satellites["x"], y=satellites["y"], mode="markers+text",
        text=satellites["number"].astype(str), textposition="top center",
        name="39 vệ tinh",
        marker=dict(size=11, color=satellites["mass_score"],
                    colorscale="Blues", showscale=True,
                    colorbar=dict(title="Khối lượng")),
        customdata=np.stack([satellites["rank"], satellites["formation_score"],
                             satellites["candidate_status"]], axis=-1),
        hovertemplate="Số %{text}<br>Hạng %{customdata[0]}<br>Formation %{customdata[1]:.3f}<br>%{customdata[2]}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=planets["x"], y=planets["y"], mode="markers+text",
        text=planets["number"].astype(str), textposition="top center",
        name="6 hành tinh",
        marker=dict(size=22, color="#F5B942", line=dict(color="#FFF0B3", width=2)),
        customdata=np.stack([planets["rank"], planets["mass_score"]], axis=-1),
        hovertemplate="Hành tinh %{text}<br>Hạng %{customdata[0]}<br>Khối lượng %{customdata[1]:.3f}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers+text", text=["MẶT TRỜI ẢO"],
        textposition="bottom center", name="Mặt trời ảo",
        marker=dict(size=30, color="#F97316", symbol="star",
                    line=dict(color="#FED7AA", width=2)),
        hoverinfo="skip"
    ))
    fig.update_layout(
        height=650, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=20,b=10),
        legend=dict(orientation="h", y=1.02),
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False),
    )
    return fig

st.title("🌌 COSMIC 6/45")
st.markdown('<div class="cosmic-sub">MÔ HÌNH VŨ TRỤ SỐ · PHÂN TÍCH THỐNG KÊ THỰC NGHIỆM</div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.header("Cài đặt phân tích")
    source_url = st.text_input("Nguồn dữ liệu JSONL", value=URL)
    half_life = st.slider("Chu kỳ suy giảm (half-life)", 20, 200, 80, 5)
    st.caption("Half-life nhỏ ưu tiên các kỳ gần đây hơn.")
    if st.button("🔄 Cập nhật dữ liệu ngay", use_container_width=True):
        get_data.clear()
        st.session_state["refresh_now"] = True
    st.divider()
    st.caption("Nguồn dữ liệu được tải từ GitHub khi cập nhật hoặc khi cache hết hạn.")

try:
    with st.spinner("Đang tải và phân tích dữ liệu Vietlott..."):
        draws = get_data(source_url)
        history = draws["numbers"].tolist()
        universe = planetary_universe(history, half_life)
        learning_records = update_learning_log(draws, universe, half_life)
except Exception as exc:
    st.error("Không tải được dữ liệu. Hãy kiểm tra kết nối Internet hoặc đường dẫn nguồn.")
    st.code(str(exc))
    st.stop()

latest_date = str(draws.iloc[-1]["date"])
latest_id = str(draws.iloc[-1]["id"])
planets = universe[universe["rank"] <= 6].copy()
satellites = universe[universe["rank"] > 6].copy()
candidates = satellites[(satellites["ptp_score"] >= 0.50) | ((satellites["planetary_status"] == "FORMER_PLANET") & (satellites["rebirth_score"] >= 0.35))].sort_values(["ptp_score", "rebirth_score", "mass_score", "number"], ascending=[False, False, False, True]).copy()
watchlist = satellites[(satellites["ptp_score"] >= 0.00) & (satellites["ptp_score"] < 0.50)].sort_values("ptp_score", ascending=False).copy()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Số kỳ dữ liệu", f"{len(draws):,}")
m2.metric("Kỳ mới nhất", latest_date or "Không rõ")
m3.metric("Hành tinh", "6")
m4.metric("Vệ tinh", "39")

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "🌌 Bản đồ vũ trụ", "🪐 Hình thành hành tinh", "📚 Lịch sử", "🧪 Kiểm định mô hình", "🧠 Tự học & tự đánh giá", "🛰️ Quỹ đạo & động lực học", "🕳️ Hố đen & vùng ảnh hưởng", "🧠 Nhật ký học tập", "🔬 Hồ sơ 45 con số"
])

with tab1:
    st.subheader("Bản đồ 45 thiên thể")
    st.caption(f"Kỳ dữ liệu mới nhất: {latest_date} · Mã kỳ: {latest_id}")
    st.plotly_chart(orbit_figure(universe), use_container_width=True)
    st.subheader("Sáu hành tinh — kết quả kỳ quay gần nhất")
    pcols = st.columns(6)
    for i, (_, row) in enumerate(planets.iterrows()):
        pcols[i].metric(f"Hành tinh {int(row['rank'])}", f"{int(row['number']):02d}",
                        f"Tồn tại {int(row['planet_age'])} kỳ")
    with st.expander("Xem bảng đầy đủ 45 thiên thể"):
        st.dataframe(universe[[
            "rank", "number", "status", "planetary_status", "planet_age",
            "mass_score", "frequency", "momentum", "momentum_acceleration",
            "gravity_centrality", "formation_score", "formation_rank", "candidate_status",
            "former_planet", "rebirth_score", "rebirth_rank", "rebirth_status", "last_seen_gap"
        ]], use_container_width=True, hide_index=True)
    st.download_button("Tải bảng 45 thiên thể (CSV)",
                       universe.to_csv(index=False).encode("utf-8-sig"),
                       "cosmic_current_universe.csv", "text/csv")

with tab2:
    st.subheader("🔭 Dự báo hình thành hành tinh — kỳ quay kế tiếp")
    st.caption("Số lượng ứng viên không cố định ở 6. Danh sách gồm các vệ tinh vượt ngưỡng tín hiệu hình thành và cựu hành tinh có tín hiệu tái sinh mạnh. Sáu hành tinh chính thức chỉ được xác nhận sau khi cập nhật kết quả kỳ mới.")
    k1, k2, k3 = st.columns(3)
    k1.metric("Ứng viên tín hiệu mạnh", len(candidates))
    k2.metric("Đang theo dõi", len(watchlist))
    k3.metric("Hành tinh chính thức", 6, help="Lấy từ 6 số của kỳ quay mới nhất.")
    # Adaptive all-45 ranking, trained only on completed outcomes.
    try:
        draw_records = tuple(
            (str(row["date"]), str(row["id"]), tuple(int(n) for n in row["numbers"]))
            for _, row in draws.iterrows()
        )
        with st.spinner("Đang học trọng số từ các kỳ đã hoàn tất để xếp hạng kỳ tiếp theo..."):
            adaptive_live, adaptive_live_weights, adaptive_live_meta = get_adaptive_forecast_cached(
                draw_records, int(half_life)
            )
        st.markdown("#### Dự báo thích nghi cho kỳ kế tiếp — toàn bộ 45 số")
        st.caption(
            f"Học từ {adaptive_live_meta['training_origins']} kết quả kế tiếp đã hoàn tất; "
            f"dữ liệu đầu vào mới nhất: kỳ {adaptive_live_meta['source_draw_id']} ({adaptive_live_meta['source_date']}). "
            "Đây là thứ hạng nghiên cứu, không phải xác suất trúng."
        )
        top_live = adaptive_live.head(15).copy()
        top_live["number"] = top_live["number"].map(lambda n: f"{int(n):02d}")
        st.dataframe(top_live[[
            "adaptive_rank", "number", "adaptive_score", "ptp_rank_all45",
            "ptp_score_all45", "planetary_status", "rebirth_status",
            "draws_since_seen", "mass_score", "gravity_centrality",
            "forecast_group"
        ]].rename(columns={
            "adaptive_rank": "Hạng thích nghi", "number": "Số",
            "adaptive_score": "Điểm thích nghi", "ptp_rank_all45": "Hạng PTP",
            "ptp_score_all45": "Điểm PTP", "planetary_status": "Trạng thái",
            "rebirth_status": "Tái sinh", "draws_since_seen": "Số kỳ vắng",
            "mass_score": "Khối lượng", "gravity_centrality": "Liên kết",
            "forecast_group": "Nhóm dự báo"
        }), use_container_width=True, hide_index=True)
        with st.expander("Xem trọng số mô hình thích nghi"):
            st.json(adaptive_live_weights)
        st.warning(adaptive_live_meta["warning"])
        st.download_button(
            "Tải bảng xếp hạng thích nghi toàn bộ 45 số (CSV)",
            adaptive_live.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_adaptive_next_draw_ranking.csv",
            "text/csv"
        )
    except Exception as exc:
        st.error(f"Chưa thể tạo dự báo thích nghi cho kỳ kế tiếp: {exc}")

    if not candidates.empty:
        st.markdown("#### Nhóm có tín hiệu hình thành mạnh")
        strong = candidates[[
            "number", "ptp_rank", "ptp_score", "rebirth_score",
            "ptp_momentum_component", "ptp_frequency_component",
            "ptp_cycle_component", "ptp_gravity_component",
            "ptp_acceleration_component", "ptp_black_hole_component", "planetary_status",
            "rebirth_status", "candidate_status"
        ]].rename(columns={
            "number": "Số ứng viên", "ptp_rank": "Hạng PTP",
            "ptp_score": "Điểm hình thành", "rebirth_score": "Điểm tái sinh",
            "ptp_momentum_component": "Động lượng",
            "ptp_frequency_component": "Tần suất dài hạn",
            "ptp_cycle_component": "Chu kỳ vắng mặt",
            "ptp_gravity_component": "Lực hút liên kết",
            "ptp_acceleration_component": "Gia tốc", "ptp_black_hole_component": "Ảnh hưởng hố đen",
            "planetary_status": "Trạng thái hiện tại",
            "rebirth_status": "Trạng thái tái sinh",
            "candidate_status": "Cấp tín hiệu"
        })
        st.dataframe(strong.style.format({
            "Điểm hình thành": "{:.3f}", "Điểm tái sinh": "{:.3f}",
            "Động lượng": "{:.3f}", "Tần suất dài hạn": "{:.3f}",
            "Chu kỳ vắng mặt": "{:.3f}", "Lực hút liên kết": "{:.3f}",
            "Gia tốc": "{:.3f}", "Ảnh hưởng hố đen": "{:.3f}"
        }), use_container_width=True, hide_index=True)
        st.download_button("Tải danh sách ứng viên hình thành (CSV)",
            strong.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_planet_formation_candidates.csv", "text/csv")
    else:
        st.info("Hiện chưa có vệ tinh nào vượt ngưỡng tín hiệu mạnh. Điều này không có nghĩa kỳ tới không có hành tinh mới.")
    if not watchlist.empty:
        with st.expander(f"Nhóm theo dõi — {len(watchlist)} vệ tinh"):
            st.dataframe(watchlist[[
                "number", "ptp_rank", "ptp_score", "rebirth_score",
                "planetary_status", "rebirth_status", "candidate_status"
            ]].rename(columns={
                "number": "Số", "ptp_rank": "Hạng PTP",
                "ptp_score": "Điểm PTP", "rebirth_score": "Điểm tái sinh",
                "planetary_status": "Trạng thái hiện tại",
                "rebirth_status": "Trạng thái tái sinh",
                "candidate_status": "Cấp tín hiệu"
            }).style.format({"Điểm PTP": "{:.3f}", "Điểm tái sinh": "{:.3f}"}),
                use_container_width=True, hide_index=True)
    st.divider()
    st.subheader("Planet Transition Predictor — toàn bộ 39 vệ tinh")
    st.caption("PTP tích hợp sáu yếu tố: động lượng 22%, tần suất dài hạn 17%, chu kỳ vắng mặt 13%, lực hút đồng xuất hiện 18%, gia tốc 15%, ảnh hưởng hố đen 15%. Đây là điểm nghiên cứu, không phải xác suất.")
    display = satellites[[
        "number", "ptp_rank", "planetary_status", "ptp_score",
        "ptp_momentum_component", "ptp_frequency_component", "ptp_cycle_component",
        "ptp_gravity_component", "ptp_acceleration_component", "ptp_black_hole_component", "draws_since_seen",
        "candidate_status"
    ]].rename(columns={
        "number": "Số", "ptp_rank": "Hạng PTP",
        "planetary_status": "Trạng thái hành tinh", "ptp_score": "Điểm PTP",
        "ptp_momentum_component": "Động lượng", "ptp_frequency_component": "Tần suất dài hạn",
        "ptp_cycle_component": "Chu kỳ vắng mặt", "ptp_gravity_component": "Liên kết đồng xuất hiện",
        "ptp_acceleration_component": "Gia tốc động lượng", "ptp_black_hole_component": "Ảnh hưởng hố đen", "draws_since_seen": "Số kỳ vắng mặt",
        "candidate_status": "Cấp tín hiệu"
    })
    st.dataframe(display.style.format({
        "Điểm PTP": "{:.3f}", "Động lượng": "{:.3f}", "Tần suất dài hạn": "{:.3f}",
        "Chu kỳ vắng mặt": "{:.3f}", "Liên kết đồng xuất hiện": "{:.3f}",
        "Gia tốc động lượng": "{:.3f}", "Ảnh hưởng hố đen": "{:.3f}"
    }), use_container_width=True, hide_index=True)
    st.info("Khi có kết quả mới, đúng 6 số thực tế chuyển thành hành tinh. Danh sách ứng viên được tính lại; không có giới hạn cứng 6 ứng viên.")
    st.divider()
    st.subheader("♻️ Planet Rebirth — Radar tái sinh hành tinh")
    st.caption("Các cựu hành tinh giữ lịch sử riêng và có thể quay lại nhóm ứng viên khi động lượng, lực liên kết và gia tốc tăng trở lại.")
    rebirth = satellites.sort_values(["rebirth_score", "ptp_score", "number"], ascending=[False, False, True]).head(15).copy()
    rebirth_display = rebirth[[
        "number", "rebirth_rank", "former_planet", "rebirth_score",
        "ptp_momentum_component", "ptp_gravity_component",
        "ptp_acceleration_component", "last_seen_gap", "rebirth_status"
    ]].rename(columns={
        "number": "Số", "rebirth_rank": "Hạng tái sinh",
        "former_planet": "Từng là hành tinh", "rebirth_score": "Điểm tái sinh",
        "ptp_momentum_component": "Động năng", "ptp_gravity_component": "Lực hút",
        "ptp_acceleration_component": "Gia tốc", "last_seen_gap": "Số kỳ vắng mặt",
        "rebirth_status": "Trạng thái tái sinh"
    })
    st.dataframe(rebirth_display.style.format({
        "Điểm tái sinh": "{:.3f}", "Động năng": "{:.3f}",
        "Lực hút": "{:.3f}", "Gia tốc": "{:.3f}"
    }), use_container_width=True, hide_index=True)
    st.download_button("Tải bảng tái sinh (CSV)",
        rebirth_display.to_csv(index=False).encode("utf-8-sig"),
        "cosmic_planet_rebirth.csv", "text/csv")

with tab3:
    st.subheader("Lịch sử kết quả Power 6/45")
    hist = draws.copy()
    hist["Bộ số"] = hist["numbers"].apply(lambda xs: " - ".join(f"{x:02d}" for x in xs))
    st.dataframe(hist[["date", "id", "Bộ số"]].sort_values("date", ascending=False),
                 use_container_width=True, hide_index=True, height=520)
    st.download_button("Tải lịch sử (CSV)",
                       hist[["date", "id", "Bộ số"]].to_csv(index=False).encode("utf-8-sig"),
                       "cosmic_draw_history.csv", "text/csv")

with tab4:
    st.subheader("Kiểm định thống kê walk-forward")
    st.warning("Phần kiểm định này đánh giá bộ xếp hạng điểm COSMIC trên dữ liệu quá khứ; nó không thay đổi quy tắc 6 hành tinh thực tế là kết quả kỳ gần nhất. Kết quả lịch sử không bảo đảm dự báo kỳ sau.")
    test_draws = st.number_input("Số kỳ dùng để kiểm định", min_value=50,
                                 max_value=min(500, max(50, len(draws)-101)),
                                 value=min(100, max(50, len(draws)-101)), step=25)
    if st.button("▶ Chạy kiểm định", type="primary"):
        try:
            with st.spinner("Đang kiểm định... có thể mất một lúc."):
                backtest, summary = evaluate(draws, int(test_draws), half_life)
                formation_test, formation_summary = formation_backtest(
                    draws, int(test_draws), half_life
                )
                ptp_test, ptp_summary = planet_transition_backtest(
                    draws, int(test_draws), half_life
                )
            st.session_state["backtest_result"] = (backtest, summary, formation_test, formation_summary, ptp_test, ptp_summary)
        except Exception as exc:
            st.error(f"Không thể chạy kiểm định: {exc}")
    if "backtest_result" in st.session_state:
        backtest, summary, formation_test, formation_summary, ptp_test, ptp_summary = st.session_state["backtest_result"]
        a, b, c = st.columns(3)
        a.metric("COSMIC: số trúng trung bình", f"{summary['cosmic_mean_hits']:.3f}")
        b.metric("Tần suất: số trúng trung bình", f"{summary['frequency_mean_hits']:.3f}")
        c.metric("Ngẫu nhiên kỳ vọng", f"{summary['random_expected_hits']:.3f}")
        st.subheader("Kiểm định riêng cho PTP — dự báo kỳ kế tiếp")
        p1, p2, p3 = st.columns(3)
        p1.metric("PTP: số trùng trung bình", f"{ptp_summary.get('ptp_mean_hits', 0):.3f}")
        p2.metric("Chọn ngẫu nhiên: số trùng", f"{ptp_summary.get('random_mean_hits', 0):.3f}")
        p3.metric("Mốc ngẫu nhiên lý thuyết", f"{ptp_summary.get('random_expected_hits', 0.8):.3f}")
        st.caption("Kiểm định cuốn chiếu: ở mỗi kỳ quá khứ, PTP chỉ dùng dữ liệu trước kỳ đó để chọn 6 vệ tinh; sau đó so với kết quả thật của kỳ kế tiếp.")
        st.json({**summary, **formation_summary, **ptp_summary})
        if not ptp_test.empty:
            st.download_button("Tải kết quả kiểm định PTP (CSV)",
                               ptp_test.to_csv(index=False).encode("utf-8-sig"),
                               "cosmic_ptp_backtest.csv", "text/csv")
        st.download_button("Tải kết quả kiểm định (CSV)",
                           backtest.to_csv(index=False).encode("utf-8-sig"),
                           "cosmic_walk_forward_backtest.csv", "text/csv")
    else:
        st.caption("Chưa chạy kiểm định trong phiên này.")


with tab5:
    st.subheader("🧠 COSMIC Self-Learning — Tự đánh giá qua dữ liệu")
    st.markdown(
        "Mỗi mốc kiểm định dựng lại trạng thái vũ trụ chỉ từ dữ liệu đã có tại thời điểm đó. "
        "Nhóm ứng viên có số lượng linh hoạt được so sánh với nhóm ngẫu nhiên cùng kích thước."
    )
    st.info(
        "Đây là kiểm định cuốn chiếu tái dựng từ lịch sử, không phải nhật ký dự báo bất biến "
        "đã được lưu trước mỗi kỳ quay. Trọng số hiện tại chưa tự động thay đổi."
    )
    learning_draws = st.number_input(
        "Số thời điểm lịch sử dùng để đánh giá",
        min_value=50, max_value=min(500, max(50, len(draws)-101)),
        value=min(150, max(50, len(draws)-101)), step=25, key="learning_draws"
    )
    if st.button("🧠 Chạy tự đánh giá 1 / 3 / 5 kỳ", type="primary"):
        try:
            with st.spinner("Đang tái dựng các dự báo quá khứ và đối chiếu kết quả..."):
                learning_test, learning_summary = self_learning_backtest(
                    draws, int(learning_draws), half_life, horizons=(1, 3, 5)
                )
            st.session_state["learning_result"] = (learning_test, learning_summary)
        except Exception as exc:
            st.error(f"Không thể chạy tự đánh giá: {exc}")
    if "learning_result" in st.session_state:
        learning_test, learning_summary = st.session_state["learning_result"]
        if learning_test.empty:
            st.warning("Chưa đủ dữ liệu để đánh giá các mốc 1, 3 và 5 kỳ.")
        else:
            a, b, c = st.columns(3)
            a.metric("Số lần tái dựng", learning_summary["origins_tested"])
            b.metric("Quy mô ứng viên TB", f'{learning_summary["mean_candidate_pool_size"]:.1f}')
            c.metric("PTP Top 6 trúng kỳ kế", f'{learning_summary["mean_ptp_top6_hits_next_draw"]:.3f}')
            st.subheader("Đối chiếu nhóm ứng viên với nhóm ngẫu nhiên cùng quy mô")
            comparison = []
            for h in (1, 3, 5):
                comparison.append({
                    "Khoảng đánh giá": f"{h} kỳ",
                    "Ứng viên: số trùng TB": learning_summary[f"candidate_mean_hits_{h}_draws"],
                    "Ngẫu nhiên cùng quy mô": learning_summary[f"matched_random_mean_hits_{h}_draws"],
                    "Precision ứng viên": learning_summary[f"candidate_precision_{h}_draws"],
                    "Recall ứng viên": learning_summary[f"candidate_recall_{h}_draws"],
                })
            st.dataframe(pd.DataFrame(comparison).style.format({
                "Ứng viên: số trùng TB": "{:.3f}",
                "Ngẫu nhiên cùng quy mô": "{:.3f}",
                "Precision ứng viên": "{:.1%}",
                "Recall ứng viên": "{:.1%}",
            }), use_container_width=True, hide_index=True)
            st.caption(
                "Số trùng ở mốc 3/5 kỳ là số ứng viên xuất hiện ít nhất một lần trong toàn bộ khoảng đó. "
                "Precision = số ứng viên xuất hiện / quy mô nhóm; Recall = số ứng viên xuất hiện / "
                "tổng số khác nhau đã quay trong khoảng. Đây không phải xác suất trúng."
            )
            st.metric("Mốc ngẫu nhiên lý thuyết cho bộ 6 số", "0,8 số/kỳ")
            st.json(learning_summary)
            st.download_button(
                "Tải nhật ký kiểm định tái dựng (CSV)",
                learning_test.to_csv(index=False).encode("utf-8-sig"),
                "cosmic_self_learning_walk_forward.csv", "text/csv"
            )
    else:
        st.caption("Chưa chạy đánh giá trong phiên này.")



with tab6:
    st.subheader("🛰️ COSMIC ORBITAL DYNAMICS — Tái dựng quỹ đạo thống kê")
    st.markdown(
        "Mỗi điểm trên quỹ đạo là trạng thái thống kê của một con số tại một thời điểm lịch sử. "
        "Trục X là động lượng gần đây; trục Y là tần suất dài hạn. Màu sắc thể hiện lực liên kết "
        "đồng xuất hiện; đường nối các điểm cho thấy hành trình qua thời gian."
    )
    st.warning(
        "Đây là quỹ đạo trong không gian trạng thái dữ liệu, không phải quỹ đạo vật lý. "
        "Ta chỉ công nhận cấu trúc thời gian nếu nó vượt qua kiểm định so với mô hình ngẫu nhiên."
    )
    oc1, oc2 = st.columns([1, 2])
    with oc1:
        orbit_number = st.selectbox("Chọn thiên thể", list(range(1, 46)), index=0, format_func=lambda n: f"{n:02d}")
        orbit_points = st.slider("Số điểm lịch sử hiển thị", 50, min(500, max(50, len(draws)-40)), min(200, max(50, len(draws)-40)), 25)
    with oc2:
        st.caption("Mỗi điểm chỉ sử dụng dữ liệu đã có trước thời điểm được tái dựng; không dùng kết quả tương lai.")
    try:
        trajectory = orbit_trajectory(draws, orbit_number, half_life, orbit_points)
        fig_orbit = go.Figure()
        fig_orbit.add_trace(go.Scatter(
            x=trajectory["x_orbit"], y=trajectory["y_orbit"],
            mode="lines+markers",
            line=dict(width=1.5, color="rgba(100,180,255,.65)"),
            marker=dict(
                size=8, color=trajectory["gravity_state"],
                colorscale="Viridis", showscale=True,
                colorbar=dict(title="Liên kết")
            ),
            customdata=trajectory[[
                "date", "acceleration_state", "draws_since_seen", "mass_state"
            ]].to_numpy(),
            hovertemplate=(
                "Ngày: %{customdata[0]}<br>Động lượng: %{x:.3f}"
                "<br>Tần suất: %{y:.3f}<br>Gia tốc: %{customdata[1]:.3f}"
                "<br>Kỳ vắng mặt: %{customdata[2]}"
                "<br>Khối lượng: %{customdata[3]:.3f}<extra></extra>"
            ),
            name=f"Quỹ đạo số {orbit_number:02d}"
        ))
        if not trajectory.empty:
            last = trajectory.iloc[-1]
            fig_orbit.add_trace(go.Scatter(
                x=[last["x_orbit"]], y=[last["y_orbit"]],
                mode="markers+text", text=[f"SỐ {orbit_number:02d}"],
                textposition="top center",
                marker=dict(size=15, symbol="star", color="#F5B942"),
                name="Trạng thái hiện tại"
            ))
        fig_orbit.update_layout(
            height=560, template="plotly_dark",
            xaxis_title="Động lượng gần đây (chuẩn hóa)",
            yaxis_title="Tần suất dài hạn (chuẩn hóa)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=25, b=20),
        )
        st.plotly_chart(fig_orbit, use_container_width=True)
        st.dataframe(trajectory.tail(20).sort_values("origin_index", ascending=False),
                     use_container_width=True, hide_index=True)
        st.download_button(
            "Tải quỹ đạo số đang chọn (CSV)",
            trajectory.to_csv(index=False).encode("utf-8-sig"),
            f"cosmic_orbit_{orbit_number:02d}.csv", "text/csv"
        )
    except Exception as exc:
        st.error(f"Không dựng được quỹ đạo: {exc}")

    st.divider()
    st.subheader("🔬 Kiểm định xem quỹ đạo thời gian có thực sự khác ngẫu nhiên?")
    st.write(
        "So sánh mức trùng lặp giữa các kỳ cách nhau 1–5 bước với phân phối thu được "
        "khi hoán vị thứ tự nguyên vẹn của các kỳ quay. Cách này giữ nguyên sáu số trong "
        "từng kỳ và tần suất từng số, nhưng phá vỡ thứ tự thời gian."
    )
    audit_n = st.slider("Số kỳ gần nhất đưa vào kiểm định", 100, min(1000, max(100, len(draws))), min(300, max(100, len(draws))), 50, key="orbit_audit_n")
    audit_perm = st.select_slider("Số lần hoán vị", options=[99, 199, 399, 799], value=399)
    if st.button("▶ Kiểm định quỹ đạo thời gian", type="primary"):
        try:
            with st.spinner("Đang so sánh dữ liệu thật với các chuỗi hoán vị..."):
                audit_table, audit_summary = orbit_randomness_audit(
                    draws, int(audit_n), int(audit_perm), max_lag=5
                )
            st.session_state["orbit_audit_result"] = (audit_table, audit_summary)
        except Exception as exc:
            st.error(f"Không thể kiểm định: {exc}")
    if "orbit_audit_result" in st.session_state:
        audit_table, audit_summary = st.session_state["orbit_audit_result"]
        st.metric("Permutation p-value", f'{audit_summary["permutation_p_value"]:.4f}')
        st.dataframe(audit_table.style.format({
            "observed_mean_overlap": "{:.3f}",
            "random_theoretical_overlap": "{:.3f}",
            "difference_from_random": "{:+.3f}",
        }), use_container_width=True, hide_index=True)
        st.write(audit_summary["interpretation"])
        st.caption(
            "p-value nhỏ không chứng minh có quy luật dự báo; đó chỉ là tín hiệu cần xác minh "
            "trên giai đoạn độc lập và kiểm tra chất lượng dữ liệu. p-value lớn cũng không chứng minh "
            "tuyệt đối tính ngẫu nhiên."
        )
        st.download_button(
            "Tải bảng kiểm định quỹ đạo (CSV)",
            audit_table.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_orbit_randomness_audit.csv", "text/csv"
        )




with tab7:
    st.subheader("🕳️ COSMIC BLACK HOLE — Mô hình lõi hút thống kê")
    st.markdown(
        "Hố đen giả lập được xem là một lõi gồm các số có khối lượng thống kê và "
        "độ liên kết đồng xuất hiện cao. Các vệ tinh được xếp theo mức liên kết với lõi "
        "và độ gần trong không gian trạng thái."
    )
    st.warning(
        "Đây là phép tương tự toán học để kiểm nghiệm dữ liệu, không phải hố đen vật lý. "
        "Chân trời sự kiện được đặt theo phân vị 90% của lực liên kết trong từng lần quan sát; "
        "nó không phải xác suất một số sẽ xuất hiện."
    )
    bh1, bh2 = st.columns(2)
    with bh1:
        bh_core_count = st.select_slider("Số thiên thể trong lõi", options=[1, 2, 3, 4, 5, 6], value=3)
    with bh2:
        st.caption("Lõi được xác định lại từ dữ liệu lịch sử tại mỗi thời điểm; không cố định trước các con số.")
    try:
        bh_model, bh_core, bh_horizon = black_hole_snapshot(history, half_life, int(bh_core_count))
        st.metric("Lõi hố đen thống kê", " · ".join(f"{n:02d}" for n in sorted(bh_core)))
        st.metric("Ngưỡng chân trời sự kiện (phân vị 90%)", f"{bh_horizon:.4f}")
        bh_plot = go.Figure()
        bh_colors = bh_model["black_hole_influence_score"]
        bh_sizes = np.where(bh_model["black_hole_core"], 25, 10 + 5 * np.maximum(bh_colors, 0))
        bh_plot.add_trace(go.Scatter(
            x=bh_model["black_hole_distance"], y=bh_model["black_hole_pull"],
            mode="markers+text", text=bh_model["number"].astype(str),
            textposition="top center",
            marker=dict(size=bh_sizes, color=bh_colors, colorscale="Plasma",
                        showscale=True, colorbar=dict(title="Ảnh hưởng")),
            customdata=bh_model[["black_hole_status", "black_hole_influence_score",
                                 "mass_score", "gravity_centrality"]].to_numpy(),
            hovertemplate=("Số %{text}<br>Khoảng cách lõi: %{x:.3f}"
                           "<br>Lực hút liên kết: %{y:.3f}"
                           "<br>Trạng thái: %{customdata[0]}"
                           "<br>Điểm ảnh hưởng: %{customdata[1]:.3f}"
                           "<br>Khối lượng: %{customdata[2]:.3f}"
                           "<br>Trung tâm liên kết: %{customdata[3]:.3f}<extra></extra>")
        ))
        bh_plot.update_layout(
            height=540, template="plotly_dark",
            xaxis_title="Khoảng cách trong không gian trạng thái tới lõi",
            yaxis_title="Liên kết đồng xuất hiện trung bình với lõi",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=25, b=20)
        )
        st.plotly_chart(bh_plot, use_container_width=True)
        bh_display = bh_model[[
            "number", "rank", "black_hole_status", "black_hole_pull",
            "black_hole_distance", "black_hole_influence_score",
            "mass_score", "gravity_centrality"
        ]].rename(columns={
            "number": "Số", "rank": "Hạng vũ trụ", "black_hole_status": "Vùng",
            "black_hole_pull": "Lực hút lõi", "black_hole_distance": "Khoảng cách lõi",
            "black_hole_influence_score": "Điểm ảnh hưởng",
            "mass_score": "Khối lượng thống kê", "gravity_centrality": "Trung tâm liên kết"
        })
        st.dataframe(bh_display.style.format({
            "Lực hút lõi": "{:.4f}", "Khoảng cách lõi": "{:.3f}",
            "Điểm ảnh hưởng": "{:.3f}", "Khối lượng thống kê": "{:.3f}",
            "Trung tâm liên kết": "{:.3f}"
        }), use_container_width=True, hide_index=True)
        st.download_button("Tải bản đồ hố đen (CSV)",
            bh_display.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_black_hole_map.csv", "text/csv")
    except Exception as exc:
        st.error(f"Không dựng được mô hình hố đen: {exc}")

    st.divider()
    st.subheader("🔬 Kiểm định khả năng hút — walk-forward")
    st.caption(
        "Tại mỗi mốc lịch sử, lõi và vùng ảnh hưởng được tính lại chỉ từ dữ liệu trước đó. "
        "Chọn 6 vệ tinh có điểm ảnh hưởng cao nhất rồi so sánh với 6 số ngẫu nhiên trong cùng nhóm vệ tinh."
    )
    bh_test_n = st.slider("Số kỳ kiểm định hố đen", 50, min(300, max(50, len(draws)-101)),
                          min(100, max(50, len(draws)-101)), 25, key="bh_test_n")
    if st.button("▶ Chạy kiểm định mô hình hố đen", type="primary"):
        try:
            with st.spinner("Đang tái dựng lõi và kiểm định từng kỳ..."):
                bh_test, bh_summary = black_hole_backtest(
                    draws, int(bh_test_n), half_life, int(bh_core_count)
                )
            st.session_state["black_hole_result"] = (bh_test, bh_summary)
        except Exception as exc:
            st.error(f"Không thể kiểm định hố đen: {exc}")
    if "black_hole_result" in st.session_state:
        bh_test, bh_summary = st.session_state["black_hole_result"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Hố đen: trùng TB", f'{bh_summary["black_hole_mean_hits"]:.3f}')
        c2.metric("Ngẫu nhiên: trùng TB", f'{bh_summary["random_mean_hits"]:.3f}')
        c3.metric("Mức ngẫu nhiên lý thuyết", "0,8")
        st.json(bh_summary)
        st.dataframe(bh_test.tail(30), use_container_width=True, hide_index=True)
        st.download_button("Tải kiểm định hố đen (CSV)",
            bh_test.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_black_hole_backtest.csv", "text/csv")
    st.divider()
    st.subheader("📏 Tiêu chuẩn đánh giá độ tin cậy")
    st.markdown(
        "- **Chưa đạt:** kết quả chỉ tốt hơn ngẫu nhiên ở một giai đoạn hoặc số lần thử ít.\\n"
        "- **Có tín hiệu sơ bộ:** mức trùng trung bình cao hơn 0,8 nhưng khoảng tin cậy còn chồng lấp mức ngẫu nhiên.\\n"
        "- **Đáng nghiên cứu tiếp:** chênh lệch dương có ý nghĩa thống kê sau hiệu chỉnh việc thử nhiều cấu hình, "
        "và lặp lại ở các giai đoạn ngoài mẫu khác nhau.\\n"
        "- **Đáng tin cậy trong phạm vi kiểm định:** có nhật ký dự báo ghi trước kỳ quay, "
        "kiểm định ngoài mẫu độc lập, hiệu quả lặp lại, không phụ thuộc một vài kỳ bất thường. "
        "Ngay cả khi đạt các điều kiện này cũng không bảo đảm dự báo kỳ tiếp theo."
    )

st.divider()
st.caption("COSMIC 6/45: 6 hành tinh là kết quả kỳ gần nhất; 39 vệ tinh được xếp hạng nghiên cứu bằng thống kê. Nếu kỳ quay công bằng và độc lập, lịch sử không làm thay đổi xác suất toán học của mỗi bộ số.")


with tab8:
    st.subheader("🧠 COSMIC LEARNING LOG — Bộ nhớ học tập dài hạn")
    st.write("Mỗi kỳ nguồn chỉ tạo một bản ghi cho mỗi half-life. Khi có kỳ kế tiếp, hệ thống đối chiếu 6 vệ tinh xếp hạng cao nhất với kết quả thực tế. Nhật ký lưu trạng thái của cả 39 vệ tinh tại thời điểm dự báo.")
    forecasts = [r for r in learning_records if r.get("record_type", "forecast") == "forecast"]
    evaluations = [r for r in learning_records if r.get("record_type") == "evaluation"]
    eval_by_id = {r.get("forecast_record_id"): r for r in evaluations}
    pending = [r for r in forecasts if r.get("forecast_record_id", r.get("record_id")) not in eval_by_id]
    c1, c2, c3 = st.columns(3)
    c1.metric("Bản dự báo bất biến", len(forecasts))
    c2.metric("Đã có kết quả đối chiếu", len(evaluations))
    c3.metric("Đang chờ kỳ tiếp theo", len(pending))
    if evaluations:
        hits = [int(r["hits_top6"]) for r in evaluations]
        st.metric("Số trùng trung bình", f"{np.mean(hits):.3f}", help="Mức ngẫu nhiên lý thuyết cho 6 số so với một kỳ 6/45 là 0,8.")
        lookup = {r.get("forecast_record_id",r.get("record_id")):r for r in forecasts}
        table = pd.DataFrame([{"Kỳ dự báo":lookup.get(r.get("forecast_record_id"),{}).get("source_draw_id"), "Ngày dự báo":lookup.get(r.get("forecast_record_id"),{}).get("source_date"), "Phiên bản":lookup.get(r.get("forecast_record_id"),{}).get("model_version"), "6 số đã dự báo":", ".join(f"{int(n):02d}" for n in lookup.get(r.get("forecast_record_id"),{}).get("predicted_top6",[])), "Kỳ kết quả":r.get("actual_draw_id"), "6 số thực tế":", ".join(f"{int(n):02d}" for n in r.get("actual_numbers",[])), "Số trùng":r.get("hits_top6")} for r in evaluations])
        st.dataframe(table.sort_values("Ngày dự báo",ascending=False), use_container_width=True, hide_index=True)
    else: st.info("Chưa có dự báo nào được đối chiếu với kỳ kế tiếp.")
    if pending:
        st.markdown("**Dự báo đang chờ kết quả**")
        st.dataframe(pd.DataFrame([{"Kỳ nguồn":r.get("source_draw_id"), "Ngày nguồn":r.get("source_date"), "Phiên bản":r.get("model_version", "legacy"), "6 số dự báo":", ".join(f"{int(n):02d}" for n in r.get("predicted_top6",[]))} for r in pending]), use_container_width=True, hide_index=True)
    st.caption("Nhật ký dùng cấu trúc sự kiện: dự báo được giữ nguyên; kết quả đối chiếu được ghi thành dòng sự kiện mới. Bản ghi cũ không bị sửa đè.")
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in learning_records)
    uploaded = st.file_uploader("Khôi phục / hợp nhất nhật ký JSONL", type=["jsonl"])
    if uploaded is not None and st.button("Hợp nhất bản sao lưu"):
        restored = []
        for line in uploaded.getvalue().decode("utf-8-sig").splitlines():
            try:
                item = json.loads(line)
                if isinstance(item, dict) and item.get("record_id"): restored.append(item)
            except json.JSONDecodeError: pass
        merged = {r["record_id"]:r for r in learning_records}
        for item in restored: merged.setdefault(item["record_id"], item)
        write_learning_log(list(merged.values()))
        st.success("Đã hợp nhất nhật ký. Tải lại trang để xem dữ liệu.")
    st.warning("Nhật ký đang lưu trên ổ đĩa môi trường Streamlit; dữ liệu có thể mất khi môi trường triển khai được thay mới. Hãy tải JSONL sao lưu định kỳ. Mô hình chưa tự đổi trọng số; mọi điều chỉnh phải qua kiểm định ngoài mẫu.")

with tab9:
    st.subheader("🔬 HỒ SƠ RIÊNG CỦA 45 CON SỐ")
    st.write(
        "Mỗi con số có một hồ sơ riêng: lịch sử xuất hiện, trạng thái động lượng, "
        "tần suất, liên kết đồng xuất hiện, gia tốc và các lần được COSMIC xếp hạng. "
        "Hồ sơ không bị xóa khi số đó rời nhóm 6 hành tinh."
    )
    selected_number = st.selectbox(
        "Chọn số cần nghiên cứu",
        list(range(1, 46)),
        index=0,
        format_func=lambda n: f"Số {n:02d}",
        key="individual_number_profile"
    )
    current = universe.loc[universe["number"] == selected_number].iloc[0]
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Trạng thái", str(current["planetary_status"]))
    p2.metric("Hạng hiện tại", int(current["rank"]))
    p3.metric("Điểm PTP", f'{float(current["ptp_score"]):.3f}')
    p4.metric("Kỳ từ lần xuất hiện", int(current["draws_since_seen"]))
    p5.metric("Điểm tái sinh", f'{float(current["rebirth_score"]):.3f}')
    
    st.markdown("#### 1. Dấu vết xuất hiện trong lịch sử")
    occurrence_rows = []
    for idx, draw in draws.iterrows():
        if selected_number in set(int(n) for n in draw["numbers"]):
            occurrence_rows.append({
                "Kỳ": str(draw["id"]),
                "Ngày": str(draw["date"]),
                "Bộ số": " · ".join(f"{int(n):02d}" for n in draw["numbers"])
            })
    occurrence_table = pd.DataFrame(occurrence_rows)
    o1, o2, o3 = st.columns(3)
    o1.metric("Tổng số lần xuất hiện", len(occurrence_table))
    o2.metric("Tỷ lệ xuất hiện/kỳ", f'{len(occurrence_table) / len(draws):.1%}')
    o3.metric("Số kỳ chưa xuất hiện", int(current["draws_since_seen"]))
    if not occurrence_table.empty:
        st.dataframe(occurrence_table.tail(20).sort_values("Ngày", ascending=False),
                     use_container_width=True, hide_index=True)
    else:
        st.info("Chưa tìm thấy lần xuất hiện nào trong dữ liệu hiện có.")

    st.markdown("#### 2. Quỹ đạo trạng thái thống kê")
    try:
        profile_trajectory = orbit_trajectory(draws, selected_number, half_life, 250)
        profile_fig = go.Figure()
        profile_fig.add_trace(go.Scatter(
            x=profile_trajectory["x_orbit"],
            y=profile_trajectory["y_orbit"],
            mode="lines+markers",
            marker=dict(
                size=7, color=profile_trajectory["gravity_state"],
                colorscale="Viridis", showscale=True,
                colorbar=dict(title="Liên kết")
            ),
            customdata=profile_trajectory[[
                "date", "acceleration_state", "draws_since_seen", "mass_state"
            ]].to_numpy(),
            hovertemplate=(
                "Ngày: %{customdata[0]}<br>Động lượng: %{x:.3f}"
                "<br>Tần suất: %{y:.3f}<br>Gia tốc: %{customdata[1]:.3f}"
                "<br>Kỳ vắng mặt: %{customdata[2]}"
                "<br>Khối lượng: %{customdata[3]:.3f}<extra></extra>"
            ),
            name=f"Số {selected_number:02d}"
        ))
        profile_fig.update_layout(
            height=470, template="plotly_dark",
            xaxis_title="Động lượng gần đây",
            yaxis_title="Tần suất dài hạn",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(profile_fig, use_container_width=True)
        st.dataframe(profile_trajectory.tail(15).sort_values(
            "origin_index", ascending=False
        ), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Không dựng được quỹ đạo cho số {selected_number:02d}: {exc}")

    st.markdown("#### 3. Lịch sử xếp hạng trong các dự báo đã lưu")
    profile_forecasts = []
    profile_evaluations = {
        r.get("forecast_record_id"): r for r in learning_records
        if r.get("record_type") == "evaluation"
    }
    for event in learning_records:
        if event.get("record_type", "forecast") != "forecast":
            continue
        number_rows = event.get("ranked_universe", [])
        match = next((x for x in number_rows
                      if int(x.get("number", 0)) == int(selected_number)), None)
        if match is None:
            continue
        outcome = profile_evaluations.get(
            event.get("forecast_record_id", event.get("record_id")), {}
        )
        actual = outcome.get("actual_numbers", [])
        profile_forecasts.append({
            "Ngày dự báo": event.get("source_date"),
            "Kỳ nguồn": event.get("source_draw_id"),
            "Half-life": event.get("half_life"),
            "Hạng PTP": match.get("ptp_rank"),
            "Điểm PTP": match.get("ptp_score"),
            "Điểm tái sinh": match.get("rebirth_score"),
            "Trạng thái lúc dự báo": match.get("planetary_status", match.get("status")),
            "Có xuất hiện kỳ kế": (
                "Có" if int(selected_number) in [int(n) for n in actual]
                else ("Không" if outcome else "Chờ kết quả")
            ),
            "Kỳ kết quả": outcome.get("actual_draw_id")
        })
    if profile_forecasts:
        profile_df = pd.DataFrame(profile_forecasts).sort_values(
            "Ngày dự báo", ascending=True
        )
        st.dataframe(profile_df.sort_values("Ngày dự báo", ascending=False),
                     use_container_width=True, hide_index=True)
        chart_df = profile_df.dropna(subset=["Hạng PTP"]).copy()
        if not chart_df.empty:
            rank_fig = go.Figure()
            rank_fig.add_trace(go.Scatter(
                x=chart_df["Ngày dự báo"], y=chart_df["Hạng PTP"],
                mode="lines+markers", name="Hạng PTP",
                customdata=chart_df[["Điểm PTP", "Có xuất hiện kỳ kế"]].to_numpy(),
                hovertemplate=(
                    "Ngày: %{x}<br>Hạng PTP: %{y}"
                    "<br>Điểm: %{customdata[0]:.3f}"
                    "<br>Kết quả kỳ sau: %{customdata[1]}<extra></extra>"
                )
            ))
            rank_fig.update_layout(
                height=350, template="plotly_dark",
                yaxis_title="Hạng PTP (hạng 1 là cao nhất)",
                yaxis_autorange="reversed",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(rank_fig, use_container_width=True)
        st.download_button(
            f"Tải hồ sơ số {selected_number:02d} (CSV)",
            profile_df.to_csv(index=False).encode("utf-8-sig"),
            f"cosmic_number_profile_{selected_number:02d}.csv",
            "text/csv"
        )
    else:
        st.info(
            "Chưa có bản ghi dự báo đủ chi tiết cho số này. "
            "Hồ sơ xuất hiện và quỹ đạo hiện tại vẫn được hiển thị ở trên."
        )
    st.caption(
        "Lưu ý: hạng/điểm PTP là chỉ số xếp hạng nghiên cứu, không phải xác suất. "
        "Lịch sử xếp hạng chỉ gồm các dự báo đã được ghi vào Learning Log; "
        "không tự tái tạo dữ liệu dự báo cũ nếu trước đây chưa lưu snapshot."
    )

    st.divider()
    st.markdown("#### 4. Kiểm định chu kỳ xuất hiện của cả 45 số")
    st.write(
        "Ta kiểm tra chuỗi có/không xuất hiện của từng số ở các độ trễ 1 đến 20 kỳ. "
        "Mỗi lần hoán vị đảo thứ tự nguyên vẹn các kỳ quay, vì vậy giữ nguyên sáu số "
        "trong từng kỳ và tổng số lần xuất hiện của từng số. Kiểm định dùng thống kê "
        "cực đại trên cả 45 số và mọi độ trễ để hạn chế báo động giả do thử nhiều lần."
    )
    ca, cb, cc = st.columns(3)
    with ca:
        cycle_n = st.slider(
            "Số kỳ đưa vào kiểm định chu kỳ", 100,
            min(1500, max(100, len(draws))), min(500, max(100, len(draws))),
            50, key="individual_cycle_n"
        )
    with cb:
        cycle_lag = st.select_slider(
            "Độ trễ tối đa", options=[5, 10, 15, 20, 30], value=20,
            key="individual_cycle_lag"
        )
    with cc:
        cycle_perm = st.select_slider(
            "Số lần hoán vị", options=[199, 499, 999, 1999],
            value=999, key="individual_cycle_perm"
        )
    if st.button("▶ Kiểm định chu kỳ cho 45 số", type="primary"):
        try:
            with st.spinner("Đang hoán vị chuỗi kỳ quay và kiểm tra 45 chuỗi xuất hiện..."):
                cycle_table, cycle_summary = individual_cycle_audit(
                    draws, int(cycle_n), int(cycle_perm), int(cycle_lag)
                )
            st.session_state["individual_cycle_result"] = (cycle_table, cycle_summary)
        except Exception as exc:
            st.error(f"Không thể kiểm định chu kỳ: {exc}")
    if "individual_cycle_result" in st.session_state:
        cycle_table, cycle_summary = st.session_state["individual_cycle_result"]
        st.metric(
            "p-value toàn cục đã hiệu chỉnh",
            f'{cycle_summary["global_familywise_p_value"]:.4f}'
        )
        st.metric(
            "Số có tín hiệu sau hiệu chỉnh",
            cycle_summary["numbers_below_0_05_after_familywise_correction"]
        )
        st.write(cycle_summary["interpretation"])
        st.dataframe(cycle_table.style.format({
            "max_abs_autocorrelation": "{:.3f}",
            "autocorrelation_at_max": "{:+.3f}",
            "familywise_adjusted_p": "{:.4f}"
        }), use_container_width=True, hide_index=True)
        st.caption(
            "p-value nhỏ chỉ cho biết chuỗi xuất hiện lệch khỏi giả thuyết hoán vị "
            "ở các độ trễ đã thử. Nó không chứng minh chu kỳ ổn định, không chứng minh "
            "nguyên nhân và không chứng minh dự báo được kỳ tiếp theo. Cần lặp lại trên "
            "giai đoạn dữ liệu mới chưa dùng để phát hiện tín hiệu."
        )
        st.download_button(
            "Tải kết quả kiểm định chu kỳ (CSV)",
            cycle_table.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_individual_cycle_audit.csv",
            "text/csv"
        )

    st.divider()
    st.markdown("#### 5. Kiểm chứng tín hiệu bằng dự báo kỳ kế tiếp")
    st.write(
        "Đây là phép thử trực tiếp: tại từng mốc lịch sử, COSMIC chỉ được xem các kỳ đã xảy ra, "
        "xếp hạng 39 vệ tinh theo từng tín hiệu riêng, chọn 6 số đứng đầu rồi so với kỳ quay kế tiếp. "
        "Đồng thời tính AUC trên cả 45 số để xem tín hiệu có phân biệt số xuất hiện và không xuất hiện tốt hơn mức ngẫu nhiên hay không."
    )
    signal_n = st.slider(
        "Số kỳ dự báo đem kiểm chứng", 50,
        min(300, max(50, len(draws)-101)),
        min(150, max(50, len(draws)-101)), 25,
        key="signal_audit_n"
    )
    if st.button("▶ Chạy kiểm chứng độ chính xác các tín hiệu", type="primary"):
        try:
            with st.spinner("Đang tái dựng từng thời điểm và đối chiếu kỳ quay kế tiếp..."):
                signal_summary, signal_draws, signal_meta = signal_predictive_audit(
                    draws, int(signal_n), half_life
                )
            st.session_state["signal_predictive_result"] = (
                signal_summary, signal_draws, signal_meta
            )
        except Exception as exc:
            st.error(f"Không thể chạy kiểm chứng tín hiệu: {exc}")
    if "signal_predictive_result" in st.session_state:
        signal_summary, signal_draws, signal_meta = st.session_state["signal_predictive_result"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Số kỳ kiểm chứng", signal_meta["origins_tested"])
        m2.metric("Chuẩn ngẫu nhiên — số trùng TB", "0,8")
        m3.metric("AUC ngẫu nhiên", "0,500")
        st.dataframe(signal_summary.style.format({
            "mean_hits_top6_satellites": "{:.3f}",
            "difference_vs_random_0_8": "{:+.3f}",
            "pooled_auc": "{:.4f}"
        }), use_container_width=True, hide_index=True)
        st.caption(
            "Cách đọc: số trùng trung bình cao hơn 0,8 là dấu hiệu cần kiểm tra thêm; "
            "AUC cao hơn 0,5 cho thấy khả năng phân biệt trong mẫu kiểm chứng. "
            "Chưa thể kết luận mô hình có lợi thế nếu chưa lặp lại trên giai đoạn độc lập, "
            "xử lý phụ thuộc giữa các kỳ và hiệu chỉnh việc thử nhiều tín hiệu."
        )
        st.write(signal_meta["method"])
        st.warning(signal_meta["warning"])
        st.dataframe(signal_draws.tail(50), use_container_width=True, hide_index=True)
        st.download_button(
            "Tải kết quả dự báo từng kỳ (CSV)",
            signal_draws.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_signal_walk_forward_predictions.csv",
            "text/csv"
        )
        st.download_button(
            "Tải bảng so sánh tín hiệu (CSV)",
            signal_summary.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_signal_predictive_audit.csv",
            "text/csv"
        )

    st.divider()
    st.markdown("#### 6. Dự báo thích nghi — học trọng số từ các kỳ trước")
    st.write(
        "Khác với PTP cố định, mô hình này tự ước lượng trọng số từ các lần dự báo lịch sử đã có kết quả. "
        "Ở mỗi mốc, mô hình chỉ được học từ những kỳ đứng trước mốc đó rồi xếp hạng toàn bộ 45 số, "
        "bao gồm cả 6 hành tinh hiện tại vì chúng vẫn có thể xuất hiện lại ở kỳ kế tiếp. "
        "So sánh trực tiếp với PTP cố định trên cả 45 số và chuẩn ngẫu nhiên."
    )
    adaptive_n = st.slider(
        "Số kỳ cuối dùng để đánh giá dự báo thích nghi", 50,
        min(200, max(50, len(draws)-101)),
        min(100, max(50, len(draws)-101)), 10,
        key="adaptive_audit_n"
    )
    if st.button("▶ Huấn luyện quá khứ và kiểm chứng dự báo thích nghi", type="primary"):
        try:
            with st.spinner("Đang dựng lịch sử tín hiệu, học trọng số theo thời gian và kiểm chứng..."):
                adaptive_draws, adaptive_weights, adaptive_meta = adaptive_next_draw_backtest(
                    draws, int(adaptive_n), half_life, train_window=200, ridge_alpha=30.0
                )
            st.session_state["adaptive_next_draw_result"] = (
                adaptive_draws, adaptive_weights, adaptive_meta
            )
        except Exception as exc:
            st.error(f"Không thể chạy dự báo thích nghi: {exc}")
    if "adaptive_next_draw_result" in st.session_state:
        adaptive_draws, adaptive_weights, adaptive_meta = st.session_state["adaptive_next_draw_result"]
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Số kỳ kiểm chứng", adaptive_meta["test_origins"])
        x2.metric("Mô hình thích nghi", f'{adaptive_meta["adaptive_mean_hits"]:.3f}')
        x3.metric("PTP cố định toàn bộ 45 số", f'{adaptive_meta["ptp_all45_mean_hits"]:.3f}')
        x4.metric("Chuẩn ngẫu nhiên", "0,800")
        d1, d2 = st.columns(2)
        ci_ptp = adaptive_meta["adaptive_minus_ptp_block_bootstrap_ci95"]
        ci_random = adaptive_meta["adaptive_minus_random_block_bootstrap_ci95"]
        d1.metric(
            "Chênh lệch so với PTP cố định",
            f'{adaptive_meta["adaptive_minus_ptp_mean"]:+.3f}',
            help=f'Khoảng tin cậy bootstrap theo khối 95%: [{ci_ptp[0]:+.3f}; {ci_ptp[1]:+.3f}]'
        )
        d2.metric(
            "Chênh lệch so với ngẫu nhiên",
            f'{adaptive_meta["adaptive_minus_random_mean"]:+.3f}',
            help=f'Khoảng tin cậy bootstrap theo khối 95%: [{ci_random[0]:+.3f}; {ci_random[1]:+.3f}]'
        )
        st.dataframe(adaptive_draws.tail(50), use_container_width=True, hide_index=True)
        st.markdown("**Trọng số học được theo từng kỳ kiểm chứng**")
        st.dataframe(adaptive_weights.tail(30), use_container_width=True, hide_index=True)
        st.warning(adaptive_meta["warning"])
        st.caption(
            "Đây là mô hình thử nghiệm có học trọng số cuốn chiếu, không phải lời hứa tăng xác suất trúng. "
            "Nếu kết quả không vượt PTP và chuẩn ngẫu nhiên ổn định, phải loại bỏ hoặc thiết kế lại mô hình; "
            "không được điều chỉnh ngược trên chính tập kiểm chứng."
        )
        st.download_button(
            "Tải kết quả dự báo thích nghi (CSV)",
            adaptive_draws.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_adaptive_walk_forward.csv",
            "text/csv"
        )
        st.download_button(
            "Tải trọng số học được (CSV)",
            adaptive_weights.to_csv(index=False).encode("utf-8-sig"),
            "cosmic_adaptive_weights.csv",
            "text/csv"
        )
