import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from cosmic_645_v2 import (
    URL, load_draws, formation_forecast, evaluate, formation_backtest
)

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

@st.cache_data(ttl=86400, show_spinner=False)
def get_data(source_url):
    return load_draws(source_url)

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
        universe = formation_forecast(history, half_life)
except Exception as exc:
    st.error("Không tải được dữ liệu. Hãy kiểm tra kết nối Internet hoặc đường dẫn nguồn.")
    st.code(str(exc))
    st.stop()

latest_date = str(draws.iloc[-1]["date"])
latest_id = str(draws.iloc[-1]["id"])
planets = universe[universe["rank"] <= 6].copy()
satellites = universe[universe["rank"] > 6].copy()
candidates = satellites.sort_values("formation_score", ascending=False).head(10)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Số kỳ dữ liệu", f"{len(draws):,}")
m2.metric("Kỳ mới nhất", latest_date or "Không rõ")
m3.metric("Hành tinh", "6")
m4.metric("Vệ tinh", "39")

tab1, tab2, tab3, tab4 = st.tabs([
    "🌌 Bản đồ vũ trụ", "🪐 Hình thành hành tinh", "📚 Lịch sử", "🧪 Kiểm định mô hình"
])

with tab1:
    st.subheader("Bản đồ 45 thiên thể")
    st.caption(f"Kỳ dữ liệu mới nhất: {latest_date} · Mã kỳ: {latest_id}")
    st.plotly_chart(orbit_figure(universe), use_container_width=True)
    st.subheader("Sáu hành tinh hiện tại")
    pcols = st.columns(6)
    for i, (_, row) in enumerate(planets.iterrows()):
        pcols[i].metric(f"Hạng {int(row['rank'])}", f"{int(row['number']):02d}",
                        f"Khối lượng {row['mass_score']:.2f}")
    with st.expander("Xem bảng đầy đủ 45 thiên thể"):
        st.dataframe(universe[[
            "rank", "number", "status", "mass_score", "frequency",
            "momentum", "momentum_acceleration", "gravity_centrality",
            "formation_score", "candidate_status"
        ]], use_container_width=True, hide_index=True)
    st.download_button("Tải bảng 45 thiên thể (CSV)",
                       universe.to_csv(index=False).encode("utf-8-sig"),
                       "cosmic_current_universe.csv", "text/csv")

with tab2:
    st.subheader("Các vệ tinh có điểm hình thành hành tinh cao")
    st.caption("Formation Score là điểm xếp hạng nghiên cứu, không phải xác suất trúng.")
    display = candidates[[
        "number", "rank", "formation_score", "momentum_acceleration",
        "gravity_centrality", "rank_gain", "candidate_status"
    ]].rename(columns={
        "number": "Số", "rank": "Hạng hiện tại",
        "formation_score": "Formation Score",
        "momentum_acceleration": "Gia tốc động lượng",
        "gravity_centrality": "Liên kết hấp dẫn",
        "rank_gain": "Tăng hạng", "candidate_status": "Trạng thái"
    })
    st.dataframe(display.style.format({
        "Formation Score": "{:.3f}", "Gia tốc động lượng": "{:.3f}",
        "Liên kết hấp dẫn": "{:.3f}"
    }), use_container_width=True, hide_index=True)
    st.info("Ứng viên được xếp hạng theo khoảng cách tới top 6, gia tốc động lượng, liên kết đồng xuất hiện và cải thiện thứ hạng.")
    st.download_button("Tải danh sách ứng viên (CSV)",
                       display.to_csv(index=False).encode("utf-8-sig"),
                       "cosmic_planet_candidates.csv", "text/csv")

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
    st.subheader("Kiểm định walk-forward")
    st.warning("Kiểm định dùng dữ liệu quá khứ theo thứ tự thời gian. Kết quả lịch sử không bảo đảm dự báo kỳ sau.")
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
            st.session_state["backtest_result"] = (backtest, summary, formation_test, formation_summary)
        except Exception as exc:
            st.error(f"Không thể chạy kiểm định: {exc}")
    if "backtest_result" in st.session_state:
        backtest, summary, formation_test, formation_summary = st.session_state["backtest_result"]
        a, b, c = st.columns(3)
        a.metric("COSMIC: số trúng trung bình", f"{summary['cosmic_mean_hits']:.3f}")
        b.metric("Tần suất: số trúng trung bình", f"{summary['frequency_mean_hits']:.3f}")
        c.metric("Ngẫu nhiên kỳ vọng", f"{summary['random_expected_hits']:.3f}")
        st.json({**summary, **formation_summary})
        st.download_button("Tải kết quả kiểm định (CSV)",
                           backtest.to_csv(index=False).encode("utf-8-sig"),
                           "cosmic_walk_forward_backtest.csv", "text/csv")
    else:
        st.caption("Chưa chạy kiểm định trong phiên này.")

st.divider()
st.caption("COSMIC 6/45 là mô hình phân tích thống kê thử nghiệm. Nếu kỳ quay công bằng và độc lập, lịch sử không làm thay đổi xác suất toán học của mỗi bộ số.")
