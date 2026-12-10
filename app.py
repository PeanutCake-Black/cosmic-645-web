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
    URL, load_draws, planetary_universe, evaluate, formation_backtest, planet_transition_backtest, self_learning_backtest, orbit_trajectory, orbit_randomness_audit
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
        universe = planetary_universe(history, half_life)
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

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🌌 Bản đồ vũ trụ", "🪐 Hình thành hành tinh", "📚 Lịch sử", "🧪 Kiểm định mô hình", "🧠 Tự học & tự đánh giá", "🛰️ Quỹ đạo & động lực học"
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
    if not candidates.empty:
        st.markdown("#### Nhóm có tín hiệu hình thành mạnh")
        strong = candidates[[
            "number", "ptp_rank", "ptp_score", "rebirth_score",
            "ptp_momentum_component", "ptp_frequency_component",
            "ptp_cycle_component", "ptp_gravity_component",
            "ptp_acceleration_component", "planetary_status",
            "rebirth_status", "candidate_status"
        ]].rename(columns={
            "number": "Số ứng viên", "ptp_rank": "Hạng PTP",
            "ptp_score": "Điểm hình thành", "rebirth_score": "Điểm tái sinh",
            "ptp_momentum_component": "Động lượng",
            "ptp_frequency_component": "Tần suất dài hạn",
            "ptp_cycle_component": "Chu kỳ vắng mặt",
            "ptp_gravity_component": "Lực hút liên kết",
            "ptp_acceleration_component": "Gia tốc",
            "planetary_status": "Trạng thái hiện tại",
            "rebirth_status": "Trạng thái tái sinh",
            "candidate_status": "Cấp tín hiệu"
        })
        st.dataframe(strong.style.format({
            "Điểm hình thành": "{:.3f}", "Điểm tái sinh": "{:.3f}",
            "Động lượng": "{:.3f}", "Tần suất dài hạn": "{:.3f}",
            "Chu kỳ vắng mặt": "{:.3f}", "Lực hút liên kết": "{:.3f}",
            "Gia tốc": "{:.3f}"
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
    st.caption("PTP xếp hạng toàn bộ vệ tinh theo năm tín hiệu: động lượng 25%, tần suất dài hạn 20%, chu kỳ vắng mặt 15%, lực hút đồng xuất hiện 20%, gia tốc 20%. Đây là điểm nghiên cứu, không phải xác suất.")
    display = satellites[[
        "number", "ptp_rank", "planetary_status", "ptp_score",
        "ptp_momentum_component", "ptp_frequency_component", "ptp_cycle_component",
        "ptp_gravity_component", "ptp_acceleration_component", "draws_since_seen",
        "candidate_status"
    ]].rename(columns={
        "number": "Số", "ptp_rank": "Hạng PTP",
        "planetary_status": "Trạng thái hành tinh", "ptp_score": "Điểm PTP",
        "ptp_momentum_component": "Động lượng", "ptp_frequency_component": "Tần suất dài hạn",
        "ptp_cycle_component": "Chu kỳ vắng mặt", "ptp_gravity_component": "Liên kết đồng xuất hiện",
        "ptp_acceleration_component": "Gia tốc động lượng", "draws_since_seen": "Số kỳ vắng mặt",
        "candidate_status": "Cấp tín hiệu"
    })
    st.dataframe(display.style.format({
        "Điểm PTP": "{:.3f}", "Động lượng": "{:.3f}", "Tần suất dài hạn": "{:.3f}",
        "Chu kỳ vắng mặt": "{:.3f}", "Liên kết đồng xuất hiện": "{:.3f}",
        "Gia tốc động lượng": "{:.3f}"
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


st.divider()
st.caption("COSMIC 6/45: 6 hành tinh là kết quả kỳ gần nhất; 39 vệ tinh được xếp hạng nghiên cứu bằng thống kê. Nếu kỳ quay công bằng và độc lập, lịch sử không làm thay đổi xác suất toán học của mỗi bộ số.")
