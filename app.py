"""
app.py — NFL 데이터 제품 대시보드 (경량 서빙)

[리팩토링 핵심]
예전 app.py는 ① 숫자(67%·49% 등)가 코드에 하드코딩돼 있었고 ② 실행 때마다 pbp를
통째로 불러와 무거웠다. 이제는:
  - 무거운 계산은 pipeline/model/report가 '미리' 해서 작은 파일로 저장
  - app.py는 그 작은 파일만 읽어 화면에 뿌린다 (metrics.json, app_data.json, *.png)
  - 예측 수치는 전부 metrics.json에서 읽음 -> 하드코딩 0

실행: streamlit run app.py
필요 파일: metrics.json, app_data.json, *.png  (model.py, report.py로 생성)
"""

import json
import os

import pandas as pd
import streamlit as st

import predict  # 이번 주 예측 (model_pregame.pkl 사용)

st.set_page_config(page_title="NFL 데이터 제품", page_icon="🏈", layout="wide")


@st.cache_data
def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


metrics = load_json("metrics.json")
app_data = load_json("app_data.json")

if metrics is None or app_data is None:
    st.error("먼저 `python model.py` 와 `python report.py` 를 실행해 데이터를 생성해주세요.")
    st.stop()

home = app_data["home_advantage"]
tov_rates = app_data["turnover_win_rates"]
corrs = app_data["correlations"]
seasons = metrics["seasons"]

# ===================== 헤더 =====================
st.title("🏈 NFL 승패 데이터 분석")
st.write(
    "NFL 경기 데이터를 자동 수집·검증하는 파이프라인 위에서, "
    "무엇이 승패를 가르는지 분석하고 '공개 정보로 예측이 가능한지'를 정직하게 검증한 데이터 제품입니다."
)
st.caption(f"데이터: nflverse · 정규시즌 {seasons} ({metrics['n_games']:,}경기)")

# ===================== 홈 어드밴티지 =====================
st.divider()
st.header("홈 어드밴티지")
st.metric("홈팀 승률", f"{home['home_win_rate']}%")
st.write(f"홈 승 {home['home_wins']} / 원정 승 {home['away_wins']} / 무승부 {home['ties']} ({home['seasons']} 정규시즌)")

# ===================== 핵심 요인 =====================
st.divider()
st.header("핵심 승패 요인")
st.write("승패에 가장 큰 영향을 주는 두 요인입니다.")

st.subheader("턴오버와 승률")
st.image("turnover_winrate.png")
st.write(f"턴오버가 많을수록 승률이 급락 ({tov_rates.get('0', '-')}% → {tov_rates.get('3', '-')}%)")

st.subheader("3rd Down 전환율과 승률")
st.image("thirddown_winrate.png")
st.write("전환율이 높을수록 승률이 꾸준히 상승")

# ===================== 요인 종합 =====================
st.divider()
st.header("요인 종합 비교")
st.image("correlation_summary.png")
st.write(
    f"상관계수: 턴오버({corrs['turnover']})와 3rd down(+{corrs['third_down_rate']})이 "
    f"승패에 가장 큰 영향. 패스야드·페널티는 약함"
)

# ===================== 예측 모델 (하드코딩 제거) =====================
st.divider()
st.header("승패 예측 모델")
st.write("경기 '후' 스탯으로 '설명'하는 것과, 경기 '전' 정보로 '예측'하는 것은 다른 문제입니다.")

c1, c2, c3 = st.columns(3)
c1.metric("기준선 (홈팀 찍기)", f"{metrics['baseline_home_pct']}%")
c2.metric("설명 모델 (경기 후)", f"{metrics['explanation_acc_pct']}%")
c3.metric("예측 모델 (경기 전)", f"{metrics['prediction_acc_full_pct']}%")

st.subheader("검증: 스프레드가 예측력의 핵심")
full = metrics["prediction_acc_full_pct"]
nospread = metrics["prediction_acc_no_spread_pct"]
base = metrics["baseline_home_pct"]
c4, c5 = st.columns(2)
c4.metric("스프레드 포함", f"{full}%")
c5.metric("스프레드 제외", f"{nospread}%", delta=f"{round(nospread - full, 1)}%p", delta_color="inverse")
st.write(
    f"베팅 스프레드를 빼면 정확도가 {nospread}%로, 기준선({base}%) 수준까지 떨어집니다. "
    f"즉 예측력의 대부분은 시장 예측(스프레드)에서 나온 것이며, 공개 정보만으로는 시장을 이기기 어렵습니다."
)

# ===================== 이번 주 예측 (데이터 제품 기능) =====================
st.divider()
st.header("이번 주 경기 예측")
try:
    pred = predict.predict_week()
    if pred is None or pred.empty:
        st.info("예측할 다가오는 경기가 없습니다 (시즌 종료 등).")
    else:
        week = int(pred["week"].iloc[0])
        st.caption(f"{week}주차 · 학습된 모델이 홈팀 승리확률을 예측")
        show = pred.assign(
            경기=pred["away_team"] + " @ " + pred["home_team"],
            홈_승리확률=pred["home_win_prob"].map(lambda v: f"{v}%" if pd.notna(v) else "보류"),
        )[["경기", "spread_line", "홈_승리확률"]].rename(columns={"spread_line": "스프레드"})
        st.dataframe(show, hide_index=True, use_container_width=True)
        st.caption("※ 앞서 확인했듯 이 예측은 사실상 '베팅 시장의 견해'를 반영한 것에 가깝습니다. (정직한 예측)")
except FileNotFoundError:
    st.info("예측 모델이 없습니다. `python model.py` 를 먼저 실행하세요.")

# ===================== 인터랙티브 조회 =====================
st.divider()
st.header("턴오버별 승률 조회")
selected = st.slider("턴오버 개수", 0, 3, 0)
rate = tov_rates.get(str(selected))
st.metric(f"턴오버 {selected}회일 때 승률", f"{rate}%" if rate is not None else "-")

st.divider()
st.header("요인별 그래프 조회")
factor_images = {
    "턴오버": "turnover_winrate.png",
    "3rd Down 전환율": "thirddown_winrate.png",
    "패스야드": "passyard_winrate.png",
    "페널티": "penalty_winrate.png",
}
choice = st.selectbox("요인 선택", list(factor_images.keys()))
st.image(factor_images[choice])

st.divider()
st.caption(f"데이터 출처: nfl_data_py (nflverse) · 정규시즌 {seasons}")
