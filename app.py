"""
app.py — NFL 데이터 제품 대시보드 (경량 서빙)

무거운 계산은 pipeline/model/report가 미리 해서 작은 파일로 저장하고,
app.py는 그 작은 파일(metrics.json, app_data.json)만 읽어 '인터랙티브 차트'로 그린다.
pbp나 DB를 런타임에 건드리지 않아 배포 환경에서도 안전하다.

실행: streamlit run app.py
필요 파일: metrics.json, app_data.json  (model.py, report.py로 생성)
"""

import json
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="NFL 데이터 분석", page_icon="🏈", layout="wide")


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
corrs = app_data["correlations"]
fs = app_data["factor_series"]
seasons = metrics["seasons"]


def bar_df(rows):
    """[{label, win_rate}] -> 라벨 순서를 유지한 DataFrame."""
    df = pd.DataFrame(rows)
    return df.set_index("label")


# ===================== 헤더 =====================
st.title("🏈 NFL 승패 데이터 분석")
st.markdown(
    "**공개 데이터만으로 NFL 경기를 예측할 수 있을까?** "
    "데이터 수집·검증 파이프라인 위에서 승패 요인을 분석하고, 예측 가능성을 정직하게 검증한 데이터 제품입니다."
)
st.caption(f"데이터: nflverse · 정규시즌 {seasons} · {metrics['n_games']:,}경기 · 32팀")

col = st.columns(4)
col[0].metric("분석 경기", f"{metrics['n_games']:,}")
col[1].metric("홈팀 승률", f"{home['home_win_rate']}%")
col[2].metric("예측 정확도", f"{metrics['prediction_acc_full_pct']}%")
col[3].metric("스프레드 제외 시", f"{metrics['prediction_acc_no_spread_pct']}%",
              delta=f"{round(metrics['prediction_acc_no_spread_pct'] - metrics['prediction_acc_full_pct'], 1)}%p",
              delta_color="inverse")

tab_overview, tab_factors, tab_predict, tab_team, tab_method = st.tabs(
    ["📊 개요", "🔑 승패 요인", "🔮 예측", "🏈 팀 탐색", "📋 방법론"]
)

# ===================== 개요 =====================
with tab_overview:
    st.subheader("핵심 발견")
    st.info(
        f"**공개 정보만으로는 베팅 시장을 이기기 어렵다.** 경기 전 정보로 만든 예측 모델은 "
        f"{metrics['prediction_acc_full_pct']}% 정확도지만, 베팅 스프레드를 빼면 "
        f"{metrics['prediction_acc_no_spread_pct']}%로 기준선({metrics['baseline_home_pct']}%) 수준까지 떨어진다. "
        f"→ 예측력의 대부분은 시장 예측에서 나온다."
    )

    st.subheader("시즌별 홈 승률 추세")
    st.caption(f"{seasons} · 10시즌")
    trends = pd.DataFrame(app_data["season_trends"]).set_index("season")
    st.line_chart(trends[["home_win_rate"]], height=300)
    st.caption("홈 어드밴티지는 시즌마다 53~58% 사이에서 움직인다.")

    c1, c2 = st.columns(2)
    c1.metric("홈 승", f"{home['home_wins']:,}")
    c2.metric("원정 승", f"{home['away_wins']:,}")

# ===================== 승패 요인 =====================
with tab_factors:
    st.subheader("무엇이 승패를 가르나")
    st.caption("표준화 계수 기준 영향력: 턴오버 ≫ 3rd down > 페널티 > 패스야드")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**턴오버 수 → 승률**")
        st.bar_chart(bar_df(fs["turnover"]), y="win_rate", height=260)
        st.caption("턴오버가 늘수록 승률 급락 (0회 72% → 4회 10%)")
    with c2:
        st.markdown("**3rd Down 전환율 → 승률**")
        st.bar_chart(bar_df(fs["third_down"]), y="win_rate", height=260)
        st.caption("공격을 이어가는 능력이 승률과 직결")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**패스야드 → 승률**")
        st.bar_chart(bar_df(fs["passyard"]), y="win_rate", height=260)
        st.caption("영향은 있지만 약한 편")
    with c4:
        st.markdown("**페널티 → 승률**")
        st.bar_chart(bar_df(fs["penalty"]), y="win_rate", height=260)
        st.caption("생각보다 승패와 상관 약함")

    st.subheader("요인별 승패 상관계수")
    cdf = pd.DataFrame({"요인": list(corrs.keys()), "상관계수": list(corrs.values())}).set_index("요인")
    st.bar_chart(cdf, y="상관계수", height=260)

# ===================== 예측 =====================
with tab_predict:
    st.subheader("예측과 설명은 다르다")
    st.caption("경기 '후' 스탯으로 맞히는 건 예측이 아니라 결과 설명(data leakage)이다.")
    c = st.columns(4)
    c[0].metric("기준선(홈팀 찍기)", f"{metrics['baseline_home_pct']}%")
    c[1].metric("설명 모델(경기 후)", f"{metrics['explanation_acc_pct']}%")
    c[2].metric("예측(스프레드 포함)", f"{metrics['prediction_acc_full_pct']}%")
    c[3].metric("예측(스프레드 제외)", f"{metrics['prediction_acc_no_spread_pct']}%",
                delta=f"{round(metrics['prediction_acc_no_spread_pct'] - metrics['prediction_acc_full_pct'], 1)}%p",
                delta_color="inverse")
    st.markdown(
        f"> 스프레드를 빼면 정확도가 기준선({metrics['baseline_home_pct']}%) 수준으로 떨어진다. "
        f"**예측력의 대부분은 베팅 시장(스프레드)에서 온 것**이며, 공개 정보만으로는 시장을 이기기 어렵다."
    )

    st.subheader("이번 주 경기 예측")
    pred = app_data.get("predictions", {"week": None, "games": []})
    if not pred.get("games"):
        st.info("예측할 다가오는 경기가 없습니다 (시즌 종료 등).")
    else:
        st.caption(f"{pred['week']}주차 · 학습된 모델의 홈팀 승리확률")
        rows = [{
            "경기": f"{g['away']} @ {g['home']}",
            "스프레드": g["spread"],
            "홈 승리확률(%)": g["home_win_prob"] if g["home_win_prob"] is not None else None,
        } for g in pred["games"]]
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, width="stretch",
            column_config={"홈 승리확률(%)": st.column_config.ProgressColumn(
                "홈 승리확률(%)", min_value=0, max_value=100, format="%.1f%%")},
        )
        st.caption("※ 이 예측은 사실상 '베팅 시장의 견해'를 반영한 것에 가깝습니다. (정직한 예측)")

# ===================== 팀 탐색 =====================
with tab_team:
    st.subheader("팀별 통계 탐색")
    ts = app_data["team_stats"]
    teams = sorted(ts.keys())
    # 리그 평균 (비교용)
    n = len(ts)
    lg = {
        "win_rate": sum(v["win_rate"] for v in ts.values()) / n,
        "avg_turnover": sum(v["avg_turnover"] for v in ts.values()) / n,
        "avg_third_down_rate": sum(v["avg_third_down_rate"] for v in ts.values()) / n,
        "avg_pass_yards": sum(v["avg_pass_yards"] for v in ts.values()) / n,
    }
    team = st.selectbox("팀 선택", teams, index=teams.index("KC") if "KC" in teams else 0)
    t = ts[team]
    st.caption(f"{seasons} 정규시즌 · {t['games']}경기")
    c = st.columns(4)
    c[0].metric("승률", f"{t['win_rate']}%", delta=f"{round(t['win_rate'] - lg['win_rate'], 1)}%p")
    c[1].metric("평균 턴오버", f"{t['avg_turnover']}", delta=f"{round(t['avg_turnover'] - lg['avg_turnover'], 2)}", delta_color="inverse")
    c[2].metric("평균 3rd down 전환율", f"{t['avg_third_down_rate']}%", delta=f"{round(t['avg_third_down_rate'] - lg['avg_third_down_rate'], 1)}%p")
    c[3].metric("평균 패스야드", f"{t['avg_pass_yards']}", delta=f"{round(t['avg_pass_yards'] - lg['avg_pass_yards'], 1)}")
    st.caption("delta = 리그 평균 대비")

    st.subheader("승률 순위")
    rank = pd.DataFrame([
        {"팀": k, "승률(%)": v["win_rate"], "경기": v["games"], "평균 턴오버": v["avg_turnover"]}
        for k, v in ts.items()
    ]).sort_values("승률(%)", ascending=False).reset_index(drop=True)
    rank.index = rank.index + 1
    st.dataframe(rank, width="stretch", height=360)

# ===================== 방법론 =====================
with tab_method:
    st.subheader("프로젝트 스토리")
    st.markdown(
        "- **문제** — 미식축구를 직접 뛰면서 '경기 흐름이 데이터로 예측될까?'가 궁금했다.\n"
        "- **접근** — nfl_data_py로 10시즌 데이터를 수집·검증·적재하고, 요인 분석 후 로지스틱 회귀로 예측 모델을 만들었다.\n"
        "- **반전** — 경기 후 스탯으로 70% 맞혔지만, 이건 예측이 아니라 '결과 설명'(data leakage)이었다.\n"
        "- **검증** — 경기 전 정보만으로 재설계했고, 스프레드를 빼면 기준선 수준으로 떨어지는 걸 확인했다.\n"
        "- **결론** — 공개 정보만으로는 시장을 이기기 어렵다."
    )
    st.subheader("데이터 파이프라인")
    st.markdown(
        "`pipeline.py`(수집·검증·적재) → `features.py`(피처) → `model.py`(학습) → "
        "`report.py`(집계·산출) → `app.py`(서빙). 무거운 처리는 미리, 앱은 작은 산출물만 읽는다. "
        "매주 GitHub Actions가 자동으로 데이터를 수집·재학습하고, 단위 테스트가 CI로 검증된다."
    )
    st.subheader("기술 스택")
    st.markdown("Python · pandas · scikit-learn · SQLite · Streamlit · GitHub Actions · pytest")
    st.caption("데이터 출처: nfl_data_py (nflverse)")
