"""
report.py — 대시보드가 쓸 '작은 산출물'을 미리 만들어 저장한다.

[왜 필요한가 — 배포 대비 경량화]
app.py가 실행될 때마다 48만 행 pbp를 불러와 집계하면 무겁고, 배포 환경(메모리 제한)에서
터질 수 있다. 그래서 무거운 계산은 여기서 '미리' 해두고:
  - app_data.json : 요인별 승률 · 상관계수 · 시즌 추세 · 팀별 통계 · 이번 주 예측 (작은 숫자들)
  - *.png         : README용 요인 차트
app.py는 이 작은 파일만 읽어 '인터랙티브 차트'로 그린다. (무거운 처리 ↔ 가벼운 서빙 분리)

실행: python report.py   (pipeline.py로 nfl.db를 만든 뒤)
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import features as F
import predict as P

APP_DATA_PATH = "app_data.json"


# ===================== 팀+시즌이 붙은 전체 요인 테이블 =====================

def full_factor_table(pbp: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """team·season까지 포함한 팀-경기 요인 테이블 (팀 탐색·시즌 추세용)."""
    results = F.team_game_results(sched)
    factors = F.aggregate_factors(pbp)
    merged = (results.merge(factors, on=["game_id", "team"], how="inner")
              .merge(sched[["game_id", "season"]], on="game_id", how="left"))
    cols = ["turnover", "passing_yards", "penalty", "third_down_rate"]
    return merged.dropna(subset=cols)


# ===================== 앱이 쓸 작은 데이터 =====================

def home_advantage(sched: pd.DataFrame) -> dict:
    home_wins = int((sched["result"] > 0).sum())
    away_wins = int((sched["result"] < 0).sum())
    ties = int((sched["result"] == 0).sum())
    seasons = sorted(int(s) for s in sched["season"].unique())
    return {
        "home_wins": home_wins, "away_wins": away_wins, "ties": ties,
        "home_win_rate": round(home_wins / (home_wins + away_wins) * 100, 1),
        "seasons": f"{seasons[0]}~{seasons[-1]}",
    }


def turnover_win_rates(ft: pd.DataFrame) -> dict:
    g = ft.groupby("turnover")["won"].mean() * 100
    return {str(int(k)): round(float(v), 1) for k, v in g.items() if k <= 3}


def _bin_series(ft, col, bins, labels):
    b = pd.cut(ft[col], bins, labels=labels)
    g = ft.groupby(b, observed=True)["won"].mean() * 100
    return [{"label": str(k), "win_rate": round(float(v), 1)} for k, v in g.items()]


def factor_series(ft: pd.DataFrame) -> dict:
    """요인별 승률 시리즈 (앱에서 인터랙티브 막대차트로 그림)."""
    tov = ft.groupby("turnover")["won"].mean() * 100
    tov = tov[tov.index <= 4]
    turnover = [{"label": str(int(k)), "win_rate": round(float(v), 1)} for k, v in tov.items()]
    # 라벨 앞에 숫자가 오도록 해서, 차트가 알파벳순 정렬을 해도 오름차순이 유지되게 함
    return {
        "turnover": turnover,
        "third_down": _bin_series(ft, "third_down_rate", [0, .30, .385, .47, 1.0], ["0-30%", "30-38%", "38-47%", "47%+"]),
        "passyard": _bin_series(ft, "passing_yards", [0, 176, 221, 272, 600], ["0-176", "176-221", "221-272", "272+"]),
        "penalty": _bin_series(ft, "penalty", [0, 4, 6, 8, 20], ["0-4", "4-6", "6-8", "8+"]),
    }


def season_trends(sched: pd.DataFrame, ftf: pd.DataFrame) -> list:
    """시즌별 홈 승률·평균 턴오버 (10년치 규모를 눈에 보이게)."""
    tov = ftf.groupby("season")["turnover"].mean()
    rows = []
    for s, g in sched.groupby("season"):
        hw, aw = int((g.result > 0).sum()), int((g.result < 0).sum())
        rows.append({
            "season": int(s),
            "home_win_rate": round(hw / (hw + aw) * 100, 1),
            "avg_turnover": round(float(tov.get(s, float("nan"))), 2),
        })
    return rows


def team_stats(ftf: pd.DataFrame) -> dict:
    """팀별 통계 (팀 탐색 탭용)."""
    out = {}
    for team, g in ftf.groupby("team"):
        out[str(team)] = {
            "games": int(len(g)),
            "win_rate": round(g["won"].mean() * 100, 1),
            "avg_turnover": round(float(g["turnover"].mean()), 2),
            "avg_third_down_rate": round(float(g["third_down_rate"].mean()) * 100, 1),
            "avg_pass_yards": round(float(g["passing_yards"].mean()), 1),
        }
    return out


def build_predictions() -> dict:
    """이번 주 경기 예측을 미리 계산해 작게 저장 (app은 nfl.db 없이 이걸 읽음)."""
    pred = P.predict_week()
    if pred is None or pred.empty:
        return {"week": None, "games": []}
    games = [{
        "away": r["away_team"], "home": r["home_team"],
        "spread": None if pd.isna(r["spread_line"]) else float(r["spread_line"]),
        "home_win_prob": None if pd.isna(r["home_win_prob"]) else float(r["home_win_prob"]),
    } for _, r in pred.iterrows()]
    return {"week": int(pred["week"].iloc[0]), "games": games}


# ===================== README용 차트 (PNG) =====================

def make_charts(ft: pd.DataFrame, corrs: pd.Series) -> None:
    def bar(x, y, title, xlabel, path):
        plt.figure(); plt.bar([str(i) for i in x], y)
        plt.title(title); plt.xlabel(xlabel); plt.ylabel("Win Rate %")
        plt.tight_layout(); plt.savefig(path); plt.close()

    tov = ft.groupby("turnover")["won"].mean() * 100
    tov = tov[tov.index <= 4]
    bar(tov.index.astype(int), tov.values, "Turnover vs Win Rate", "Turnovers", "turnover_winrate.png")

    plt.figure(); plt.bar(corrs.index, corrs.values)
    plt.title("Correlation with Win"); plt.ylabel("Correlation")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.tight_layout(); plt.savefig("correlation_summary.png"); plt.close()


# ===================== 엔트리포인트 =====================

def run():
    pbp, sched = F.load_tables()
    ft = F.build_factor_table(pbp, sched)          # [won + 요인] (dropna)
    ftf = full_factor_table(pbp, sched)            # + team, season
    corrs = F.correlations(ft)

    app_data = {
        "home_advantage": home_advantage(sched),
        "turnover_win_rates": turnover_win_rates(ft),
        "correlations": {k: round(float(v), 3) for k, v in corrs.items()},
        "factor_series": factor_series(ft),
        "season_trends": season_trends(sched, ftf),
        "team_stats": team_stats(ftf),
        "predictions": build_predictions(),
    }
    with open(APP_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(app_data, f, ensure_ascii=False, indent=2)

    make_charts(ft, corrs)

    print(f"저장 완료: {APP_DATA_PATH}")
    print(f"  - 시즌 추세 {len(app_data['season_trends'])}개, 팀 {len(app_data['team_stats'])}개, "
          f"이번 주 예측 {len(app_data['predictions']['games'])}경기")


if __name__ == "__main__":
    run()
