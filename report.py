"""
report.py — 대시보드가 쓸 '작은 산출물'을 미리 만들어 저장한다.

[왜 필요한가 — 배포 대비 경량화]
app.py가 실행될 때마다 48만 행 pbp를 불러와 집계하면 무겁고, 배포 환경(메모리 제한)에서
터질 수 있다. 그래서 무거운 계산은 여기서 '미리' 해두고:
  - app_data.json : 홈 어드밴티지 · 턴오버별 승률 · 요인 상관계수 (작은 숫자들)
  - *.png         : 요인별 승률 차트
app.py는 이 작은 파일들만 읽어 화면에 뿌린다. (무거운 처리 ↔ 가벼운 서빙 분리)

실행: python report.py   (pipeline.py로 nfl.db를 만든 뒤)
"""

import json

import matplotlib
matplotlib.use("Agg")  # 화면 없는 환경에서도 그림 저장 가능하게
import matplotlib.pyplot as plt
import pandas as pd

import features as F
import predict as P

APP_DATA_PATH = "app_data.json"


def home_advantage(sched: pd.DataFrame) -> dict:
    home_wins = int((sched["result"] > 0).sum())
    away_wins = int((sched["result"] < 0).sum())
    ties = int((sched["result"] == 0).sum())
    decided = home_wins + away_wins  # 무승부 제외
    seasons = sorted(int(s) for s in sched["season"].unique())
    return {
        "home_wins": home_wins,
        "away_wins": away_wins,
        "ties": ties,
        "home_win_rate": round(home_wins / decided * 100, 1),
        "seasons": f"{seasons[0]}~{seasons[-1]}",
    }


def turnover_win_rates(factor_table: pd.DataFrame) -> dict:
    """턴오버 개수(0~3)별 승률(%). 슬라이더 + 차트에서 사용."""
    g = factor_table.groupby("turnover")["won"].mean() * 100
    return {str(int(k)): round(float(v), 1) for k, v in g.items() if k <= 3}


def _bar(x, y, title, xlabel, path):
    plt.figure()
    plt.bar([str(i) for i in x], y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Win Rate")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def make_charts(factor_table: pd.DataFrame, corrs: pd.Series) -> None:
    ft = factor_table

    # 턴오버 (개수별)
    tov = ft.groupby("turnover")["won"].mean() * 100
    tov = tov[tov.index <= 4]
    _bar(tov.index.astype(int), tov.values, "Turnover vs Win Rate", "Turnovers", "turnover_winrate.png")

    # 3rd down 전환율 (구간)
    ft = ft.assign(td_bin=pd.cut(ft["third_down_rate"], [0, .30, .385, .47, 1.0],
                                 labels=["~30%", "30~38%", "38~47%", "47%+"]))
    td = ft.groupby("td_bin", observed=True)["won"].mean() * 100
    _bar(td.index, td.values, "Third-down conversion vs Win Rate", "3rd-down rate", "thirddown_winrate.png")

    # 패스 야드 (구간)
    ft = ft.assign(py_bin=pd.cut(ft["passing_yards"], [0, 176, 221, 272, 600],
                                 labels=["~176", "176~221", "221~272", "272+"]))
    py = ft.groupby("py_bin", observed=True)["won"].mean() * 100
    _bar(py.index, py.values, "Pass Yards vs Win Rate", "Pass Yards", "passyard_winrate.png")

    # 페널티 (구간)
    ft = ft.assign(pen_bin=pd.cut(ft["penalty"], [0, 4, 6, 8, 20],
                                  labels=["~4", "4~6", "6~8", "8+"]))
    pen = ft.groupby("pen_bin", observed=True)["won"].mean() * 100
    _bar(pen.index, pen.values, "Penalty vs Win Rate", "Penalties", "penalty_winrate.png")

    # 상관계수 종합
    plt.figure()
    plt.bar(corrs.index, corrs.values)
    plt.title("Correlation with Win")
    plt.ylabel("Correlation")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    plt.savefig("correlation_summary.png")
    plt.close()


def build_predictions() -> dict:
    """이번 주 경기 예측을 미리 계산해 작게 저장 (app은 nfl.db 없이 이걸 읽음)."""
    pred = P.predict_week()
    if pred is None or pred.empty:
        return {"week": None, "games": []}
    games = []
    for _, r in pred.iterrows():
        prob = r["home_win_prob"]
        games.append({
            "away": r["away_team"],
            "home": r["home_team"],
            "spread": None if pd.isna(r["spread_line"]) else float(r["spread_line"]),
            "home_win_prob": None if pd.isna(prob) else float(prob),
        })
    return {"week": int(pred["week"].iloc[0]), "games": games}


def run():
    pbp, sched = F.load_tables()
    factor_table = F.build_factor_table(pbp, sched)
    corrs = F.correlations(factor_table)

    app_data = {
        "home_advantage": home_advantage(sched),
        "turnover_win_rates": turnover_win_rates(factor_table),
        "correlations": {k: round(float(v), 3) for k, v in corrs.items()},
        "predictions": build_predictions(),
    }
    with open(APP_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(app_data, f, ensure_ascii=False, indent=2)

    make_charts(factor_table, corrs)

    print(f"저장 완료: {APP_DATA_PATH} + 차트 5개 (PNG)")
    print(json.dumps(app_data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
