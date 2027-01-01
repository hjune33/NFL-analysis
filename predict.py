"""
predict.py — 이번 주(다가오는) 경기 예측

model.py가 저장한 예측 모델(model_pregame.pkl)을 불러와,
아직 안 치러진 '가장 가까운 주차'의 경기들에 대해 홈팀 승리 확률을 예측한다.

[정직한 예측 — 이 프로젝트의 핵심 태도]
우리는 앞서 "스프레드를 빼면 예측력이 기준선 수준"임을 확인했다.
즉 이 예측은 사실상 '베팅 시장의 견해를 읽는 것'에 가깝다.
그래서 결과에 그 한계를 함께 표시한다. (예측을 과장하지 않음)

실행: python predict.py
"""

import pickle
import sqlite3

import pandas as pd

DB_PATH = "nfl.db"
MODEL_PATH = "model_pregame.pkl"


def load_model(path: str = MODEL_PATH):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["features"]


def get_upcoming_games(db_path: str = DB_PATH) -> pd.DataFrame:
    """가장 최근 시즌에서 아직 안 치러진 '가장 가까운 주차'의 경기들을 반환."""
    conn = sqlite3.connect(db_path)
    try:
        sched = pd.read_sql("SELECT * FROM schedules", conn)
    finally:
        conn.close()

    season = int(sched["season"].max())
    cur = sched[sched["season"] == season]
    unplayed = cur[cur["home_score"].isna()]           # 점수 없음 = 아직 안 함
    if unplayed.empty:
        return unplayed
    next_week = int(unplayed["week"].min())             # 가장 가까운 주차 = '이번 주'
    return unplayed[unplayed["week"] == next_week].copy()


def predict_week(db_path: str = DB_PATH, model_path: str = MODEL_PATH) -> pd.DataFrame:
    model, feats = load_model(model_path)
    games = get_upcoming_games(db_path)
    if games.empty:
        return games

    # 스프레드가 있는 경기만 '신뢰 가능한 예측' 대상 (모델의 핵심 feature이므로)
    games = games.copy()
    has_spread = games["spread_line"].notna() & games[feats].notna().all(axis=1)

    out = games[["week", "gameday", "home_team", "away_team", "spread_line"]].copy()
    out["home_win_prob"] = pd.NA

    usable = games[has_spread]
    if not usable.empty:
        proba = model.predict_proba(usable[feats])[:, 1]  # 홈팀 승리 확률
        out.loc[usable.index, "home_win_prob"] = (proba * 100).round(1)

    return out


def main():
    df = predict_week()
    if df.empty:
        print("예측할 다가오는 경기가 없습니다. (시즌 종료 등)")
        return

    week = int(df["week"].iloc[0])
    print(f"=== {week}주차 경기 예측 ({df['gameday'].min()} ~ {df['gameday'].max()}) ===\n")

    for _, r in df.iterrows():
        match = f"{r['away_team']} @ {r['home_team']}"
        if pd.isna(r["home_win_prob"]):
            print(f"  {match:14s}  예측 보류 (스프레드 없음)")
            continue
        p = float(r["home_win_prob"])
        pick = r["home_team"] if p >= 50 else r["away_team"]
        print(f"  {match:14s}  홈 승리확률 {p:5.1f}%  →  예측: {pick}")

    print("\n※ 정직한 해석: 이 모델은 스프레드를 빼면 예측력이 기준선 수준임을 이미 확인했다.")
    print("  따라서 위 예측은 사실상 '베팅 시장(스프레드)의 견해'를 반영한 것에 가깝다.")


if __name__ == "__main__":
    main()
