"""
features.py — 적재된 데이터(nfl.db)에서 분석·모델용 feature를 만든다.

원래 explore.py 한 파일에 섞여 있던 '집계' 로직을 함수로 분리했습니다.
- DB에서 읽기만 하고(수집은 pipeline.py 담당), 팀-경기 단위 feature를 계산
- 크게 두 종류의 feature:
    (A) 경기 '후' 요인  : 턴오버·패스야드·페널티·3rd down 전환율  -> 요인 분석 / 설명 모델용
    (B) 경기 '전' 정보  : 홈/원정 휴식일·디비전경기·스프레드        -> 예측 모델용

app.py와 model.py가 이 함수들을 그대로 가져다 씁니다(로직 중복 제거).
"""

import sqlite3
import pandas as pd

DB_PATH = "nfl.db"


# ===================== DB 읽기 =====================

def load_tables(db_path: str = DB_PATH, seasons: list[int] | None = None):
    """DB에서 pbp, 정규시즌 schedules를 읽어온다. seasons로 시즌 필터 가능."""
    conn = sqlite3.connect(db_path)
    try:
        pbp = pd.read_sql("SELECT * FROM pbp", conn)
        sched = pd.read_sql("SELECT * FROM schedules WHERE game_type = 'REG'", conn)
    finally:
        conn.close()

    # seasons 미지정 시, pbp가 실제로 가진 시즌에 schedules도 맞춘다
    # -> 요인 분석(pbp 필요)과 예측 모델(schedules)의 기간을 일치시키기 위함
    if seasons is None:
        seasons = sorted(int(s) for s in pbp["season"].unique())
    pbp = pbp[pbp["season"].isin(seasons)]
    sched = sched[sched["season"].isin(seasons)]
    return pbp, sched


# ===================== 팀-경기 단위 승패 =====================

def team_game_results(sched: pd.DataFrame) -> pd.DataFrame:
    """경기 1건을 홈/원정 2행(팀 관점)으로 펼치고 승패(won)를 붙인다."""
    home = sched[["game_id", "home_team", "result"]].rename(columns={"home_team": "team"})
    home["won"] = home["result"] > 0

    away = sched[["game_id", "away_team", "result"]].rename(columns={"away_team": "team"})
    away["won"] = away["result"] < 0

    return pd.concat([home, away], ignore_index=True)[["game_id", "team", "won"]]


# ===================== 경기 후 요인 집계 =====================

def aggregate_factors(pbp: pd.DataFrame) -> pd.DataFrame:
    """팀-경기 단위로 턴오버·패스야드·페널티·3rd down 전환율을 집계해 하나의 표로."""
    # 턴오버 = 펌블 로스트 + 인터셉트
    turnovers = pbp.groupby(["game_id", "posteam"])[["fumble_lost", "interception"]].sum()
    turnovers["turnover"] = turnovers["fumble_lost"] + turnovers["interception"]
    turnovers = turnovers.reset_index()[["game_id", "posteam", "turnover"]]

    # 패스 야드
    pass_yards = (pbp.groupby(["game_id", "posteam"])["passing_yards"].sum()
                  .reset_index())

    # 페널티 (penalty_team 기준)
    penalties = (pbp.groupby(["game_id", "penalty_team"])["penalty"].sum()
                 .reset_index().rename(columns={"penalty_team": "posteam"}))

    # 3rd down 전환율 = 성공 / (성공 + 실패)
    td = pbp.groupby(["game_id", "posteam"])[["third_down_converted", "third_down_failed"]].sum()
    td["attempts"] = td["third_down_converted"] + td["third_down_failed"]
    td["third_down_rate"] = td["third_down_converted"] / td["attempts"]
    td = td.reset_index()[["game_id", "posteam", "third_down_rate"]]

    # 하나로 병합 (game_id + posteam 기준)
    out = turnovers
    for other in (pass_yards, penalties, td):
        out = out.merge(other, on=["game_id", "posteam"], how="outer")
    return out.rename(columns={"posteam": "team"})


def build_factor_table(pbp: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """승패 + 4개 요인을 합친 분석/설명모델용 표. (결측 행은 제거)"""
    results = team_game_results(sched)
    factors = aggregate_factors(pbp)
    merged = results.merge(factors, on=["game_id", "team"], how="inner")
    cols = ["won", "turnover", "passing_yards", "penalty", "third_down_rate"]
    return merged[cols].dropna()


def correlations(factor_table: pd.DataFrame) -> pd.Series:
    """각 요인과 승패(won)의 상관계수."""
    return factor_table.corr()["won"].drop("won").sort_values()


# ===================== 경기 전 예측용 feature =====================

PREGAME_FEATURES = ["home_rest", "away_rest", "div_game", "spread_line"]


def pregame_table(sched: pd.DataFrame) -> pd.DataFrame:
    """홈팀 승리(home_win) + 경기 전 feature. 결측 제거."""
    df = sched.copy()
    df["home_win"] = (df["home_score"] > df["away_score"]).astype("Int64")
    cols = ["home_win"] + PREGAME_FEATURES
    return df.dropna(subset=["home_score", "away_score"])[cols].dropna()


# ===================== 빠른 확인용 =====================

if __name__ == "__main__":
    pbp, sched = load_tables()
    print(f"pbp {len(pbp):,}행 / 정규시즌 경기 {len(sched):,}건 "
          f"(시즌 {int(sched['season'].min())}~{int(sched['season'].max())})")

    ft = build_factor_table(pbp, sched)
    print(f"\n[요인 표] {len(ft):,}행 (팀-경기)")
    print("요인별 승패 상관계수:")
    print(correlations(ft).round(3).to_string())

    pg = pregame_table(sched)
    print(f"\n[경기 전 feature] {len(pg):,}행, 홈 승률 {pg['home_win'].mean() * 100:.1f}%")
