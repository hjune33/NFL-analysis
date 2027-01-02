"""
핵심 함수 단위 테스트.

DB나 네트워크 없이, 작은 가짜 데이터(DataFrame)로 로직만 검증한다.
- 빠르고(수 초), 외부 의존이 없어 CI에서 매번 안전하게 돈다.
- 검증 레이어가 '나쁜 데이터'를 실제로 막는지, 집계 로직이 맞는지를 확인.

실행: pytest -q
"""

import pandas as pd
import pytest

import pipeline
import features as F


# ---------- 데이터 검증 레이어 ----------

def _good_schedules():
    return pd.DataFrame({
        "game_id": ["g1", "g2"],
        "season": [2025, 2025],
        "week": [1, 1],
        "gameday": ["2025-09-07", "2025-09-07"],
        "game_type": ["REG", "REG"],
        "home_team": ["AAA", "BBB"],
        "away_team": ["CCC", "DDD"],
        "home_score": [20, 10],
        "away_score": [17, 24],
        "result": [3, -14],
        "home_rest": [7, 7],
        "away_rest": [7, 7],
        "div_game": [0, 1],
        "spread_line": [-2.5, 3.0],
    })


def test_validate_schedules_ok():
    # 정상 데이터는 예외 없이 통과(경고 목록 반환)
    warnings = pipeline.validate_schedules(_good_schedules())
    assert isinstance(warnings, list)


def test_validate_schedules_missing_column():
    bad = _good_schedules().drop(columns=["spread_line"])
    with pytest.raises(pipeline.DataQualityError):
        pipeline.validate_schedules(bad)


def test_validate_schedules_duplicate_game_id():
    bad = _good_schedules()
    bad.loc[1, "game_id"] = "g1"  # 기본키 중복
    with pytest.raises(pipeline.DataQualityError):
        pipeline.validate_schedules(bad)


def test_validate_schedules_negative_score():
    bad = _good_schedules()
    bad.loc[0, "home_score"] = -5  # 음수 점수 = 데이터 오류
    with pytest.raises(pipeline.DataQualityError):
        pipeline.validate_schedules(bad)


def test_validate_pbp_null_game_id():
    bad = pd.DataFrame({
        "game_id": ["g1", None],
        "season": [2025, 2025],
        "posteam": ["AAA", "BBB"],
        "penalty_team": ["AAA", "BBB"],
        "fumble_lost": [0, 1],
        "interception": [1, 0],
        "passing_yards": [10, 20],
        "penalty": [1, 1],
        "third_down_converted": [1, 0],
        "third_down_failed": [0, 1],
    })
    with pytest.raises(pipeline.DataQualityError):
        pipeline.validate_pbp(bad)


# ---------- 집계/피처 로직 ----------

def test_team_game_results_win_flags():
    # result > 0 이면 홈 승, < 0 이면 원정 승
    res = F.team_game_results(_good_schedules())
    g1_home = res[(res.game_id == "g1") & (res.team == "AAA")]["won"].iloc[0]
    g1_away = res[(res.game_id == "g1") & (res.team == "CCC")]["won"].iloc[0]
    assert g1_home == True and g1_away == False


def test_aggregate_factors_turnover_sum():
    # 턴오버 = fumble_lost + interception, 팀-경기 단위 합산
    pbp = pd.DataFrame({
        "game_id": ["g1", "g1", "g1"],
        "season": [2025, 2025, 2025],
        "posteam": ["AAA", "AAA", "AAA"],
        "penalty_team": ["AAA", "AAA", "AAA"],
        "fumble_lost": [1, 0, 1],
        "interception": [0, 1, 0],
        "passing_yards": [10, 20, 30],
        "penalty": [1, 0, 1],
        "third_down_converted": [1, 1, 0],
        "third_down_failed": [0, 0, 1],
    })
    out = F.aggregate_factors(pbp)
    row = out[(out.game_id == "g1") & (out.team == "AAA")].iloc[0]
    assert row["turnover"] == 3            # 1+0+1 fumbles + 0+1+0 int
    assert row["passing_yards"] == 60      # 10+20+30
    assert row["third_down_rate"] == pytest.approx(2 / 3)  # 2 성공 / 3 시도


def test_pregame_table_home_win():
    pg = F.pregame_table(_good_schedules())
    assert set(["home_win"] + F.PREGAME_FEATURES).issubset(pg.columns)
    # g1: 홈 20 vs 원정 17 -> home_win = 1
    assert pg["home_win"].iloc[0] == 1
