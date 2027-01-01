"""
pipeline.py — NFL 데이터 수집·검증·적재 파이프라인

한 파일에 섞여 있던 데이터 처리 로직을 독립 모듈로 분리했습니다.
흐름: 수집(fetch) → 검증(validate) → 적재(load, 증분)

- 수집: nflverse(공개 데이터)에서 schedules(경기 일정/결과)와 pbp(play-by-play)를 가져옴
- 검증: 적재 전에 데이터 품질을 자동 점검 (결측·중복·스키마·값 범위)
        -> 문제가 있으면 적재를 막아, "신뢰할 수 있는 데이터"만 DB에 들어가게 함
- 적재: SQLite에 저장. 이미 받은 시즌은 건너뛰는 '증분 적재'로 불필요한 재다운로드를 피함

실행:
    python pipeline.py --start 2016 --end 2025      # 10년치 수집·검증·적재
    python pipeline.py --start 2025 --end 2025       # 한 시즌만 갱신(주간 자동화용)
"""

import argparse
import sqlite3
import sys
import time

import pandas as pd
import nfl_data_py as nfl

DB_PATH = "nfl.db"

# schedules는 nflverse github에서 직접 읽음 (어느 환경에서나 동작)
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

# pbp에서 실제로 쓰는 컬럼만 선택 -> 10년치도 메모리 부담이 작음 (핵심 최적화)
PBP_COLUMNS = [
    "game_id", "season", "posteam", "penalty_team",
    "fumble_lost", "interception", "passing_yards",
    "penalty", "third_down_converted", "third_down_failed",
]

SCHED_COLUMNS = [
    "game_id", "season", "week", "gameday", "game_type",
    "home_team", "away_team", "home_score", "away_score", "result",
    "home_rest", "away_rest", "div_game", "spread_line",
]


# ===================== 1. 수집 (fetch) =====================

def fetch_schedules() -> pd.DataFrame:
    """경기 일정·결과(스프레드 포함)를 nflverse에서 가져온다."""
    df = pd.read_csv(GAMES_URL)
    keep = [c for c in SCHED_COLUMNS if c in df.columns]
    return df[keep].copy()


def fetch_pbp(years: list[int]) -> pd.DataFrame:
    """play-by-play 데이터를 필요한 컬럼만 가져온다."""
    df = nfl.import_pbp_data(years, columns=PBP_COLUMNS, downcast=True)
    keep = [c for c in PBP_COLUMNS if c in df.columns]
    return df[keep].copy()


# ===================== 2. 검증 (validate) =====================
# 적재 전에 데이터 품질을 점검. 문제가 있으면 예외를 던져 적재를 멈춘다.
# "테스트 가능한 데이터 파이프라인"의 핵심 단계.

class DataQualityError(Exception):
    pass


def validate_schedules(df: pd.DataFrame) -> list[str]:
    """schedules 품질 점검. 통과하면 경고 목록(있으면)을 반환, 치명적이면 예외."""
    problems = []

    # (1) 필수 컬럼 존재 (스키마 검증)
    missing = [c for c in SCHED_COLUMNS if c not in df.columns]
    if missing:
        raise DataQualityError(f"schedules 필수 컬럼 누락: {missing}")

    # (2) 빈 데이터 방지
    if len(df) == 0:
        raise DataQualityError("schedules가 비어 있습니다.")

    # (3) 기본키(game_id) 중복 금지
    dups = int(df["game_id"].duplicated().sum())
    if dups > 0:
        raise DataQualityError(f"schedules game_id 중복 {dups}건")

    # (4) 값 범위 sanity check: 점수는 음수가 될 수 없음
    played = df.dropna(subset=["home_score", "away_score"])
    bad_scores = int(((played["home_score"] < 0) | (played["away_score"] < 0)).sum())
    if bad_scores > 0:
        raise DataQualityError(f"음수 점수 {bad_scores}건 (데이터 오류)")

    # (5) 경고 수준: 끝난 경기인데 결과(result)가 비어 있는 경우
    finished_no_result = int(played["result"].isna().sum())
    if finished_no_result > 0:
        problems.append(f"[경고] 점수는 있는데 result 결측 {finished_no_result}건")

    return problems


def validate_pbp(df: pd.DataFrame) -> list[str]:
    """pbp 품질 점검."""
    problems = []

    missing = [c for c in PBP_COLUMNS if c not in df.columns]
    if missing:
        raise DataQualityError(f"pbp 필수 컬럼 누락: {missing}")

    if len(df) == 0:
        raise DataQualityError("pbp가 비어 있습니다.")

    # game_id 결측은 집계 키가 깨지는 치명적 문제
    null_gid = int(df["game_id"].isna().sum())
    if null_gid > 0:
        raise DataQualityError(f"pbp game_id 결측 {null_gid}건")

    # 경고: 시즌별 플레이 수가 비정상적으로 적으면 수집이 덜 된 것일 수 있음
    per_season = df.groupby("season").size()
    thin = per_season[per_season < 20000]
    if len(thin) > 0:
        problems.append(f"[경고] 플레이 수가 적은 시즌: {dict(thin)}")

    return problems


# ===================== 3. 적재 (load, 증분) =====================

def get_loaded_seasons(conn: sqlite3.Connection, table: str) -> set[int]:
    """DB에 이미 적재된 시즌 집합을 반환 (없으면 빈 집합)."""
    try:
        seasons = pd.read_sql(f"SELECT DISTINCT season FROM {table}", conn)
        return set(int(s) for s in seasons["season"])
    except Exception:
        return set()  # 테이블이 아직 없음


def load_pbp(conn: sqlite3.Connection, years: list[int]) -> None:
    """pbp를 증분 적재. 이미 있는 시즌은 건너뛴다."""
    already = get_loaded_seasons(conn, "pbp")
    todo = [y for y in years if y not in already]
    if not todo:
        print(f"  pbp: {years} 모두 이미 적재됨 — 건너뜀")
        return

    print(f"  pbp: 새로 받을 시즌 {todo} (기존 {sorted(already) or '없음'})")
    df = fetch_pbp(todo)
    warnings = validate_pbp(df)
    for w in warnings:
        print("   ", w)
    df.to_sql("pbp", conn, if_exists="append", index=False)
    print(f"  pbp: {len(df):,}행 적재 완료")


def load_schedules(conn: sqlite3.Connection) -> None:
    """schedules는 과거 경기도 스프레드 등이 갱신될 수 있어 매번 통째로 새로 쓴다."""
    df = fetch_schedules()
    warnings = validate_schedules(df)
    for w in warnings:
        print("   ", w)
    df.to_sql("schedules", conn, if_exists="replace", index=False)
    print(f"  schedules: {len(df):,}행 적재 완료 (시즌 {int(df['season'].min())}~{int(df['season'].max())})")


def ensure_indexes(conn: sqlite3.Connection) -> None:
    """조회 속도를 위한 인덱스 (집계는 game_id 기준 조인이 많음)."""
    cur = conn.cursor()
    cur.execute("CREATE INDEX IF NOT EXISTS idx_pbp_game ON pbp(game_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_sched_game ON schedules(game_id)")
    conn.commit()


# ===================== 엔트리포인트 =====================

def run(start: int, end: int) -> None:
    years = list(range(start, end + 1))
    print(f"=== NFL 데이터 파이프라인: {start}~{end} ===")
    t0 = time.time()
    conn = sqlite3.connect(DB_PATH)
    try:
        print("[1/3] schedules 수집·검증·적재")
        load_schedules(conn)
        print("[2/3] pbp 수집·검증·적재 (증분)")
        load_pbp(conn, years)
        print("[3/3] 인덱스 생성")
        ensure_indexes(conn)
    except DataQualityError as e:
        print(f"\n!! 데이터 품질 검증 실패 — 적재 중단: {e}")
        conn.close()
        sys.exit(1)
    conn.close()
    print(f"=== 완료 ({time.time() - t0:.1f}s) ===")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="NFL 데이터 수집·검증·적재 파이프라인")
    p.add_argument("--start", type=int, default=2016, help="시작 시즌")
    p.add_argument("--end", type=int, default=2025, help="끝 시즌")
    args = p.parse_args()
    run(args.start, args.end)
