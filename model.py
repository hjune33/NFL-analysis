"""
model.py — 설명 모델 + 예측 모델을 '실제로' 학습하고 결과를 저장한다.

원래 explore.py에서는 evaluate() 함수가 정의만 되고 호출되지 않았고,
대시보드의 67%·49% 같은 숫자는 코드에 손으로 박혀 있었습니다.
이 모듈은 그 숫자들을 '매번 실제 학습으로 계산'해서 파일로 저장합니다.

- 설명 모델: 경기 '후' 요인(턴오버 등)으로 승패를 맞춤.
             주의 - 경기 후 스탯이라 data leakage. '예측'이 아니라 '요인 기여도 설명'용.
- 예측 모델: 경기 '전' 정보(휴식일·디비전·스프레드)로 홈팀 승리를 예측.
             스프레드 포함/제외 두 버전을 비교해 예측력의 출처를 검증.

산출물:
- model_pregame.pkl : 학습된 예측 모델 (predict.py의 '이번 주 예측'이 사용)
- metrics.json      : 실제 계산된 수치들 (app.py가 읽어서 표시 -> 하드코딩 제거)

실행: python model.py
"""

import json
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import features as F

RANDOM_STATE = 42
MODEL_PATH = "model_pregame.pkl"
METRICS_PATH = "metrics.json"


def train_explanation_model(factor_table):
    """경기 후 요인 -> 승패. 표준화해서 계수 크기를 공정하게 비교."""
    X = factor_table.drop(columns="won")
    y = factor_table["won"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(X_tr, y_tr)
    acc = clf.score(X_te, y_te)
    coefs = dict(zip(X.columns, clf.named_steps["logisticregression"].coef_[0]))
    return clf, acc, coefs


def train_prediction_model(pregame, feature_cols):
    """경기 전 정보 -> 홈팀 승리. (test 정확도 반환)"""
    X = pregame[feature_cols]
    y = pregame["home_win"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_tr, y_tr)
    return clf, clf.score(X_te, y_te)


def run():
    pbp, sched = F.load_tables()
    seasons = sorted(int(s) for s in sched["season"].unique())

    # --- 설명 모델 ---
    factor_table = F.build_factor_table(pbp, sched)
    _, expl_acc, coefs = train_explanation_model(factor_table)

    # --- 예측 모델 ---
    pregame = F.pregame_table(sched)
    baseline = pregame["home_win"].mean()  # 무조건 홈팀 찍기
    full_model, acc_full = train_prediction_model(pregame, F.PREGAME_FEATURES)
    no_spread_cols = [c for c in F.PREGAME_FEATURES if c != "spread_line"]
    _, acc_no_spread = train_prediction_model(pregame, no_spread_cols)

    # --- 저장 (1) 예측 모델: predict.py가 '이번 주 예측'에 사용 ---
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": full_model, "features": F.PREGAME_FEATURES}, f)

    # --- 저장 (2) 지표: app.py가 읽어서 표시 (하드코딩 제거) ---
    metrics = {
        "seasons": f"{seasons[0]}~{seasons[-1]}",
        "n_games": int(len(pregame)),
        "baseline_home_pct": round(baseline * 100, 1),
        "explanation_acc_pct": round(expl_acc * 100, 1),
        "prediction_acc_full_pct": round(acc_full * 100, 1),
        "prediction_acc_no_spread_pct": round(acc_no_spread * 100, 1),
        "coefficients": {k: round(float(v), 3) for k, v in coefs.items()},
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # --- 요약 출력 ---
    print(f"=== 학습 완료 ({metrics['seasons']}, 정규시즌 {metrics['n_games']:,}경기) ===")
    print(f"기준선(홈팀 찍기)       : {metrics['baseline_home_pct']}%")
    print(f"설명 모델(경기 후)      : {metrics['explanation_acc_pct']}%  <- leakage, 설명용")
    print(f"예측 모델(스프레드 포함): {metrics['prediction_acc_full_pct']}%")
    print(f"예측 모델(스프레드 제외): {metrics['prediction_acc_no_spread_pct']}%  <- 급락하면 예측력이 스프레드에서 온 것")
    print("\n설명 모델 요인 계수(표준화, 절댓값 클수록 영향 큼):")
    for k, v in sorted(coefs.items(), key=lambda x: -abs(x[1])):
        print(f"  {k:18s} {v:+.3f}")
    print(f"\n저장: {MODEL_PATH}, {METRICS_PATH}")


if __name__ == "__main__":
    run()
