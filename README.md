# 🏈 NFL 승패 데이터 분석

> 공개 데이터만으로 NFL 경기를 예측할 수 있을까? — 데이터 수집·검증 파이프라인 위에서 승패 요인을 분석하고, 예측 가능성을 **정직하게 검증**한 데이터 프로젝트.

[![CI](https://github.com/hjune33/NFL-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/hjune33/NFL-analysis/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-ff4b4b?logo=streamlit&logoColor=white)](https://nfl-analysis-nphnvshn9xp9m88thb4bgm.streamlit.app/)

**🔗 라이브 데모 → https://nfl-analysis-nphnvshn9xp9m88thb4bgm.streamlit.app/**

---

## 한 줄 결론

**공개 정보만으로는 NFL 승부 예측에서 베팅 시장을 이기기 어렵다.** 예측력의 대부분이 베팅 스프레드(시장 예측)에서 나오기 때문이다.

## 프로젝트 스토리

**문제** — 미식축구를 직접 뛰면서 "경기 흐름이 데이터로 예측될까?"가 궁금했다.

**접근** — `nfl_data_py`로 10시즌(2016~2025, 약 48만 플레이)을 수집해 SQLite에 적재하고, 승패 요인을 분석한 뒤 로지스틱 회귀로 예측 모델을 만들었다.

**반전 (data leakage)** — 경기 *후* 스탯(박스스코어)으로 승패를 70% 맞혔지만, 이건 "예측"이 아니라 "결과 설명"이었다. 끝난 경기의 스탯으로 그 경기를 맞히는 건 정답을 보고 푸는 것과 같다 — 즉 **data leakage**.

**검증** — 경기 *전* 정보(휴식일·디비전 여부·스프레드)만으로 다시 설계했다. 스프레드를 빼자 정확도가 기준선 수준으로 급락 → **예측력의 출처가 시장 예측**임을 규명했다.

## 주요 결과 (정규시즌 2,639경기)

| 구분 | 정확도 | 의미 |
| --- | --- | --- |
| 기준선 (홈팀 찍기) | 54.5% | 아무 정보 없이 홈팀만 찍은 수준 |
| 설명 모델 (경기 후) | 70.2% | leakage 포함 — 예측이 아니라 결과 설명 |
| 예측 모델 (스프레드 포함) | 69.3% | 경기 전 정보로 예측 |
| **예측 모델 (스프레드 제외)** | **54.7%** | **기준선과 거의 동일 → 예측력은 시장에서 온다** |

**요인 중요도(표준화 계수):** 턴오버(-0.89) ≫ 3rd down 전환율(+0.62) > 페널티(-0.12) > 패스야드(+0.03). 승부는 실책 방지와 공격 지속력이 가른다.

![턴오버와 승률](turnover_winrate.png)
![요인별 승패 상관계수](correlation_summary.png)

## 아키텍처

```
nflverse → pipeline.py → features.py → model.py  ┐
          (수집·검증·적재)   (피처)      (학습)    ├→ app.py (대시보드)
                                      report.py  ┘   (작은 산출물만 읽음)
                                      predict.py → 이번 주 경기 예측
```

**설계 원칙 — 무거운 처리 / 가벼운 서빙 분리:** 무거운 데이터 처리(48만 행 집계·학습)는 오프라인에서 미리 실행해 작은 파일(`metrics.json`, `app_data.json`, `*.png`)로 저장하고, 대시보드는 그 작은 파일만 읽는다. 덕분에 배포 환경(메모리 제한)에서도 안전하게 돈다.

## 데이터 엔지니어링 특징

- **수집·검증·적재 파이프라인** — 필요 컬럼만 선택, 이미 받은 시즌은 건너뛰는 증분 적재
- **데이터 품질 검증 레이어** — 적재 전 스키마·결측·기본키 중복·값 범위 점검, 문제 시 파이프라인 중단
- **주간 자동화** — GitHub Actions가 매주 데이터를 자동 수집·재학습·커밋, 검증 실패 시 알림(모니터링)
- **단위 테스트 + CI** — 핵심 로직과 검증 레이어를 테스트, 푸시마다 자동 실행
- **의존성 분리** — 앱 런타임(`requirements.txt`) vs 파이프라인(`requirements-pipeline.txt`)

## 기술 스택

Python · pandas · scikit-learn · SQLite · Streamlit · matplotlib · GitHub Actions · pytest

## 프로젝트 구조

| 파일 | 역할 |
| --- | --- |
| `pipeline.py` | 데이터 수집 · 검증 · 적재 (nflverse → SQLite) |
| `features.py` | 팀-경기 단위 피처 생성 |
| `model.py` | 설명 · 예측 모델 학습, `metrics.json`·`model_pregame.pkl` 저장 |
| `predict.py` | 이번 주 경기 예측 |
| `report.py` | 대시보드용 집계·차트 미리 생성 (`app_data.json`, PNG) |
| `app.py` | Streamlit 대시보드 (경량 서빙) |
| `tests/` | 단위 테스트 |

## 로컬 실행

```bash
# 파이프라인 의존성 설치
pip install -r requirements-pipeline.txt

# 데이터 수집 → 학습 → 대시보드용 산출물 생성
python pipeline.py --start 2016 --end 2025
python model.py
python report.py

# 대시보드 실행
pip install -r requirements.txt
streamlit run app.py
```

## 데이터 출처

[nfl_data_py](https://github.com/nflverse/nfl_data_py) (nflverse) · 정규시즌 2016~2025
