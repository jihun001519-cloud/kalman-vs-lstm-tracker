# 칼만 필터 vs IMM vs LSTM — 이동 표적 추적 성능 비교

소프트웨어랩 Term Project · 2021102293 박지훈  
GitHub: https://github.com/jihun001519-cloud/kalman-vs-lstm-tracker

## 개요

잡음이 섞인 센서 측정치만 보고 움직이는 표적의 실제 위치를 추정하는 추적기 세 가지를 동일한 시뮬레이션 조건에서 비교해 보았습니다.

- **칼만 필터**: 등속 운동 모델 하나로 예측하고 측정값으로 보정 (고전 추정 이론)
- **IMM 필터**: 직진용·기동용 칼만 필터 2개를 모드 확률로 결합 (고전 추정 이론)
- **LSTM 추적기**: 측정 시계열에서 실제 위치를 추정하도록 데이터로 학습한 신경망 (딥러닝)

수업에서 배운 수치적분·행렬 연산 기반의 고전 필터와 딥러닝 기반 시계열 모델이 각각 어떤 주행 조건과 센서 환경에서 강점을 보이는지 직접 확인하는 것을 목표로 했습니다.

## 강의 연계

| 강의 | 활용한 곳 |
|---|---|
| 3강 수치적분 | RK4로 진짜 궤적 생성(오일러 적분과 정확도 비교), 칼만 Q 행렬 유도 |
| 4강 행렬·LSM | 칼만·IMM의 예측·보정 전체를 행렬 연산으로 구현 (칼만 = 재귀적 최소제곱) |
| 5강 랜덤 | 가우시안 센서 잡음·이상치 생성, 몬테카를로 반복 실험 |
| 9강 RNN | LSTM 추적기 모델 구현 및 학습 |
| 12~14강 Git | GitHub 저장소 관리, 기능 단위 커밋 |
| 강의 밖 확장 | 칼만 필터, IMM 알고리즘, 마할라노비스 게이팅 |

## 실행 환경

모든 실험 결과는 아래 환경에서 생성했으며, GPU 없이 CPU만 사용했습니다. (`requirements.txt`에 버전 고정)

| 항목 | 버전 |
|---|---|
| OS | Windows 11 (10.0.26300), 64비트 |
| Python | 3.12.10 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |
| torch | 2.15.0 (CPU) |

## 설치 및 실행 방법

프로젝트 루트 폴더에서 가상환경을 만들고 패키지를 설치합니다.

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

아래 명령어를 프로젝트 루트 폴더에서 순서대로 그대로 실행하면 모든 실험과 그래프를 재현할 수 있습니다. 랜덤 시드를 고정해 두어 다시 돌려도 같은 결과가 나옵니다.

```bash
.venv\Scripts\python src/check_step1.py
.venv\Scripts\python src/check_step2.py
.venv\Scripts\python src/check_step3.py
.venv\Scripts\python src/train_lstm.py
.venv\Scripts\python src/experiment.py
.venv\Scripts\python src/lstm_datasize.py
.venv\Scripts\python src/visualize.py
.venv\Scripts\python src/visualize.py --dropout
```

| 순서 | 명령 | 하는 일 | 소요 시간 |
|---|---|---|---|
| 1 | `.venv\Scripts\python src/check_step1.py` | 궤적 생성(RK4)·가상 센서 동작 확인, 적분 오차 비교 | 수 초 |
| 2 | `.venv\Scripts\python src/check_step2.py` | 기본 칼만 필터, 공정 잡음 q 상충 관계, 게이팅 실험 | 약 20초 |
| 3 | `.venv\Scripts\python src/check_step3.py` | IMM vs 칼만 비교, 모드 확률 변화, p_stay 영향 | 약 1분 |
| 4 | `.venv\Scripts\python src/train_lstm.py` | LSTM 학습 → `data/lstm_model.pt` (학습된 가중치가 포함되어 있어 생략 가능) | 약 15분 |
| 5 | `.venv\Scripts\python src/experiment.py` | 시나리오별 최종 비교 및 승패 지도 생성 (`results/summary.csv`) | 약 3분 |
| 6 | `.venv\Scripts\python src/lstm_datasize.py` | 학습 데이터 양에 따른 LSTM 성능 변화 측정 | 약 30분 |
| 7 | `.venv\Scripts\python src/visualize.py` | 발표용 추적 애니메이션 GIF 생성 (`results/demo_maneuver.gif`) | 약 1분 |
| 8 | `.venv\Scripts\python src/visualize.py --dropout` | 측정 끊김 구간이 있는 애니메이션 (`results/demo_maneuver_dropout.gif`) | 약 1분 |

## 파일 구성

| 파일 | 역할 |
|---|---|
| `src/trajectory.py` | 표적의 실제 궤적 생성 (운동방정식 RK4 적분) |
| `src/sensor.py` | 잡음·이상치·신호 끊김을 모사한 가상 센서 |
| `src/kalman.py` | 등속 모델 칼만 필터 + 마할라노비스 게이팅 |
| `src/imm.py` | IMM 필터 |
| `src/lstm_tracker.py`, `src/train_lstm.py` | LSTM 추적기 구조 정의 및 학습 스크립트 |
| `src/experiment.py`, `src/lstm_datasize.py` | 최종 비교 및 데이터 크기별 실험 |
| `src/visualize.py` | 추적 과정 애니메이션 시각화 |
| `data/` | 대표 시나리오 CSV, 학습 완료된 LSTM 모델(`lstm_model.pt`) |
| `results/` | 실험 결과 그래프·표·GIF 파일 |
| `slides/발표자료.pdf` | 발표 슬라이드 (14쪽) |
| `video/발표영상.mp4`, `video/script.txt` | 발표 영상(약 5분 40초, 실행 데모 포함)과 발표 대본 |
| `TP계획서_2021102293_박지훈.pdf` | 프로젝트 계획서 |

## 결과 요약

### 1. 시나리오별 비교 (σ = 5 m, 20회 평균 RMSE, 단위: m)

| 시나리오 | 측정 그대로 | 칼만 | IMM | LSTM |
|---|---|---|---|---|
| 직진 | 7.08 | 1.99 | **1.89** | 3.00 |
| 선회 | 7.07 | 3.37 | **2.51** | 3.23 |
| 복합 기동 | 6.97 | 7.71 | **3.02** | 3.70 |
| 복합 기동 + 6초 끊김 | — | 46.72 | **38.20** | 48.81 |
| 복합 기동 + 이상치 5% | 17.31 | 9.12 | 7.27 | **5.74** |

![시나리오별 RMSE](results/rmse_by_scenario.png)

### 2. 승패 지도 (잡음 크기 × 기동 격렬함)

총 30개 조건 중 IMM이 27칸, 단일 칼만이 3칸(거의 직진하면서 잡음이 큰 조건 등)에서 1등을 차지했고, LSTM이 1등인 조건은 없었습니다.

![승패 지도](results/winner_map.png)

### 3. LSTM에 필요한 학습 데이터 양

| 학습 궤적 수 (60초씩) | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| LSTM RMSE (m) | 6.16 | 5.78 | 4.49 | 5.15 | 3.56 |

동일한 테스트 데이터에서 칼만은 3.74 m, IMM은 2.58 m를 기록했습니다. (물리 기반 필터는 별도 학습 데이터 불필요)

![데이터 양](results/lstm_vs_datasize.png)

### 4. 중간 실험 및 튜닝 기록

- **적분법 비교**: 시간 간격 `dt`를 절반으로 줄였을 때 오일러 오차는 1/2, RK4 오차는 1/16로 줄어 이론대로 각각 1차·4차 정확도를 보임을 확인했습니다 (`integration_error.png`).
- **단일 칼만의 한계**: 직진 구간은 `q=0.01`, 복합 기동 구간은 `q=30`이 최적이었습니다. 고정된 하나의 `q` 값만으로는 두 상황을 동시에 만족시킬 수 없었습니다 (`kf_q_tradeoff.png`).
- **이상치 게이팅**: 이상치 5% 조건에서 오차를 6.97 m에서 4.24 m까지 줄였지만, 연속 기각 방지 안전장치가 없으면 급선회 시 정상 측정치까지 전부 버리면서 121.9 m까지 발산하는 현상을 확인했습니다 (`kf_gating.png`).
- **게이팅 안전장치 파라미터(`max_misses`)**: 연속으로 버릴 수 있는 측정 수를 1·3·5·10·30으로 바꿔 실험했습니다 (복합 기동, 이상치 5%, 30회).

  | max_misses | 1 | 3 | 5 | 10 | 30 |
  |---|---|---|---|---|---|
  | RMSE (m) | 4.67 ± 0.69 | **4.24 ± 0.87** | 4.22 ± 1.07 | 4.45 ± 1.52 | 6.50 ± 7.11 |

  너무 작으면 연속된 이상치를 걸러 내지 못하고, 너무 크면 선회 중 표적을 놓쳐 발산에 가까워졌습니다. 평균이 거의 같은 3과 5 중 편차가 작은 3을 선택했습니다.
- **IMM 모드 확률**: 실제로 표적이 선회하거나 가속하는 구간에서 기동 모델의 확률이 올라가며 필터가 자동 전환되는 것을 확인했습니다 (`imm_tracking.png`).
- **IMM 모드 유지 확률(`p_stay`)**: 0.8에서 0.999까지 값이 클수록 오차가 줄었고 0.999가 가장 좋았습니다 (직진 1.96 → 1.57 m). 다만 실험 시나리오는 한 모드가 10–20초씩 길게 유지되도록 만들어져 큰 값이 유리했을 수 있으므로, 특정 시나리오에 과적합하지 않도록 일반적인 값인 0.99를 유지했습니다 (`imm_p_stay.png`).
- **LSTM 학습 개선**: 초기 20 epoch 학습에서는 오차가 컸으나, 40 epoch으로 늘리고 StepLR 스케줄러와 best model 저장을 적용해 직진(4.08 → 3.00 m)과 복합 기동(4.48 → 3.70 m) 성능을 개선했습니다 (`*_lstm_v1` 파일과 비교).

## 결론

실험을 통해 모델 기반 필터와 데이터 기반 신경망의 장단점이 뚜렷하게 갈리는 것을 확인했습니다.

- **전반적인 정확도는 IMM이 가장 뛰어납니다.** 운동 모델 가정이 유효한 환경에서는 별도의 학습 데이터 없이도 가장 낮은 오차를 보였습니다. 단일 칼만 필터는 공정 잡음(`q`) 설정에 따라 직진이나 기동 중 한쪽에만 유리하지만, IMM은 두 모델을 확률적으로 전환해 이 딜레마를 해결했습니다.
- **비정상 잡음(이상치)에는 LSTM이 가장 강했습니다.** 가우시안 잡음 가정이 깨지는 이상치 5% 시나리오에서는 칼만과 IMM의 오차가 크게 뛴 반면, LSTM은 튀는 측정값을 무시하는 패턴을 데이터로부터 학습해 가장 좋은 성능을 냈습니다.
- **LSTM은 데이터 요구량이 크고 미학습 환경에 취약합니다.** 단일 칼만 필터 수준을 따라잡으려면 약 6.7시간 분량(궤적 400개)의 학습 데이터가 필요했고, 학습 범위를 벗어난 큰 잡음(σ=20 m) 환경에서는 모든 조건에서 IMM보다 2–4 m 나빴습니다.

## 한계와 개선 방향

- **시뮬레이션 데이터의 한계**: 2차원 가상 환경에서만 검증했기 때문에, 실제 레이더나 GPS처럼 잡음이 비가우시안이거나 시간적으로 상관관계를 갖는 경우에도 같은 결과가 나올지는 추가 검증이 필요합니다.
- **센서 끊김(Dropout) 대응**: 측정이 6초간 끊기면 세 추적기 모두 오차가 크게 벌어집니다(칼만·IMM은 직진 외삽에 의존). IMM 내부에 등선회(CT) 모델을 하나 더 추가하면 끊김 구간의 예측 정확도를 높일 수 있을 것입니다.
- **LSTM 학습 분산**: 실험 시간상 시드 1회만 학습해 궤적 200개 구간에서 오차가 일시적으로 튀는 등 실행마다 편차가 있었습니다. 앙상블이나 다중 시드 평균을 내면 더 일관된 비교가 가능할 것입니다.
- **하이브리드 구조**: 이상치 판별이나 잔차 보정은 LSTM이 담당하고, 실제 상태 추정은 IMM이 수행하는 하이브리드 구조를 적용하면 두 방식의 장점만 취할 수 있을 것으로 보입니다.

## AI 활용 내역

| 도구 | 용도 | 검증 방법 |
|---|---|---|
| Claude | 주제 후보 탐색 | 여러 후보 중 수업 내용을 확장할 수 있고 자율주행·방산·AI 등 관심 분야와 맞닿은 주제를 직접 선택, 구현 범위 결정 (IMM 포함 여부 등) |
| Claude | 코드 초안 작성 (`src/` 전체), 실험 파라미터 초기 설정 | 모든 코드를 로컬에서 직접 실행해 결과 재현, 이론값과 비교 (RK4 4차 정확도, 측정 RMSE 이론값 σ√2 ≈ 7.07 m) |
| Claude | 칼만 필터·IMM·LSTM 원리와 코드 설명 | Q 행렬 적분 유도를 직접 따라가 확인, 각 파일을 분석하고 이해한 내용을 주석으로 보강 (커밋 이력 참고) |
| Claude | 실험 결과 해석, LSTM 학습 개선 | 개선 전후(v1/v2) 결과를 직접 실행해 비교, 결과 수치를 `summary.csv`와 대조 |
| Claude | 계획서 양식 작성, 발표 슬라이드 구성·디자인, 발표 대본 초안, 데모·발표 영상 편집(구간 배속, 길이 조정) | 슬라이드·대본의 수치를 `summary.csv`와 README 결과표와 대조, 대본을 직접 읽어 보며 부족한 설명(문제 정의, 필터 원리, 게이팅·측정 끊김)을 찾아 보강 요청, 완성 영상의 음성·화면 싱크 확인 |

**직접 수행한 작업**
- 주제 방향 결정: 특정 산업에 한정되지 않는 추적 문제 선택, 고전 필터 vs 딥러닝 비교 구도 결정
- 전체 실험 실행 및 결과 확인 (시드 고정으로 같은 결과가 재현되는 것 확인)
- 칼만·센서·궤적·IMM·LSTM 코드 분석, Q 행렬 유도 검토, 주석 보강
- 게이팅 안전장치의 발산 원리 분석 및 `max_misses` 파라미터 실험(1~30)으로 값 결정
- IMM `p_stay` 민감도 결과를 검토하고 과적합을 고려해 값 결정
- LSTM 개선 전 결과 보관 및 개선 전후 비교, 데이터 양 실험 추가 여부 결정
- 실행 데모 화면 녹화, 발표 녹음·녹화 (대본은 참고만 하고 실제 발표는 직접 정리한 표현으로 진행)
- Git 기능별 커밋 관리

## 참고 문헌

- R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," *Journal of Basic Engineering*, 1960.
- H. A. P. Blom and Y. Bar-Shalom, "The Interacting Multiple Model Algorithm for Systems with Markovian Switching Coefficients," *IEEE Transactions on Automatic Control*, 1988.
- S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, 1997.
- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001.
- 발표 슬라이드 디자인 참고: getdesign.md에 공개된 DESIGN.md (색상·여백·라운드 스타일만 참고, 로고·브랜드 요소는 사용하지 않음)
