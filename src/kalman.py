"""
kalman.py — 등속(Constant Velocity) 모델 기반 칼만 필터

[연계 강의] 4강 행렬·LSM, 5강 랜덤
  칼만 필터는 '측정값이 들어올 때마다 갱신하는 최소제곱 추정'이다.
  예측(predict)과 보정(update)이 모두 행렬 곱·전치·역행렬로 이루어진다.
  잡음은 평균 0 인 가우시안이라고 가정하고, 그 분산을 Q(모델)·R(측정)로 둔다.

상태 x = [px, py, vx, vy]
측정 z = [px, py]            (위치만 잰다)

예측:  x⁻ = F x,            P⁻ = F P Fᵀ + Q
보정:  S = H P⁻ Hᵀ + R      (혁신 공분산: 예측과 측정의 차이가 얼마나 흔들릴지)
       K = P⁻ Hᵀ S⁻¹         (칼만 이득: 측정을 얼마나 믿을지)
       x = x⁻ + K (z − H x⁻)
       P = (I − K H) P⁻
"""

import numpy as np

# 마할라노비스 거리² 의 게이트 임계값.
# 측정이 2차원이므로 d² 는 자유도 2 카이제곱 분포를 따르고, 99% 점이 약 9.21 이다.
GATE_CHI2_99 = 9.21

INITIAL_POS_VAR = 100.0     # 초기 위치 불확실성 [m²]
INITIAL_VEL_VAR = 400.0     # 초기 속도 불확실성 [(m/s)²] (속도를 모르고 시작)


def cv_matrices(dt, q):
    """
    등속 모델의 상태전이 행렬 F 와 프로세스 잡음 공분산 Q 를 만든다.

    q : 가속도 잡음 세기 [m²/s³]. '표적이 예측과 달리 얼마나 가속할 수 있나'를 나타낸다.
        작으면 직진에 강하지만 선회에 늦게 반응하고, 크면 빠르게 반응하지만 출렁인다.
    Q 는 dt 동안 가속도가 백색잡음이라고 가정하고 적분해서 얻은 표준 형태다(3강 적분).
    x = F @ x + w
    w: dt 동안 생긴 가속 때문에 실제로 더해진 오차
    """
    F = np.array([[1, 0, dt, 0],
                  [0, 1, 0, dt],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]], dtype=float)

    q11 = dt ** 3 / 3.0 # 위치 분산     
    q12 = dt ** 2 / 2.0 # 위치-속도 공분산
    q22 = dt    # 속도 분산
    Q = q * np.array([[q11, 0, q12, 0],
                      [0, q11, 0, q12],
                      [q12, 0, q22, 0],
                      [0, q12, 0, q22]], dtype=float)
    return F, Q


H_POS = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]], dtype=float)


class KalmanFilterCV:
    """
    등속 칼만 필터

    dt    : 스텝 간격 [s]
    q     : 가속도 잡음 세기 (cv_matrices 참고)
    sigma : 측정 잡음 표준편차 [m] -> R = sigma² I
    gate  : True 면 마할라노비스 거리로 이상치 측정을 버린다
    max_misses : 게이트로 연속해서 버릴 수 있는 최대 횟수. 이를 넘으면 측정을 강제로 받아들인다.
                 (필터가 이미 표적을 놓쳤는데 정상 측정까지 계속 버리며 발산하는 것을 막는 안전장치.
                  None 이면 안전장치 없음 -> 실패 사례 실험용)
    """

    def __init__(self, dt, q, sigma, gate=False, max_misses=3):
        self.F, self.Q = cv_matrices(dt, q)
        self.H = H_POS      # 측정 행렬
        self.R = (sigma ** 2) * np.eye(2)      # 측정 잡음 공분산
        self.gate = gate
        self.max_misses = max_misses
        self.misses = 0
        self.x = None
        self.P = None

    def initialize(self, z0):
        self.x = np.array([z0[0], z0[1], 0.0, 0.0])     # 위치는 첫 측정값, 속도는 0으로 시작
        self.P = np.diag([INITIAL_POS_VAR, INITIAL_POS_VAR,
                          INITIAL_VEL_VAR, INITIAL_VEL_VAR])    # 처음엔 아주 불확실하다고 가정

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        """측정 z 로 보정한다. 측정을 받아들였으면 True, 게이트로 버렸으면 False."""
        innovation = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R

        # [게이팅]
        # 표적이 꺾는 경우, 칼만은 직진이라 예상하기 때문에 결과가 뒤처져서 d2가 커지게 됨
        # 이때 이상치라 판단하고 버리게 되는데, 그러면 보정을 못 해서 더 뒤처짐
        # 그 결과 다음 측정도 더 멀어 보여서 또 버려지게 됨 → 발산
        # → 안전장치: max_misses번 연속으로 버리면, 이상치가 아니라 필터가 표적을 놓친 것으로 보고 측정을 강제로 받아들임
        # max_misses 실험 (maneuver, 이상치 5%, 30회): 1 → 4.67±0.69, 3 → 4.24±0.87, 5 → 4.22±1.07, 10 → 4.45±1.52, 30 → 6.50±7.11 m
        #   (안전장치 없음 121.93 m, 게이팅 없음 6.97 m)
        #   → 3 선택: 5와 평균은 같지만 편차가 작음. 너무 작으면 연속 이상치를 못 거르고, 너무 크면 선회 중 표적을 놓쳐 발산에 가까워짐
        if self.gate:
            d2 = innovation @ np.linalg.solve(S, innovation)
            can_reject = self.max_misses is None or self.misses < self.max_misses
            if d2 > GATE_CHI2_99 and can_reject:
                self.misses += 1
                return False
        self.misses = 0

        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        I = np.eye(len(self.x))
        self.P = (I - K @ self.H) @ self.P
        return True


def run_filter(filt, measurements):
    """
    측정열 전체에 필터를 돌려 각 시각의 상태 추정을 반환한다.
    측정이 NaN 이면(끊김) 예측만 하고 보정은 건너뛴다.
    첫 유효 측정이 나오기 전 구간은 NaN 으로 남긴다.
    """
    n = len(measurements)
    estimates = np.full((n, 4), np.nan)
    started = False

    for k, z in enumerate(measurements):
        has_z = not np.isnan(z[0])
        if not started:
            if has_z:
                filt.initialize(z)
                started = True
                estimates[k] = filt.x
            continue

        filt.predict()
        if has_z:
            filt.update(z)
        estimates[k] = filt.x

    return estimates


def position_rmse(estimates, states, skip=0):
    """추정 위치와 실제 위치의 RMSE [m]. 초기 수렴 구간 skip 스텝은 제외."""
    est, true = estimates[skip:, :2], states[skip:, :2]
    valid = ~np.isnan(est[:, 0])
    err = est[valid] - true[valid]
    return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
