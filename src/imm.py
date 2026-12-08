"""
imm.py — IMM(Interacting Multiple Model) 추적기

[강의 밖 확장] 칼만 필터 하나로는 직진과 급선회를 동시에 잘 따라갈 수 없다
(results/kf_q_tradeoff.png). IMM 은 서로 다른 운동 모델을 가진 칼만 필터 여러 개를
동시에 돌리고, '지금 어느 모델이 맞는지'의 확률로 결과를 섞는다.

이 구현의 모델 2개 (둘 다 kalman.py 의 등속 모델, q 만 다름)
  모델 0: q 작음  -> 직진 담당 (예측을 믿고 잡음을 많이 걸러냄)
  모델 1: q 큼    -> 기동 담당 (측정을 빨리 따라감)

매 스텝 4단계
  ① 섞기(interaction)  : 모드가 바뀔 수 있으니, 각 필터의 출발점을 다른 필터 추정과 확률로 섞는다
  ② 각자 추적           : 섞인 출발점에서 각 필터가 predict / update
  ③ 채점(모드 확률 갱신): 측정을 잘 설명한 필터(innovation 이 작은 필터)의 확률을 올린다
  ④ 합치기(combination) : 모드 확률로 가중평균해 최종 추정을 낸다
"""

import numpy as np

from kalman import H_POS, INITIAL_POS_VAR, INITIAL_VEL_VAR, cv_matrices

Q_STRAIGHT = 0.05       # 직진 모델의 가속도 잡음 세기
Q_MANEUVER = 30.0       # 기동 모델의 가속도 잡음 세기 (kf_q_tradeoff 에서 복합 기동 최적값 근처)

# [P_STAY 선택]
# p_stay 실험(check_step3, 30회): 클수록 성능이 좋아졌고 0.999에서 가장 좋음
#   직진 1.96 → 1.57 m, 선회 2.51 → 2.42 m, 복합기동 3.08 → 3.05 m (0.99 → 0.999)
# 하지만 우리 시나리오는 한 모드가 10~20초로 길게 유지되도록 만들어서 큰 값이 유리하게 나왔을 수 있음
# 실제 표적은 더 자주 방향을 바꿀 수 있으므로, 시험 시나리오에만 맞추지 않고 일반적인 값 0.99 유지
P_STAY = 0.99           # 다음 스텝에도 같은 모드에 머물 확률 (0.1 s 마다 1% 확률로 전환)


class IMMTracker:
    """
    dt     : 스텝 간격 [s]
    sigma  : 측정 잡음 표준편차 [m]
    qs     : 각 모델의 q 목록
    p_stay : 모드 유지 확률 -> 전이 행렬 PI 의 대각 성분
    """

    def __init__(self, dt, sigma, qs=(Q_STRAIGHT, Q_MANEUVER), p_stay=P_STAY):
        self.m = len(qs)
        self.F = []
        self.Q = []
        for q in qs:
            F, Q = cv_matrices(dt, q)
            self.F.append(F)
            self.Q.append(Q)
        self.H = H_POS
        self.R = (sigma ** 2) * np.eye(2)

        # 모드 전이 행렬 PI[i, j] = P(다음 모드 j | 지금 모드 i)
        p_switch = (1.0 - p_stay) / (self.m - 1)
        self.PI = np.full((self.m, self.m), p_switch)
        np.fill_diagonal(self.PI, p_stay)

        self.mu = np.full(self.m, 1.0 / self.m)   # 모드 확률 (처음엔 반반)
        self.xs = None                            # 모델별 상태 [m, 4]
        self.Ps = None                            # 모델별 공분산 [m, 4, 4]

    def initialize(self, z0):
        x0 = np.array([z0[0], z0[1], 0.0, 0.0])
        P0 = np.diag([INITIAL_POS_VAR, INITIAL_POS_VAR,
                      INITIAL_VEL_VAR, INITIAL_VEL_VAR])
        self.xs = np.array([x0.copy() for _ in range(self.m)])
        self.Ps = np.array([P0.copy() for _ in range(self.m)])

    # ------------------------------------------------------------------
    def step(self, z):
        """한 스텝 진행. z 가 NaN 이면 측정 없이 예측만 한다."""
        has_z = not np.isnan(z[0])

        # ① 섞기: c_bar[j] = 다음 스텝에 모드 j 일 사전 확률
        c_bar = self.mu @ self.PI
        # mix[i, j] = P(지금 모드 i | 다음 모드 j)
        mix = (self.PI * self.mu[:, None]) / c_bar[None, :]

        x_mixed = np.zeros_like(self.xs)
        P_mixed = np.zeros_like(self.Ps)
        for j in range(self.m):
            x_mixed[j] = mix[:, j] @ self.xs
            for i in range(self.m):
                d = self.xs[i] - x_mixed[j]
                P_mixed[j] += mix[i, j] * (self.Ps[i] + np.outer(d, d))

        # ② 각자 predict / update + ③ 우도(likelihood) 계산
        likelihood = np.ones(self.m)
        for j in range(self.m):
            x = self.F[j] @ x_mixed[j]
            P = self.F[j] @ P_mixed[j] @ self.F[j].T + self.Q[j]

            if has_z:
                innovation = z - self.H @ x
                S = self.H @ P @ self.H.T + self.R
                K = P @ self.H.T @ np.linalg.inv(S)
                x = x + K @ innovation
                P = (np.eye(4) - K @ self.H) @ P
                likelihood[j] = gaussian_likelihood(innovation, S)

            self.xs[j] = x
            self.Ps[j] = P

        # ③ 모드 확률 갱신: 사전 확률 × 우도 를 정규화
        mu = c_bar * likelihood
        total = mu.sum()
        self.mu = mu / total if total > 0 else c_bar

        # ④ 합치기
        return self.mu @ self.xs


def gaussian_likelihood(innovation, S):
    """
    innovation 이 평균 0, 공분산 S 인 2차원 가우시안에서 나왔을 확률 밀도.
    innovation 이 S 에 비해 작을수록(마할라노비스 거리가 작을수록) 크다.
    """
    d2 = innovation @ np.linalg.solve(S, innovation)
    norm = 2.0 * np.pi * np.sqrt(np.linalg.det(S))
    return float(np.exp(-0.5 * d2) / norm)


def run_imm(tracker, measurements):
    """
    측정열 전체에 IMM 을 돌린다.
    반환: estimates (n, 4), mode_probs (n, m)  — 첫 유효 측정 전은 NaN
    """
    n = len(measurements)
    estimates = np.full((n, 4), np.nan)
    mode_probs = np.full((n, tracker.m), np.nan)
    started = False

    for k, z in enumerate(measurements):
        if not started:
            if not np.isnan(z[0]):
                tracker.initialize(z)
                started = True
                estimates[k] = tracker.mu @ tracker.xs
                mode_probs[k] = tracker.mu
            continue
        estimates[k] = tracker.step(z)
        mode_probs[k] = tracker.mu

    return estimates, mode_probs
