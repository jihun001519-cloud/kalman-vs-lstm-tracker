"""
sensor.py — 실제 궤적에서 '잡음 섞인 측정값'을 만들어 내는 가상 센서

[연계 강의] 5강 랜덤
  가우시안 난수로 측정 잡음을 만들고, 낮은 확률의 큰 오차(이상치)와
  측정 끊김 구간(터널·전파 방해 상황)을 흉내 낸다.

측정값이 없는 시각은 NaN 으로 표시한다. 추적기는 NaN 을 만나면
보정(update) 단계를 건너뛰고 예측(predict)만 해야 한다.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PositionSensor:
    """
    위치(x, y)를 재는 센서 (GPS·카메라형)

    sigma         : 측정 잡음 표준편차 [m]
    period        : 몇 스텝마다 한 번 측정하는지 (1 이면 매 스텝)
    outlier_prob  : 한 측정이 이상치가 될 확률
    outlier_scale : 이상치일 때 잡음 표준편차를 몇 배로 키울지
    dropouts      : 측정이 끊기는 시간 구간 목록 [(시작 s, 끝 s), ...]
    """
    sigma: float = 5.0
    period: int = 1
    outlier_prob: float = 0.0
    outlier_scale: float = 10.0
    dropouts: list = field(default_factory=list)

    def measure(self, times, states, rng):
        n = len(times)  # 시각 개수 (60초 × 10Hz → 601)
        true_pos = states[:, :2]    # (601, 4) 상태에서 위치 x, y 열만 → (601, 2)

         # rng: 시드가 고정된 난수 생성기. 같은 시드면 매번 같은 잡음이 나와 결과 재현 가능

        noise = rng.normal(0.0, self.sigma, size=(n, 2))
        is_outlier = rng.random(n) < self.outlier_prob
        noise[is_outlier] *= self.outlier_scale

        z = true_pos + noise     # 측정 모델: 측정값 = 진짜 위치 + 잡음

        # 측정 주기: period 스텝에 한 번만 측정값이 존재
        not_sampled = (np.arange(n) % self.period) != 0
        z[not_sampled] = np.nan

        # 측정 끊김 구간
        for start, end in self.dropouts:
            z[(times >= start) & (times < end)] = np.nan

        return z, is_outlier


def raw_rmse(z, states):
    """측정값을 그대로 썼을 때의 위치 RMSE (측정이 있는 시각만) — 비교 기준선
    이상치가 없으면 이론값은 sigma·√2 (x, y 오차 분산 sigma² 두 개의 합의 제곱근).
    sigma=5 이면 약 7.07 m → 실험값 6.97~7.14 m 와 일치 확인
    """

    valid = ~np.isnan(z[:, 0])
    err = z[valid] - states[valid, :2]
     # 오차² → x,y 합(거리²) → 시간 평균 → 제곱근
    return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
