"""
trajectory.py — 표적의 '실제 궤적'(정답)을 생성하는 모듈

[연계 강의] 3강 수치적분
  표적의 운동을 상미분방정식(ODE)으로 정의하고, RK4(4차 룽게-쿠타)로 적분해
  시간에 따른 위치·속도를 계산한다. 오일러법과의 정확도 비교 기능도 제공한다.

상태 벡터: s = [x, y, vx, vy]   (위치 m, 속도 m/s)

운동 모델 (조종 입력: 선회율 omega [rad/s], 접선 가속도 a [m/s^2])
  dx/dt  = vx
  dy/dt  = vy
  dvx/dt = -omega * vy + a * vx / |v|
  dvy/dt =  omega * vx + a * vy / |v|
  -> omega 는 속도 방향을 회전시키고(선회), a 는 속력을 바꾼다(가감속).
"""

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# 기본 설정값
# ---------------------------------------------------------------------------
SIM_DT = 0.01          # 내부 적분 간격 [s] (측정 주기보다 훨씬 작게)
OUTPUT_DT = 0.1        # 궤적을 저장하는 간격 [s] (= 10 Hz)
MIN_SPEED = 1e-6       # 속력 0 으로 나누는 것을 막기 위한 하한
DEG = np.pi / 180.0


@dataclass
class Segment:
    """일정 시간 동안 유지되는 조종 입력 구간"""
    duration: float     # 구간 길이 [s]
    omega: float = 0.0  # 선회율 [rad/s] (+ 는 반시계 방향)
    accel: float = 0.0  # 접선 가속도 [m/s^2]


# ---------------------------------------------------------------------------
# 운동방정식과 적분기
# ---------------------------------------------------------------------------
def dynamics(state, omega, accel):
    """상태 s 에서의 시간미분 ds/dt 를 반환한다."""
    x, y, vx, vy = state
    speed = max(np.hypot(vx, vy), MIN_SPEED)    # 속력 정의
    ax = -omega * vy + accel * vx / speed
    ay = omega * vx + accel * vy / speed
    return np.array([vx, vy, ax, ay])       # 위치 변화율(속도), 속도 변화율(가속도)를 반환


'''
오일러 vs RK4: "미분값으로 다음 상태 구하기"
오일러법: 다음 상태 = 지금 상태 + dt * (지금 기울기) -> 한방향으로만 쭉 간다는 가정하에 진행됨
RK4: 다음 상태 = 지금 상태 + dt/6 * (k1 + 2k2 + 2k3 + k4) -> 구간 내의 4번의 기울기를 평균냄
'''

def euler_step(state, dt, omega, accel):
    """오일러법 1 스텝: s(t+dt) = s(t) + dt * f(s)"""
    return state + dt * dynamics(state, omega, accel)


def rk4_step(state, dt, omega, accel):
    """RK4 1 스텝: 구간 안의 기울기 4개를 가중평균해 오차를 dt^4 수준으로 줄인다."""
    k1 = dynamics(state, omega, accel)
    k2 = dynamics(state + 0.5 * dt * k1, omega, accel)
    k3 = dynamics(state + 0.5 * dt * k2, omega, accel)
    k4 = dynamics(state + dt * k3, omega, accel)
    return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


STEPPERS = {"euler": euler_step, "rk4": rk4_step}


def simulate(initial_state, segments, sim_dt=SIM_DT, output_dt=OUTPUT_DT,
             method="rk4"):
    """
    조종 구간 목록을 따라 궤적을 적분한다.

    반환
      times  : (N,)   저장 시각 [s]
      states : (N, 4) 각 시각의 [x, y, vx, vy]
      modes  : (N,)   각 시각의 운동 종류 (0=직진, 1=선회, 2=가감속)
                       -> 나중에 IMM 이 모델 전환을 잘 잡는지 확인할 때 사용
    """
    step = STEPPERS[method]
    save_every = int(round(output_dt / sim_dt))

    state = np.asarray(initial_state, dtype=float)
    times, states, modes = [0.0], [state.copy()], [_mode_of(segments[0])]
    t, k = 0.0, 0

    for seg in segments:
        n_steps = int(round(seg.duration / sim_dt))
        for _ in range(n_steps):
            state = step(state, sim_dt, seg.omega, seg.accel)
            t += sim_dt
            k += 1
            if k % save_every == 0:
                times.append(t)
                states.append(state.copy())
                modes.append(_mode_of(seg))

    return np.array(times), np.array(states), np.array(modes)


def _mode_of(seg):
    if abs(seg.omega) > 0:
        return 1
    if abs(seg.accel) > 0:
        return 2
    return 0


# ---------------------------------------------------------------------------
# 실험용 시나리오
# ---------------------------------------------------------------------------
SPEED0 = 20.0   # 초기 속력 [m/s] (= 72 km/h, 차량·드론 수준)


def make_scenario(name, rng=None):
    """
    이름으로 표준 시나리오를 만든다.
      straight : 60 초 등속 직진
      turn     : 직진 → 급선회(초당 9도) → 직진
      maneuver : 직진·선회·급가속·반대 선회가 섞인 복합 기동
      random   : 무작위 구간 조합 (LSTM 학습 데이터 생성용, rng 필요)
    """
    x0 = [0.0, 0.0, SPEED0, 0.0]

    if name == "straight":
        segs = [Segment(60.0)]
    elif name == "turn":
        segs = [Segment(20.0), Segment(20.0, omega=9 * DEG), Segment(20.0)]
    elif name == "maneuver":
        segs = [Segment(10.0),
                Segment(10.0, omega=12 * DEG),
                Segment(8.0, accel=3.0),
                Segment(10.0, omega=-15 * DEG),
                Segment(8.0, accel=-3.0),
                Segment(14.0)]
    elif name == "random":
        if rng is None:
            rng = np.random.default_rng()
        segs = random_segments(rng)
    else:
        raise ValueError(f"알 수 없는 시나리오: {name}")

    return simulate(x0, segs)


def random_segments(rng, total_time=60.0, max_turn_deg=15.0, max_accel=3.0):
    """무작위 길이·종류의 조종 구간을 이어 붙여 total_time 길이로 만든다."""
    segs, t = [], 0.0
    while t < total_time:
        dur = min(rng.uniform(4.0, 12.0), total_time - t)
        kind = rng.choice(["straight", "turn", "accel"], p=[0.4, 0.4, 0.2])
        if kind == "turn":
            segs.append(Segment(dur, omega=rng.uniform(-1, 1) * max_turn_deg * DEG))
        elif kind == "accel":
            segs.append(Segment(dur, accel=rng.uniform(-1, 1) * max_accel))
        else:
            segs.append(Segment(dur))
        t += dur
    return segs


# ---------------------------------------------------------------------------
# 적분기 검증용 해석해 (등속 원운동)
# ---------------------------------------------------------------------------
def analytic_circle(t, speed, omega):
    """원점에서 +x 방향으로 출발해 선회율 omega 로 도는 원운동의 정확한 위치"""
    r = speed / omega
    x = r * np.sin(omega * t)
    y = r * (1.0 - np.cos(omega * t))
    return np.stack([x, y], axis=-1)
