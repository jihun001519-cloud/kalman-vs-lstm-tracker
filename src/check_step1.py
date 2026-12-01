"""
check_step1.py — 1단계(궤적 생성 + 가상 센서) 동작 확인용 스크립트

실행:  python src/check_step1.py
생성:  results/trajectories.png       시나리오별 실제 궤적과 측정값
       results/integration_error.png  오일러 vs RK4 적분 오차 (dt 별, 해석해 대비)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sensor import PositionSensor, raw_rmse
from trajectory import (DEG, SPEED0, Segment, analytic_circle, make_scenario,
                        simulate)

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED = 42


def plot_trajectories():
    rng = np.random.default_rng(SEED)
    sensor = PositionSensor(sigma=5.0, outlier_prob=0.02, dropouts=[(30.0, 36.0)])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, name in zip(axes, ["straight", "turn", "maneuver"]):
        times, states, _ = make_scenario(name)
        z, _ = sensor.measure(times, states, rng)

        ax.plot(z[:, 0], z[:, 1], ".", color="0.6", ms=3, label="measurement")
        ax.plot(states[:, 0], states[:, 1], "k-", lw=1.5, label="true path")
        ax.set_title(f"{name}  (raw RMSE = {raw_rmse(z, states):.2f} m)")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.axis("equal")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("Scenarios: true trajectory vs noisy sensor "
                 "(sigma=5 m, 2% outliers, dropout 30-36 s)")
    fig.tight_layout()
    fig.savefig(RESULTS / "trajectories.png", dpi=150)
    print("saved results/trajectories.png")


def plot_integration_error():
    """등속 원운동(해석해 존재)으로 오일러·RK4 의 dt 별 최대 위치 오차를 비교"""
    omega, duration = 9 * DEG, 40.0
    dts = [0.2, 0.1, 0.05, 0.02, 0.01]
    errors = {"euler": [], "rk4": []}

    for method in errors:
        for dt in dts:
            times, states, _ = simulate([0, 0, SPEED0, 0],
                                        [Segment(duration, omega=omega)],
                                        sim_dt=dt, output_dt=dt, method=method)
            exact = analytic_circle(times, SPEED0, omega)
            err = np.max(np.linalg.norm(states[:, :2] - exact, axis=1))
            errors[method].append(err)
            print(f"{method:5s} dt={dt:<5} max error = {err:.3e} m")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for method, marker in [("euler", "o-"), ("rk4", "s-")]:
        ax.loglog(dts, errors[method], marker, label=method)
    ax.set_xlabel("integration step dt [s]")
    ax.set_ylabel("max position error vs analytic [m]")
    ax.set_title("Euler vs RK4 (constant turn, 40 s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "integration_error.png", dpi=150)
    print("saved results/integration_error.png")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    plot_trajectories()
    plot_integration_error()
