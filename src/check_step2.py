"""
check_step2.py — 2단계(기본 칼만 필터) 동작 확인 및 첫 비교 실험

실행:  python src/check_step2.py
생성:  results/kf_tracking.png    시나리오별 실제 궤적 / 측정 / 칼만 추정 + 오차 시계열
       results/kf_q_tradeoff.png  가속도 잡음 q 에 따른 RMSE (직진 vs 선회의 상충 관계)
       results/kf_gating.png      이상치 게이팅 유무 비교
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kalman import KalmanFilterCV, position_rmse, run_filter
from sensor import PositionSensor, raw_rmse
from trajectory import OUTPUT_DT, make_scenario

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED = 42
SIGMA = 5.0          # 측정 잡음 [m]
Q_DEFAULT = 1.0      # 기본 가속도 잡음 세기
Q_GATING = 10.0      # 게이팅 실험용 q (기동을 따라갈 수 있을 만큼 키움, q 실험 결과 참고)
SKIP = 20            # 초기 수렴 구간(2 초)은 RMSE 에서 제외
N_RUNS = 30          # 몬테카를로 반복 횟수
SCENARIOS = ["straight", "turn", "maneuver"]


def plot_tracking():
    rng = np.random.default_rng(SEED)
    # 측정 끊김은 LSTM·IMM 비교 단계에서 따로 실험한다 (여기서는 기본 성능만 확인)
    sensor = PositionSensor(sigma=SIGMA)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for col, name in enumerate(SCENARIOS):
        times, states, _ = make_scenario(name)
        z, _ = sensor.measure(times, states, rng)
        est = run_filter(KalmanFilterCV(OUTPUT_DT, Q_DEFAULT, SIGMA), z)

        ax = axes[0, col]
        ax.plot(z[:, 0], z[:, 1], ".", color="0.65", ms=3, label="measurement")
        ax.plot(states[:, 0], states[:, 1], "k-", lw=1.5, label="true")
        ax.plot(est[:, 0], est[:, 1], "-", color="tab:blue", lw=1.2, label="Kalman")
        ax.set_title(f"{name}: raw {raw_rmse(z, states):.2f} m -> "
                     f"KF {position_rmse(est, states, SKIP):.2f} m")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.axis("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        ax = axes[1, col]
        err_raw = np.linalg.norm(z - states[:, :2], axis=1)
        err_kf = np.linalg.norm(est[:, :2] - states[:, :2], axis=1)
        ax.plot(times, err_raw, ".", color="0.65", ms=3, label="measurement")
        ax.plot(times, err_kf, "-", color="tab:blue", lw=1.2, label="Kalman")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("position error [m]")
        ax.set_ylim(0, 20)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"Constant-velocity Kalman filter (sigma={SIGMA} m, q={Q_DEFAULT})")
    fig.tight_layout()
    fig.savefig(RESULTS / "kf_tracking.png", dpi=150)
    print("saved results/kf_tracking.png")


def plot_q_tradeoff():
    """q 를 바꿔 가며 직진·선회 시나리오의 평균 RMSE 를 비교 (몬테카를로 N_RUNS 회)"""
    qs = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
    sensor = PositionSensor(sigma=SIGMA)
    rng = np.random.default_rng(SEED)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    print("\n[q 상충 관계] 평균 RMSE (m)")
    for name in SCENARIOS:
        times, states, _ = make_scenario(name)
        means = []
        for q in qs:
            errs = []
            for _ in range(N_RUNS):
                z, _ = sensor.measure(times, states, rng)
                est = run_filter(KalmanFilterCV(OUTPUT_DT, q, SIGMA), z)
                errs.append(position_rmse(est, states, SKIP))
            means.append(np.mean(errs))
        best = qs[int(np.argmin(means))]
        print(f"  {name:9s} best q = {best:<5}  " +
              "  ".join(f"{m:5.2f}" for m in means))
        ax.semilogx(qs, means, "o-", label=f"{name} (best q={best})")

    ax.axhline(SIGMA * np.sqrt(2), color="0.5", ls="--",
               label="raw measurement (theory = sigma*sqrt(2))")
    ax.set_xlabel("process noise q [m²/s³]")
    ax.set_ylabel(f"position RMSE [m] (mean of {N_RUNS} runs)")
    ax.set_title("No single q fits every motion -> motivation for IMM")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "kf_q_tradeoff.png", dpi=150)
    print("saved results/kf_q_tradeoff.png")


def plot_gating():
    """이상치 5% 상황에서 게이팅 유무 비교 (maneuver 시나리오)"""
    sensor = PositionSensor(sigma=SIGMA, outlier_prob=0.05, outlier_scale=10.0)
    times, states, _ = make_scenario("maneuver")
    rng = np.random.default_rng(SEED)

    results = {"raw": [], "KF": [], "KF + gating": [], "gating (no safeguard)": []}
    for _ in range(N_RUNS):
        z, _ = sensor.measure(times, states, rng)
        results["raw"].append(raw_rmse(z, states))
        results["KF"].append(position_rmse(
            run_filter(KalmanFilterCV(OUTPUT_DT, Q_GATING, SIGMA), z), states, SKIP))
        results["KF + gating"].append(position_rmse(
            run_filter(KalmanFilterCV(OUTPUT_DT, Q_GATING, SIGMA, gate=True), z),
            states, SKIP))
        # 실패 사례: 안전장치 없이 게이팅하면 선회 중 정상 측정까지 버리고 표적을 잃는다
        results["gating (no safeguard)"].append(position_rmse(
            run_filter(KalmanFilterCV(OUTPUT_DT, Q_GATING, SIGMA, gate=True,
                                      max_misses=None), z), states, SKIP))

    print(f"\n[게이팅] maneuver, 이상치 5%, q={Q_GATING}  평균 RMSE (m)")
    for k, v in results.items():
        print(f"  {k:12s} {np.mean(v):6.2f} ± {np.std(v):.2f}")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = list(results)
    ax.bar(labels, [np.mean(results[k]) for k in labels],
           yerr=[np.std(results[k]) for k in labels], capsize=6,
           color=["0.65", "tab:blue", "tab:green", "tab:red"])
    ax.set_yscale("log")
    ax.set_ylabel(f"position RMSE [m] (log, mean ± std, {N_RUNS} runs)")
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title(f"Mahalanobis gating, 5% outliers (maneuver, q={Q_GATING})")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "kf_gating.png", dpi=150)
    print("saved results/kf_gating.png")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    plot_tracking()
    plot_q_tradeoff()
    plot_gating()
