"""
check_step3.py — 3단계(IMM) 동작 확인: 칼만 필터와 비교

실행:  python src/check_step3.py
생성:  results/imm_tracking.png    복합 기동에서 KF vs IMM 궤적·오차 + 모드 확률
       results/imm_vs_kf.png       시나리오별 RMSE (KF 여러 q vs IMM)
       results/imm_p_stay.png      모드 유지 확률 p_stay 에 따른 IMM 성능
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from imm import IMMTracker, run_imm
from kalman import KalmanFilterCV, position_rmse, run_filter
from sensor import PositionSensor, raw_rmse
from trajectory import OUTPUT_DT, make_scenario

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED = 42
SIGMA = 5.0
SKIP = 20
N_RUNS = 30
SCENARIOS = ["straight", "turn", "maneuver"]
KF_QS = [0.05, 1.0, 30.0]      # IMM 의 두 모델과 같은 q + 중간값


def plot_tracking():
    rng = np.random.default_rng(SEED)
    times, states, modes = make_scenario("maneuver")
    z, _ = PositionSensor(sigma=SIGMA).measure(times, states, rng)

    est_kf = run_filter(KalmanFilterCV(OUTPUT_DT, 1.0, SIGMA), z)
    est_imm, mu = run_imm(IMMTracker(OUTPUT_DT, SIGMA), z)

    fig = plt.figure(figsize=(14, 8))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(z[:, 0], z[:, 1], ".", color="0.7", ms=3, label="measurement")
    ax1.plot(states[:, 0], states[:, 1], "k-", lw=1.5, label="true")
    ax1.plot(est_kf[:, 0], est_kf[:, 1], "-", color="tab:blue", lw=1.2,
             label=f"KF q=1 ({position_rmse(est_kf, states, SKIP):.2f} m)")
    ax1.plot(est_imm[:, 0], est_imm[:, 1], "-", color="tab:green", lw=1.2,
             label=f"IMM ({position_rmse(est_imm, states, SKIP):.2f} m)")
    ax1.set_title(f"maneuver (raw {raw_rmse(z, states):.2f} m)")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.axis("equal")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    # 실제 기동 구간(선회·가감속)을 배경색으로 표시
    maneuvering = modes != 0

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(times, np.linalg.norm(est_kf[:, :2] - states[:, :2], axis=1),
             color="tab:blue", lw=1, label="KF q=1")
    ax2.plot(times, np.linalg.norm(est_imm[:, :2] - states[:, :2], axis=1),
             color="tab:green", lw=1, label="IMM")
    shade(ax2, times, maneuvering)
    ax2.set_ylabel("position error [m]")
    ax2.set_ylim(0, 20)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(2, 2, 4)
    ax3.plot(times, mu[:, 1], color="tab:red", lw=1.2,
             label="P(maneuver model)")
    shade(ax3, times, maneuvering)
    ax3.set_xlabel("time [s]")
    ax3.set_ylabel("mode probability")
    ax3.set_ylim(-0.02, 1.02)
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)

    fig.suptitle("IMM (q=0.05 & q=30) vs single Kalman filter — "
                 "shaded = true maneuver interval")
    fig.tight_layout()
    fig.savefig(RESULTS / "imm_tracking.png", dpi=150)
    print("saved results/imm_tracking.png")


def shade(ax, times, mask):
    """mask 가 True 인 연속 구간을 배경색으로 칠한다."""
    start = None
    for k, on in enumerate(mask):
        if on and start is None:
            start = times[k]
        if (not on or k == len(mask) - 1) and start is not None:
            ax.axvspan(start, times[k], color="orange", alpha=0.15)
            start = None


def plot_comparison():
    sensor = PositionSensor(sigma=SIGMA)
    rng = np.random.default_rng(SEED)
    labels = [f"KF q={q:g}" for q in KF_QS] + ["IMM"]
    table = {name: {lab: [] for lab in labels} for name in SCENARIOS}

    for name in SCENARIOS:
        times, states, _ = make_scenario(name)
        for _ in range(N_RUNS):
            z, _ = sensor.measure(times, states, rng)
            for q, lab in zip(KF_QS, labels):
                est = run_filter(KalmanFilterCV(OUTPUT_DT, q, SIGMA), z)
                table[name][lab].append(position_rmse(est, states, SKIP))
            est, _ = run_imm(IMMTracker(OUTPUT_DT, SIGMA), z)
            table[name]["IMM"].append(position_rmse(est, states, SKIP))

    print(f"\n[KF vs IMM] 평균 RMSE (m), {N_RUNS}회")
    print("  " + " " * 10 + "".join(f"{lab:>12s}" for lab in labels))
    for name in SCENARIOS:
        print(f"  {name:10s}" +
              "".join(f"{np.mean(table[name][lab]):12.2f}" for lab in labels))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.8 / len(labels)
    colors = ["tab:cyan", "tab:blue", "tab:purple", "tab:green"]
    xs = np.arange(len(SCENARIOS))
    for i, lab in enumerate(labels):
        means = [np.mean(table[n][lab]) for n in SCENARIOS]
        stds = [np.std(table[n][lab]) for n in SCENARIOS]
        ax.bar(xs + i * width, means, width, yerr=stds, capsize=3,
               label=lab, color=colors[i])
    ax.set_xticks(xs + width * (len(labels) - 1) / 2)
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylabel(f"position RMSE [m] (mean ± std, {N_RUNS} runs)")
    ax.set_title("Each fixed-q KF wins only one scenario; IMM is good on all")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "imm_vs_kf.png", dpi=150)
    print("saved results/imm_vs_kf.png")


def plot_p_stay():
    """모드 유지 확률을 바꾸면? (작으면 모드가 자주 흔들리고, 1 에 가까우면 전환이 늦다)"""
    p_values = [0.8, 0.9, 0.95, 0.99, 0.995, 0.999]
    sensor = PositionSensor(sigma=SIGMA)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    print("\n[p_stay 영향] 평균 RMSE (m)")
    for name in SCENARIOS:
        times, states, _ = make_scenario(name)
        rng = np.random.default_rng(SEED)
        measurements = [sensor.measure(times, states, rng)[0] for _ in range(N_RUNS)]
        means = []
        for p in p_values:
            errs = [position_rmse(run_imm(IMMTracker(OUTPUT_DT, SIGMA, p_stay=p), z)[0],
                                  states, SKIP) for z in measurements]
            means.append(np.mean(errs))
        print(f"  {name:10s}" + "".join(f"{m:7.2f}" for m in means))
        ax.plot(range(len(p_values)), means, "o-", label=name)

    ax.set_xticks(range(len(p_values)))
    ax.set_xticklabels([str(p) for p in p_values])
    ax.set_xlabel("p_stay (probability of keeping the same mode each 0.1 s)")
    ax.set_ylabel(f"position RMSE [m] (mean of {N_RUNS} runs)")
    ax.set_title("IMM sensitivity to mode transition probability")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "imm_p_stay.png", dpi=150)
    print("saved results/imm_p_stay.png")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    plot_tracking()
    plot_comparison()
    plot_p_stay()
