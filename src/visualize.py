"""
visualize.py — 발표 데모용 추적 애니메이션

실행:  python src/visualize.py                       (복합 기동)
       python src/visualize.py --scenario turn
       python src/visualize.py --dropout             (30~36 초 측정 끊김 추가)

생성:  results/demo_<scenario>.gif
       왼쪽: 진짜 표적·측정·추적기들의 궤적
       오른쪽 위: 추적기별 현재 오차,  오른쪽 아래: IMM 의 '기동 모델' 확률
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from experiment import COLORS, KF_Q, load_lstm
from imm import IMMTracker, run_imm
from kalman import KalmanFilterCV, run_filter
from sensor import PositionSensor
from trajectory import OUTPUT_DT, make_scenario

RESULTS = Path(__file__).resolve().parent.parent / "results"
SIGMA = 5.0
SEED = 42
STEP = 2          # 프레임당 진행 스텝 (2 스텝 = 0.2 초)
FPS = 15
ERR_YMAX = 25.0


def run_all(scenario, dropout):
    rng = np.random.default_rng(SEED)
    times, states, _ = make_scenario(scenario)
    dropouts = [(30.0, 36.0)] if dropout else []
    z, _ = PositionSensor(sigma=SIGMA, dropouts=dropouts).measure(times, states, rng)

    est = {"Kalman": run_filter(KalmanFilterCV(OUTPUT_DT, KF_Q, SIGMA), z)[:, :2]}
    imm_est, mu = run_imm(IMMTracker(OUTPUT_DT, SIGMA), z)
    est["IMM"] = imm_est[:, :2]
    lstm = load_lstm()
    if lstm is not None:
        est["LSTM"] = lstm.run(z)
    return times, states, z, est, mu, dropouts


def animate(scenario, dropout):
    times, states, z, est, mu, dropouts = run_all(scenario, dropout)
    names = list(est)
    err = {n: np.linalg.norm(est[n] - states[:, :2], axis=1) for n in names}

    fig = plt.figure(figsize=(11, 5.5))
    ax = fig.add_subplot(1, 2, 1)
    ax_err = fig.add_subplot(2, 2, 2)
    ax_mu = fig.add_subplot(2, 2, 4)

    pad = 40
    ax.set_xlim(states[:, 0].min() - pad, states[:, 0].max() + pad)
    ax.set_ylim(states[:, 1].min() - pad, states[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.plot(states[:, 0], states[:, 1], color="0.88", lw=1)
    meas, = ax.plot([], [], ".", color="0.6", ms=3, label="measurement")
    true_dot, = ax.plot([], [], "ko", ms=7, label="true target")
    lines, dots = {}, {}
    for n in names:
        lines[n], = ax.plot([], [], "-", color=COLORS[n], lw=1.6, label=n)
        dots[n], = ax.plot([], [], "o", color=COLORS[n], ms=6)
    ax.legend(loc="best", fontsize=8)
    title = ax.set_title("")

    for a in (ax_err, ax_mu):
        a.set_xlim(times[0], times[-1])
        a.grid(alpha=0.3)
        for start, end in dropouts:
            a.axvspan(start, end, color="tab:red", alpha=0.1)
    ax_err.set_ylim(0, ERR_YMAX)
    ax_err.set_ylabel("position error [m]")
    err_lines = {n: ax_err.plot([], [], color=COLORS[n], lw=1.2, label=n)[0] for n in names}
    ax_err.legend(fontsize=7, loc="upper left")
    ax_mu.set_ylim(-0.02, 1.02)
    ax_mu.set_xlabel("time [s]")
    ax_mu.set_ylabel("IMM P(maneuver)")
    mu_line, = ax_mu.plot([], [], color="tab:green", lw=1.2)

    def update(i):
        k = min(i * STEP, len(times) - 1)
        meas.set_data(z[:k + 1, 0], z[:k + 1, 1])
        true_dot.set_data([states[k, 0]], [states[k, 1]])
        for n in names:
            lines[n].set_data(est[n][:k + 1, 0], est[n][:k + 1, 1])
            dots[n].set_data([est[n][k, 0]], [est[n][k, 1]])
            err_lines[n].set_data(times[:k + 1], err[n][:k + 1])
        mu_line.set_data(times[:k + 1], mu[:k + 1, 1])
        status = "  [SENSOR DROPOUT]" if np.isnan(z[k, 0]) else ""
        title.set_text(f"t = {times[k]:4.1f} s{status}\n" +
                       "   ".join(f"{n} {err[n][k]:4.1f} m" for n in names))
        return []

    n_frames = len(times) // STEP + 1
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    fig.tight_layout()
    suffix = "_dropout" if dropout else ""
    path = RESULTS / f"demo_{scenario}{suffix}.gif"
    anim.save(path, writer=PillowWriter(fps=FPS), dpi=80)
    print(f"saved {path.relative_to(path.parent.parent)}  "
          f"({n_frames} frames, {n_frames / FPS:.0f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="maneuver",
                        choices=["straight", "turn", "maneuver"])
    parser.add_argument("--dropout", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    animate(args.scenario, args.dropout)
