"""
lstm_datasize.py — 학습 데이터 양에 따른 LSTM 성능 (칼만·IMM 은 학습이 필요 없음)

실행:  python src/lstm_datasize.py          (모델 여러 개를 학습하므로 10~30분)
생성:  results/lstm_vs_datasize.png
       data/lstm_n{N}.pt                    (데이터 양별 모델)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from imm import IMMTracker, run_imm
from kalman import KalmanFilterCV, position_rmse, run_filter
from lstm_tracker import ROOT, LSTMTracker
from sensor import PositionSensor
from train_lstm import train
from trajectory import OUTPUT_DT, SPEED0, random_segments, simulate

N_TRAJS = [25, 50, 100, 200, 400]
EPOCHS = 40
N_TEST = 30
SIGMA = 5.0
SKIP = 20
SEED = 7


def make_test_set():
    """학습에 쓰지 않은 무작위 기동 궤적 + 측정 (모든 추적기가 같은 시험지를 푼다)"""
    rng = np.random.default_rng(SEED)
    sensor = PositionSensor(sigma=SIGMA)
    tests = []
    for _ in range(N_TEST):
        times, states, _ = simulate([0.0, 0.0, SPEED0, 0.0], random_segments(rng))
        z, _ = sensor.measure(times, states, rng)
        tests.append((states, z))
    return tests


def mean_rmse(fn, tests):
    return float(np.mean([position_rmse(fn(z), states, SKIP) for states, z in tests]))


if __name__ == "__main__":
    tests = make_test_set()
    kf = mean_rmse(lambda z: run_filter(KalmanFilterCV(OUTPUT_DT, 1.0, SIGMA), z), tests)
    imm = mean_rmse(lambda z: run_imm(IMMTracker(OUTPUT_DT, SIGMA), z)[0], tests)
    print(f"Kalman {kf:.2f} m, IMM {imm:.2f} m (학습 불필요)")

    lstm = []
    for n in N_TRAJS:
        path = ROOT / "data" / f"lstm_n{n}.pt"
        print(f"\n=== {n} trajectories ===")
        train(n, EPOCHS, path, seed=0, plot=False)
        r = mean_rmse(LSTMTracker.load(path).run, tests)
        lstm.append(r)
        print(f"LSTM ({n} traj) test RMSE = {r:.2f} m")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogx(N_TRAJS, lstm, "o-", color="tab:red", label="LSTM")
    ax.axhline(kf, color="tab:blue", ls="--", label=f"Kalman q=1 ({kf:.2f} m)")
    ax.axhline(imm, color="tab:green", ls="--", label=f"IMM ({imm:.2f} m)")
    ax.set_xticks(N_TRAJS)
    ax.set_xticklabels([str(n) for n in N_TRAJS])
    ax.set_xlabel("number of training trajectories (60 s each)")
    ax.set_ylabel(f"test RMSE [m] (mean of {N_TEST} random maneuvers)")
    ax.set_title("How much data does the LSTM need?")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "lstm_vs_datasize.png", dpi=150)
    print("saved results/lstm_vs_datasize.png")
