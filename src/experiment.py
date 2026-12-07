"""
experiment.py — 최종 비교 실험: 측정 그대로 / 칼만 / IMM / LSTM

실행:  python src/experiment.py            (LSTM 은 data/lstm_model.pt 가 있을 때만 포함)
       python src/experiment.py --quick    (반복 횟수를 줄여 빠르게 확인)

생성:  results/rmse_by_scenario.png   시나리오 5종 × 추적기별 RMSE
       results/summary.csv            위 결과 수치표
       results/winner_map.png         잡음 크기 × 기동 격렬함 조건별 승자 지도
       data/scenario_*.csv            실험에 쓴 대표 궤적·측정 데이터
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from imm import IMMTracker, run_imm
from kalman import KalmanFilterCV, position_rmse, run_filter
from lstm_tracker import DEFAULT_MODEL_PATH, LSTMTracker, torch_available
from sensor import PositionSensor
from trajectory import OUTPUT_DT, SPEED0, make_scenario, random_segments, simulate

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"
SEED = 2026
SKIP = 20
KF_Q = 1.0                       # 단일 칼만의 q (직진·기동 사이 절충값)

# 시나리오 이름 -> (궤적, 센서 설정)
SCENARIOS = {
    "straight": ("straight", dict(sigma=5.0)),
    "turn": ("turn", dict(sigma=5.0)),
    "maneuver": ("maneuver", dict(sigma=5.0)),
    "maneuver+dropout": ("maneuver", dict(sigma=5.0, dropouts=[(30.0, 36.0)])),
    "maneuver+outliers": ("maneuver", dict(sigma=5.0, outlier_prob=0.05)),
}

# 승패 지도 격자
SIGMAS = [1.0, 2.0, 5.0, 10.0, 20.0]
MAX_TURNS = [0, 5, 10, 15, 20, 30]           # 무작위 기동의 최대 선회율 [deg/s]
LSTM_TRAIN_SIGMA = (2.0, 10.0)               # LSTM 이 학습한 잡음 범위
LSTM_TRAIN_TURN = 15                         # LSTM 이 학습한 최대 선회율


# ---------------------------------------------------------------------------
def make_trackers(sigma, lstm):
    """추적기 이름 -> (측정열 z -> 위치 추정 (n, ≥2)) 함수"""
    trackers = {
        "Measurement": lambda z: z,
        "Kalman": lambda z: run_filter(KalmanFilterCV(OUTPUT_DT, KF_Q, sigma), z),
        "IMM": lambda z: run_imm(IMMTracker(OUTPUT_DT, sigma), z)[0],
    }
    if lstm is not None:
        trackers["LSTM"] = lstm.run
    return trackers


def load_lstm():
    if not torch_available():
        print("[info] PyTorch 가 없어 LSTM 은 건너뜁니다.")
        return None
    if not DEFAULT_MODEL_PATH.exists():
        print(f"[info] {DEFAULT_MODEL_PATH.name} 가 없어 LSTM 은 건너뜁니다. "
              "먼저 python src/train_lstm.py 를 실행하세요.")
        return None
    print(f"[info] LSTM 모델 불러옴: {DEFAULT_MODEL_PATH}")
    return LSTMTracker.load()


def measurement_rmse(z, states):
    """측정 자체의 RMSE (끊긴 시각 제외) — position_rmse 와 같은 SKIP 적용"""
    return position_rmse(z, states, SKIP)


COLORS = {"Measurement": "0.65", "Kalman": "tab:blue", "IMM": "tab:green",
          "LSTM": "tab:red"}


# ---------------------------------------------------------------------------
# 실험 A: 시나리오별 비교
# ---------------------------------------------------------------------------
def scenario_experiment(lstm, n_runs):
    rng = np.random.default_rng(SEED)
    results = {}
    for label, (traj, sensor_kw) in SCENARIOS.items():
        times, states, _ = make_scenario(traj)
        sensor = PositionSensor(**sensor_kw)
        trackers = make_trackers(sensor.sigma, lstm)
        results[label] = {name: [] for name in trackers}
        for _ in range(n_runs):
            z, _ = sensor.measure(times, states, rng)
            for name, fn in trackers.items():
                results[label][name].append(position_rmse(fn(z), states, SKIP))

    names = list(next(iter(results.values())).keys())
    print(f"\n[실험 A] 시나리오별 평균 RMSE (m), {n_runs}회")
    print(" " * 20 + "".join(f"{n:>13s}" for n in names))
    for label, row in results.items():
        print(f"{label:20s}" + "".join(f"{np.mean(row[n]):13.2f}" for n in names))

    with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenario"] + [f"{n}_mean" for n in names] + [f"{n}_std" for n in names])
        for label, row in results.items():
            w.writerow([label] + [f"{np.mean(row[n]):.3f}" for n in names]
                       + [f"{np.std(row[n]):.3f}" for n in names])
    print("saved results/summary.csv")

    fig, ax = plt.subplots(figsize=(11, 5))
    labels = list(results)
    width = 0.8 / len(names)
    xs = np.arange(len(labels))
    for i, n in enumerate(names):
        means = [np.mean(results[l][n]) for l in labels]
        stds = [np.std(results[l][n]) for l in labels]
        ax.bar(xs + i * width, means, width, yerr=stds, capsize=3, label=n,
               color=COLORS[n])
    ax.set_xticks(xs + width * (len(names) - 1) / 2)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(f"position RMSE [m] (mean ± std, {n_runs} runs)")
    ax.set_title("Tracking error by scenario (sigma = 5 m; Measurement RMSE excludes dropout steps)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "rmse_by_scenario.png", dpi=150)
    print("saved results/rmse_by_scenario.png")
    return results


# ---------------------------------------------------------------------------
# 실험 B: 승패 지도
# ---------------------------------------------------------------------------
def winner_map_experiment(lstm, n_runs):
    rng = np.random.default_rng(SEED + 1)
    names = list(make_trackers(1.0, lstm))[1:]        # 측정 그대로는 경쟁에서 제외
    mean = np.zeros((len(MAX_TURNS), len(SIGMAS), len(names)))

    # 같은 칸에서는 모든 추적기가 같은 궤적·같은 측정으로 경쟁한다
    for i, turn in enumerate(MAX_TURNS):
        trajs = []
        for _ in range(n_runs):
            segs = random_segments(rng, max_turn_deg=turn)
            trajs.append(simulate([0.0, 0.0, SPEED0, 0.0], segs))
        for j, sigma in enumerate(SIGMAS):
            sensor = PositionSensor(sigma=sigma)
            trackers = make_trackers(sigma, lstm)
            errs = {n: [] for n in names}
            for times, states, _ in trajs:
                z, _ = sensor.measure(times, states, rng)
                for n in names:
                    errs[n].append(position_rmse(trackers[n](z), states, SKIP))
            mean[i, j] = [np.mean(errs[n]) for n in names]
        print(f"  max turn {turn:2d} deg/s done")

    print(f"\n[실험 B] 승패 지도 평균 RMSE (m), 칸마다 {n_runs}개 궤적")
    for k, n in enumerate(names):
        print(f"  {n}")
        print("    turn\\sigma" + "".join(f"{s:7.0f}" for s in SIGMAS))
        for i, turn in enumerate(MAX_TURNS):
            print(f"    {turn:9d}" + "".join(f"{mean[i, j, k]:7.2f}" for j in range(len(SIGMAS))))

    winner = np.argmin(mean, axis=2)
    cmap = ListedColormap([COLORS[n] for n in names])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(winner, cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5,
              origin="lower", aspect="auto", alpha=0.75)
    for i in range(len(MAX_TURNS)):
        for j in range(len(SIGMAS)):
            best = mean[i, j, winner[i, j]]
            others = np.delete(mean[i, j], winner[i, j])
            margin = (others.min() - best) / others.min() * 100
            ax.text(j, i, f"{names[winner[i, j]]}\n{best:.2f} m\n(-{margin:.0f}%)",
                    ha="center", va="center", fontsize=7.5)

    if "LSTM" in names:
        # LSTM 학습 범위 표시 (그 밖은 처음 보는 조건)
        j0 = SIGMAS.index(LSTM_TRAIN_SIGMA[0]) - 0.5
        j1 = SIGMAS.index(LSTM_TRAIN_SIGMA[1]) + 0.5
        i1 = MAX_TURNS.index(LSTM_TRAIN_TURN) + 0.5
        ax.add_patch(Rectangle((j0, -0.5), j1 - j0, i1 + 0.5, fill=False,
                               ls="--", lw=1.5, ec="k"))
        ax.text(j1 - 0.05, i1 - 0.05, "LSTM training range", ha="right", va="top",
                fontsize=7, style="italic")

    ax.set_xticks(range(len(SIGMAS)))
    ax.set_xticklabels([f"{s:g}" for s in SIGMAS])
    ax.set_yticks(range(len(MAX_TURNS)))
    ax.set_yticklabels([str(t) for t in MAX_TURNS])
    ax.set_xlabel("sensor noise sigma [m]")
    ax.set_ylabel("max turn rate of maneuvers [deg/s]")
    ax.set_title("Winner map: lowest RMSE in each condition\n"
                 "(cell: winner / its RMSE / margin over runner-up)")
    fig.tight_layout()
    fig.savefig(RESULTS / "winner_map.png", dpi=150)
    print("saved results/winner_map.png")

    np.save(RESULTS / "winner_map_rmse.npy", mean)
    return mean, names


# ---------------------------------------------------------------------------
def export_data():
    """대표 시나리오의 진짜 궤적과 측정값을 CSV 로 저장 (제출물 data/ 용)"""
    rng = np.random.default_rng(SEED)
    for label in ["straight", "turn", "maneuver"]:
        times, states, modes = make_scenario(label)
        z, _ = PositionSensor(sigma=5.0).measure(times, states, rng)
        path = DATA / f"scenario_{label}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t", "true_x", "true_y", "true_vx", "true_vy", "mode",
                        "meas_x", "meas_y"])
            for k in range(len(times)):
                w.writerow([f"{times[k]:.1f}", *[f"{v:.4f}" for v in states[k]],
                            int(modes[k]), f"{z[k, 0]:.4f}", f"{z[k, 1]:.4f}"])
    print("saved data/scenario_{straight,turn,maneuver}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="반복 횟수를 줄여 빠르게 실행")
    args = parser.parse_args()
    n_a, n_b = (5, 3) if args.quick else (20, 8)

    RESULTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    lstm = load_lstm()
    export_data()
    scenario_experiment(lstm, n_a)
    winner_map_experiment(lstm, n_b)
