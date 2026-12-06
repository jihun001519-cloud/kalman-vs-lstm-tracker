"""
train_lstm.py — LSTM 추적기 학습

실행 예:
  python src/train_lstm.py                          # 기본: 궤적 400개, 40 epoch
  python src/train_lstm.py --n-traj 100 --out data/lstm_n100.pt

생성:  data/lstm_model.pt (학습된 가중치), results/lstm_loss.png (학습 곡선)
CPU 로 약 10~20분 (컴퓨터 성능에 따라 다름)

학습 안정화
  - StepLR: LR_STEP epoch 마다 학습률을 LR_GAMMA 배로 줄인다 (처음엔 크게, 나중엔 미세 조정)
  - 기울기 클리핑: 한 번에 너무 크게 업데이트되는 것을 막는다
  - 검증 loss 가 가장 낮았던 epoch 의 가중치를 저장한다 (마지막 epoch 이 최선이라는 보장이 없음)
"""

import argparse
import copy
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from lstm_tracker import DEFAULT_MODEL_PATH, ROOT, SCALE, build_model, make_dataset

N_VAL_TRAJ = 50
BATCH = 256
LR = 1e-3
LR_STEP = 15        # 이 epoch 마다 학습률 감소
LR_GAMMA = 0.3      # 감소 비율
CLIP_NORM = 1.0     # 기울기 클리핑 상한


def train(n_traj, epochs, out_path, seed=0, plot=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    t0 = time.time()
    X_tr, Y_tr = make_dataset(n_traj, rng)
    X_va, Y_va = make_dataset(N_VAL_TRAJ, rng)
    print(f"data: train {len(X_tr)} windows ({n_traj} traj), "
          f"val {len(X_va)} windows  [{time.time() - t0:.1f}s]")

    X_tr, Y_tr = torch.from_numpy(X_tr), torch.from_numpy(Y_tr)
    X_va, Y_va = torch.from_numpy(X_va), torch.from_numpy(Y_va)

    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_STEP, gamma=LR_GAMMA)
    loss_fn = torch.nn.MSELoss()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params}")

    history = {"train": [], "val": []}
    best_val, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr))
        total = 0.0
        for i in range(0, len(X_tr), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), Y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            opt.step()
            total += loss.item() * len(idx)
        train_loss = total / len(X_tr)
        lr_now = opt.param_groups[0]["lr"]
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_va), Y_va).item()
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())

        # loss 는 (위치 오차/SCALE)² 의 평균 -> 위치 RMSE[m] = sqrt(2·loss)·SCALE
        val_rmse = np.sqrt(2 * val_loss) * SCALE
        print(f"epoch {epoch:3d}  train {train_loss:.5f}  val {val_loss:.5f}  "
              f"(val RMSE ≈ {val_rmse:.2f} m)  lr {lr_now:.0e}  [{time.time() - t0:.0f}s]")

    out_path = Path(out_path)
    out_path.parent.mkdir(exist_ok=True)
    torch.save(best_state, out_path)
    print(f"best epoch {best_epoch} (val RMSE ≈ {np.sqrt(2 * best_val) * SCALE:.2f} m)")
    print(f"saved {out_path}")

    if plot:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.semilogy(range(1, epochs + 1), history["train"], "o-", label="train")
        ax.semilogy(range(1, epochs + 1), history["val"], "s-", label="validation")
        ax.axvline(best_epoch, color="0.5", ls=":", label=f"best epoch {best_epoch}")
        for e in range(LR_STEP, epochs, LR_STEP):
            ax.axvline(e + 0.5, color="tab:orange", alpha=0.3, lw=3)
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE loss (normalized)")
        ax.set_title(f"LSTM training ({n_traj} trajectories)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        (ROOT / "results").mkdir(exist_ok=True)
        fig.savefig(ROOT / "results" / "lstm_loss.png", dpi=150)
        print("saved results/lstm_loss.png")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-traj", type=int, default=400, help="학습 궤적 개수")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.n_traj, args.epochs, args.out, args.seed)
