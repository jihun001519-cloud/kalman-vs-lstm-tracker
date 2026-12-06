"""
lstm_tracker.py — 데이터로 학습한 LSTM 추적기

[연계 강의] 9강 RNN
  칼만·IMM 은 '운동 법칙(물리 모델)'을 사람이 정해 준다.
  LSTM 은 운동 법칙 없이, 시뮬레이션으로 만든 (측정열 → 진짜 위치) 예제를 보고 스스로 배운다.

입력 (최근 WINDOW 스텝의 측정)
  각 스텝마다 [dx, dy, valid]
    dx, dy : 기준점(창 안의 가장 최근 유효 측정)에서 본 측정 위치 / SCALE
    valid  : 측정이 있으면 1, 끊겼으면 0 (이때 dx, dy 는 0)
  -> 절대 좌표 대신 '기준점 기준 상대 좌표'를 써서 어디서든 같은 패턴으로 학습되게 한다.
출력
  지금 시각의 진짜 위치 (기준점 기준 상대 좌표 / SCALE)

이 파일은 PyTorch 없이도 import 된다(데이터 준비 함수는 NumPy 만 사용).
PyTorch 는 모델을 만들거나 불러올 때만 필요하다.
"""

from pathlib import Path

import numpy as np

from sensor import PositionSensor
from trajectory import SPEED0, random_segments, simulate

WINDOW = 80             # 입력 창 길이 [스텝] = 8 초 (최대 측정 끊김 6 초보다 길게)
SCALE = 50.0            # 좌표 정규화 [m]
N_FEATURES = 3          # dx, dy, valid
HIDDEN = 64             # LSTM 은닉 상태 크기
LAYERS = 2              # LSTM 층 수

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "data" / "lstm_model.pt"


# ---------------------------------------------------------------------------
# 데이터 준비 (NumPy)
# ---------------------------------------------------------------------------
def last_valid_index(valid):
    """각 시각 k 에서, k 이하 중 가장 최근 유효 측정의 인덱스 (없으면 -1)"""
    idx = np.where(valid, np.arange(len(valid)), -1)
    return np.maximum.accumulate(idx)


def make_features(z):
    """
    측정열 z (n, 2) -> LSTM 입력 X (n, WINDOW, 3), 기준점 ref (n, 2), 사용 가능 여부 ok (n,)
    ok[k] = False 이면 창 안에 유효 측정이 하나도 없어 LSTM 이 추정할 수 없는 시각
    """
    n = len(z)
    valid = ~np.isnan(z[:, 0])
    last = last_valid_index(valid)

    # 창 인덱스: k-WINDOW+1 ... k  (음수는 창 앞쪽 빈칸)
    offsets = np.arange(-WINDOW + 1, 1)
    idx = np.arange(n)[:, None] + offsets[None, :]          # (n, WINDOW)
    in_range = idx >= 0
    idx_c = np.clip(idx, 0, n - 1)

    ok = (last >= 0) & (last >= np.arange(n) - WINDOW + 1)
    ref = np.where(ok[:, None], z[np.clip(last, 0, n - 1)], 0.0)

    win_valid = valid[idx_c] & in_range                      # (n, WINDOW)
    rel = (z[idx_c] - ref[:, None, :]) / SCALE               # (n, WINDOW, 2)
    rel = np.where(win_valid[..., None], rel, 0.0)

    X = np.concatenate([rel, win_valid[..., None].astype(float)], axis=2)
    return X.astype(np.float32), ref, ok


def random_sensor(rng):
    """학습용으로 매번 다른 센서 조건을 만든다 (잡음 크기·이상치·끊김을 골고루 경험하도록)"""
    dropouts = []
    if rng.random() < 0.5:
        start = rng.uniform(10.0, 50.0)
        dropouts.append((start, start + rng.uniform(1.0, 6.0)))
    return PositionSensor(sigma=rng.uniform(2.0, 10.0),
                          outlier_prob=rng.choice([0.0, 0.0, 0.02, 0.05]),
                          dropouts=dropouts)


def rotate_states(states, angle):
    """궤적 전체를 원점 기준으로 회전 (위치와 속도 모두) — 방향 다양화용 데이터 증강"""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    out = states.copy()
    out[:, :2] = states[:, :2] @ R.T
    out[:, 2:] = states[:, 2:] @ R.T
    return out


def make_dataset(n_traj, rng, samples_per_traj=100, max_turn_deg=15.0):
    """
    무작위 궤적 n_traj 개로 학습 예제를 만든다.
    반환: X (N, WINDOW, 3), Y (N, 2)  — Y 는 기준점 기준 진짜 위치 / SCALE
    """
    Xs, Ys = [], []
    for _ in range(n_traj):
        segs = random_segments(rng, max_turn_deg=max_turn_deg)
        times, states, _ = simulate([0.0, 0.0, SPEED0, 0.0], segs)
        states = rotate_states(states, rng.uniform(0, 2 * np.pi))
        z, _ = random_sensor(rng).measure(times, states, rng)

        X, ref, ok = make_features(z)
        Y = ((states[:, :2] - ref) / SCALE).astype(np.float32)

        candidates = np.flatnonzero(ok)
        pick = rng.choice(candidates, size=min(samples_per_traj, len(candidates)),
                          replace=False)
        Xs.append(X[pick])
        Ys.append(Y[pick])
    return np.concatenate(Xs), np.concatenate(Ys)


# ---------------------------------------------------------------------------
# 모델 (PyTorch) — 필요할 때만 import
# ---------------------------------------------------------------------------
def build_model():
    import torch.nn as nn

    class LSTMNet(nn.Module):
        """측정 창 (batch, WINDOW, 3) -> 마지막 스텝의 은닉 상태 -> 위치 (batch, 2)"""

        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(N_FEATURES, HIDDEN, num_layers=LAYERS, batch_first=True)
            self.head = nn.Linear(HIDDEN, 2)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return LSTMNet()


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


class LSTMTracker:
    """학습된 LSTM 으로 측정열 전체의 위치를 추정한다."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH):
        import torch
        model = build_model()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        return cls(model)

    def run(self, z, batch=2048):
        """
        반환: estimates (n, 2)
        창 안에 유효 측정이 없는 시각(긴 끊김)은 LSTM 이 추정할 수 없으므로,
        직전 두 추정으로 등속 외삽한다(한계로 보고서에 기록).
        """
        import torch
        X, ref, ok = make_features(z)
        pred = np.zeros((len(z), 2))
        with torch.no_grad():
            for i in range(0, len(z), batch):
                xb = torch.from_numpy(X[i:i + batch])
                pred[i:i + batch] = self.model(xb).numpy()
        est = ref + pred * SCALE

        est[~ok] = np.nan
        for k in np.flatnonzero(~ok):
            if k >= 2 and not np.isnan(est[k - 1, 0]) and not np.isnan(est[k - 2, 0]):
                est[k] = 2 * est[k - 1] - est[k - 2]
        return est
