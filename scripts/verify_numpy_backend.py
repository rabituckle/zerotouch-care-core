"""Đối chiếu suy luận numpy với PyTorch trên các checkpoint thật (CẦN cài torch, chỉ chạy một lần để yên tâm).

    python scripts/verify_numpy_backend.py --model-dir models/run5_stride2_aug --folds 0 1 2 3 4

In sai khác tuyệt đối lớn nhất của logit giữa hai bản; kỳ vọng < 1e-4."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from zerotouch.models.numpy_lstm import NumpyBiLSTM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/run5_stride2_aug")
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--trials", type=int, default=20)
    a = ap.parse_args()
    import torch
    import torch.nn as nn

    class Net(nn.Module):               # đúng như FallDetectionLSTM của repo gốc (bidirectional=True)
        def __init__(self, i=15, h=128, layers=2):
            super().__init__()
            self.lstm = nn.LSTM(i, h, layers, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(h * 2, 2)

        def forward(self, x):
            _, (hn, _) = self.lstm(x)
            return self.fc(torch.cat((hn[-2], hn[-1]), dim=1))

    rng = np.random.RandomState(0)
    worst = 0.0
    for f in a.folds:
        path = os.path.join(a.model_dir, f"fold_{f}", "best_model.pth")
        ckpt = torch.load(path, map_location="cpu")
        net = Net()
        net.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        net.eval()
        ref = NumpyBiLSTM(path)
        diff = 0.0
        for _ in range(a.trials):
            x = rng.randn(30, 15).astype(np.float32) * rng.uniform(0.5, 3)
            with torch.no_grad():
                t = net(torch.from_numpy(x)[None])[0].numpy()
            diff = max(diff, float(np.abs(t - ref.logits(x)).max()))
        print(f"fold {f}: max |logit_torch - logit_numpy| = {diff:.2e}")
        worst = max(worst, diff)
    print("ĐẠT" if worst < 1e-4 else "LỆCH - hãy báo lại")
    return 0 if worst < 1e-4 else 1


if __name__ == "__main__":
    sys.exit(main())
