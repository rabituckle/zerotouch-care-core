"""BiLSTM suy luận THUẦN NUMPY, đọc trực tiếp checkpoint .pth của PyTorch (không cần cài torch).

Kiến trúc khớp `FallDetectionLSTM` của repo gốc: LSTM nhiều lớp (hai chiều) -> ghép trạng thái ẩn cuối của lớp
trên cùng (h_n[-2] chiều xuôi, h_n[-1] chiều ngược) -> Linear -> softmax. Thứ tự cổng của PyTorch: (i, f, g, o).
Dùng `scripts/verify_numpy_backend.py` (cần torch) để đối chiếu với bản torch trên máy bạn."""
import io
import pickle
import zipfile

import numpy as np

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32}


class _Storage:
    def __init__(self, key, dtype):
        self.key, self.dtype = key, dtype


def _rebuild_tensor(storage, offset, size, stride, *_):
    return ("tensor", storage, offset, tuple(size), tuple(stride))


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2":
            return _rebuild_tensor
        if module == "torch" and name.endswith("Storage"):
            return name
        if module == "collections" and name == "OrderedDict":
            import collections
            return collections.OrderedDict
        return type(name, (), {"__init__": lambda self, *a, **k: None, "__setstate__": lambda self, s: None})

    def persistent_load(self, pid):
        return _Storage(pid[2], _DTYPES.get(pid[1], np.float32))


def load_state_dict(path):
    """Đọc 'model_state_dict' từ file .pth (định dạng zip của PyTorch >= 1.6) -> {tên: ndarray}."""
    with zipfile.ZipFile(path) as z:
        pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
        root = pkl[: -len("data.pkl")]
        obj = _Unpickler(io.BytesIO(z.read(pkl))).load()
        sd = obj.get("model_state_dict", obj)
        out = {}
        for name, t in sd.items():
            _, storage, offset, size, stride = t
            raw = np.frombuffer(z.read(f"{root}data/{storage.key}"), dtype=storage.dtype)
            n = int(np.prod(size)) if size else 1
            out[name] = np.array(raw[offset: offset + n]).reshape(size).astype(np.float32)
    return out


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _lstm_direction(x, w_ih, w_hh, b, reverse):
    """x: (T, in). Trả về (outputs (T, H), h_cuối)."""
    T, H = x.shape[0], w_hh.shape[1]
    h = np.zeros(H, dtype=np.float32)
    c = np.zeros(H, dtype=np.float32)
    out = np.zeros((T, H), dtype=np.float32)
    proj = x @ w_ih.T + b                                    # (T, 4H) tính trước phần phụ thuộc đầu vào
    for t in (range(T - 1, -1, -1) if reverse else range(T)):
        g = proj[t] + w_hh @ h
        i, f, gg, o = g[:H], g[H:2 * H], g[2 * H:3 * H], g[3 * H:]
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(gg)
        h = _sigmoid(o) * np.tanh(c)
        out[t] = h
    return out, h


class NumpyBiLSTM:
    def __init__(self, path, num_layers=2, bidirectional=True):
        self.sd = load_state_dict(path)
        self.num_layers, self.bidirectional = num_layers, bidirectional
        self.input_size = self.sd["lstm.weight_ih_l0"].shape[1]
        self.hidden = self.sd["lstm.weight_hh_l0"].shape[1]
        self.fc_w, self.fc_b = self.sd["fc.weight"], self.sd["fc.bias"]

    def logits(self, seq):
        """seq: (T, input_size) đã chuẩn hoá -> logits (num_classes,)."""
        x = np.asarray(seq, dtype=np.float32)
        dirs = [("", False), ("_reverse", True)] if self.bidirectional else [("", False)]
        last = []
        for layer in range(self.num_layers):
            outs, hs = [], []
            for suffix, rev in dirs:
                w_ih = self.sd[f"lstm.weight_ih_l{layer}{suffix}"]
                w_hh = self.sd[f"lstm.weight_hh_l{layer}{suffix}"]
                b = self.sd[f"lstm.bias_ih_l{layer}{suffix}"] + self.sd[f"lstm.bias_hh_l{layer}{suffix}"]
                o, h = _lstm_direction(x, w_ih, w_hh, b, rev)
                outs.append(o)
                hs.append(h)
            x = np.concatenate(outs, axis=1) if len(outs) > 1 else outs[0]
            last = hs
        hidden = np.concatenate(last) if len(last) > 1 else last[0]
        return hidden @ self.fc_w.T + self.fc_b

    def predict_proba(self, seq):
        z = self.logits(seq)
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()
