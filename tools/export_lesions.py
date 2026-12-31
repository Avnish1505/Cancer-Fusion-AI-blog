"""Pack v1's and v2's real ISIC 2018 predictions into the small table the page draws.

    python tools/export_lesions.py ../cancer-fusion-ai > lesions.json

Reads only committed logits and reports/v2/analysis.json from the main repo. No torch needed.
One lesion per test image, in cache order. Columns:
  y   true class          a   v1's top class      b   v2's top class
  p   v1 confidence in a  q   v2 confidence in b  (percent, after temperature scaling)
  m   v1 malignant        n   v2 malignant        (log-odds x100000)
Class order: akiec bcc bkl df mel nv vasc. Malignant = akiec, bcc, mel.
"""
import io, json, pickle, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1])
MAL = [0, 1, 4]


def load_pt(path):
    """Read one tensor from a torch.save file without importing torch or running pickled code."""
    z = zipfile.ZipFile(path)
    base = next(n for n in z.namelist() if n.endswith("data.pkl"))[:-8]
    kinds = {"FloatStorage": "<f4", "LongStorage": "<i8", "DoubleStorage": "<f8"}

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name in kinds: return name
            if name == "_rebuild_tensor_v2":
                return lambda st, off, size, stride, *_: st[off:off + int(np.prod(size))].reshape(size)
            if name == "OrderedDict": return dict
            raise pickle.UnpicklingError(f"unexpected {mod}.{name}")
        def persistent_load(self, pid):
            return np.frombuffer(z.read(f"{base}data/{pid[2]}"), kinds[pid[1]])

    return U(io.BytesIO(z.read(base + "data.pkl"))).load()


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def columns(logits, T):
    p = softmax(logits.astype(np.float64) / T)
    x = logits.astype(np.float64) / T
    ben = [k for k in range(7) if k not in MAL]
    return p.argmax(1), p.max(1), np.logaddexp.reduce(x[:, MAL], 1) - np.logaddexp.reduce(x[:, ben], 1)


v1, y = (load_pt(ROOT / f"reports/isic2018_test/cache/isic2018_test_{k}.pt") for k in ("logits", "labels"))
v2, y2 = (load_pt(ROOT / f"reports/v2/fusion/eval/cache/external_isic2018_with_metadata_{k}.pt") for k in ("logits", "labels"))
assert np.array_equal(y, y2)
safety = json.loads((ROOT / "reports/v2/analysis.json").read_text())["safety_layer"]
s1, s2 = safety["v1"], safety["v2_fusion"]
a, p, m = columns(v1, s1["temperature"])
b, q, n = columns(v2, s2["temperature"])
lo = lambda x: float(np.log(x / (1 - x)))
bal = lambda t: float(np.mean([(t[y == k] == k).mean() for k in range(7)]))
mal = np.isin(y, MAL)

def flag(pm, thr):
    f = pm >= lo(thr)
    return {"caught": int((f & mal).sum()), "missed": int((~f & mal).sum()), "false": int((f & ~mal).sum()),
            "sens": float(f[mal].mean()), "spec": float((~f[~mal]).mean())}

check = {"n": len(y), "malignant": int(mal.sum()), "classes": np.bincount(y, minlength=7).tolist(),
         "bal": [bal(a), bal(b)], "acc": [float((a == y).mean()), float((b == y).mean())],
         "recall": [[float((t[y == k] == k).mean()) for k in range(7)] for t in (a, b)],
         "flag": [flag(m, s1["malignant_threshold"]), flag(n, s2["malignant_threshold"])]}
print(json.dumps(check, indent=1), file=sys.stderr)
cl = lambda v: [int(round(x * 100000)) for x in v]
s = lambda v: "".join(map(str, v.tolist()))
json.dump({"y": s(y), "a": s(a), "b": s(b), "p": (p * 100).round().astype(int).tolist(), "q": (q * 100).round().astype(int).tolist(),
           "m": cl(m), "n": cl(n), "t1": round(lo(s1["malignant_threshold"]), 4), "t2": round(lo(s2["malignant_threshold"]), 4)},
          sys.stdout, separators=(",", ":"))
