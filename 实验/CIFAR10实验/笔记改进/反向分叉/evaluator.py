"""Train two terminal-image evaluators on real CIFAR-10, without a diffusion model."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
from features import OUT, SIZES, dataset

N, V, _ = SIZES
TEST = N + V
SEED = 376


class ImageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        c = 3
        for width in (32, 64, 96):
            blocks += [nn.Conv2d(c, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
                       nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c = width
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(96 * 4 * 4, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.blocks(x))


def descriptor(images):
    """Nine orientation bins per 8x8 cell plus mean RGB on a finer 8x8 grid."""
    x = np.asarray(images, dtype=np.float32)
    if x.ndim != 4 or x.shape[1:] != (3, 32, 32) or not np.isfinite(x).all():
        raise ValueError("Expected finite 32x32 RGB images")
    output = []
    for batch in np.array_split(x, max(1, (len(x) + 127)//128)):
        n = len(batch)
        gy, gx = np.gradient(batch, axis=(2, 3))
        mag = np.hypot(gx, gy)
        which = mag.argmax(1, keepdims=True)
        selected = np.take_along_axis(mag, which, axis=1)[:, 0]
        angle = np.arctan2(np.take_along_axis(gy, which, axis=1)[:, 0],
                           np.take_along_axis(gx, which, axis=1)[:, 0])
        bins = np.floor(np.mod(angle, np.pi)*9/np.pi).astype(int).clip(0, 8)
        grid = (np.arange(32)[:, None]//8)*4 + np.arange(32)[None, :]//8
        ids = 9*(np.arange(n)[:, None, None]*16 + grid) + bins
        hist = np.bincount(ids.ravel(), weights=selected.ravel(), minlength=n*144).reshape(n, 16, 9)
        hist = hist / np.maximum(np.linalg.norm(hist, axis=2, keepdims=True), 1e-7)
        color = batch.reshape(n, 3, 8, 4, 8, 4).mean((3, 5))
        output.append(np.hstack([hist.reshape(n, -1), color.reshape(n, -1)]).astype(np.float32))
    return np.concatenate(output)


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_evaluators(folder=HERE):
    folder = Path(folder)
    meta = json.loads((folder / "evaluator.json").read_text())
    for name in ("cnn.pt", "hog_svm.joblib"):
        if file_sha(folder / name) != meta["model_sha256"][name]:
            raise ValueError(f"Unexpected evaluator artifact: {name}")
    cnn = ImageCNN()
    cnn.load_state_dict(torch.load(folder / "cnn.pt", map_location="cpu", weights_only=True))
    return cnn.eval(), joblib.load(folder / "hog_svm.joblib")


@torch.inference_mode()
def evaluate_images(cnn, svm, images):
    x = torch.as_tensor(images, dtype=torch.float32, device="cpu")
    if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32) or not torch.isfinite(x).all() or x.abs().max() > 1.001:
        raise ValueError("Expected images in [-1,1], (n,3,32,32)")
    device = next(cnn.parameters()).device
    probs = torch.cat([cnn(b.to(device)).softmax(1).cpu() for b in x.split(128)]).numpy()
    np.testing.assert_array_equal(svm.classes_, np.arange(10))
    return probs, svm.decision_function(descriptor(x.numpy()))


def train(out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    x, y, ids = dataset()
    with np.load(OUT / "split.npz") as previous:
        np.testing.assert_array_equal(y, previous["y"])
        np.testing.assert_array_equal(ids, previous["ids"])
    images = x[:TEST].to(device)
    labels = torch.from_numpy(y[:TEST]).to(device)
    model = ImageCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    gen = torch.Generator().manual_seed(SEED + 1)
    best = float("inf")
    history = []
    for epoch in range(1, 25):
        model.train()
        for group in torch.randperm(N, generator=gen).split(96):
            idx = group.to(device)
            batch = images[idx]
            flip = torch.rand(len(idx), generator=gen).to(device) < .5
            aug = torch.where(flip[:, None, None, None], batch.flip((-1,)), batch)
            opt.zero_grad()
            nn.functional.cross_entropy(model(aug), labels[idx]).backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(b) for b in images[N:TEST].split(128)])
            val_ce = float(nn.functional.cross_entropy(logits, labels[N:TEST]).item())
        history.append(val_ce)
        if val_ce < best:
            best, best_epoch = val_ce, epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch % 6 == 0:
            print("CNN validation", epoch, val_ce, flush=True)
    model.cpu().load_state_dict(state)
    torch.save(state, out / "cnn.pt")
    svm = make_pipeline(StandardScaler(), SVC(C=5, kernel="rbf", decision_function_shape="ovr"))
    svm.fit(descriptor(x[:N].numpy()), y[:N])
    joblib.dump(svm, out / "hog_svm.joblib")
    prob, scores = evaluate_images(model.eval(), svm, x[TEST:])
    preds = np.stack((prob.argmax(1), scores.argmax(1)))
    np.savez_compressed(out / "real_test.npz", ids=ids[TEST:], y=y[TEST:], cnn_prob=prob, svm_score=scores)
    tv = dict(seed=SEED, augmentation_seed=SEED+1, fit_device=device,
              model_sha256={n:file_sha(out/n) for n in ("cnn.pt", "hog_svm.joblib")},
              script_sha256=file_sha(HERE / "evaluator.py"), split_sha256=file_sha(OUT/"split.npz"),
              validation_ce=history, selected_epoch=best_epoch, real_train=N, real_val=V,
              real_test=len(prob), real_test_accuracy=(preds == y[TEST:]).mean(1).tolist(),
              real_test_macro_f1=[float(f1_score(y[TEST:], p, average="macro")) for p in preds],
              real_test_disagreement=float((preds[0] != preds[1]).mean()),
              class_order=["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"])
    (out / "evaluator.json").write_text(json.dumps(tv, indent=2) + "\n")
    print(tv["selected_epoch"], tv["real_test_accuracy"], tv["real_test_macro_f1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    train(parser.parse_args().out)
