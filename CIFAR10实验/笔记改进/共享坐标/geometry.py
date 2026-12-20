"""Shared, training-fitted coordinates and native-space paired drift on CIFAR-10."""
import argparse
import csv
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/cifar-geometry-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "results"
TIMES = (0, 100, 300, 600, 900)
REF = TIMES.index(100)
K = 15
SEED = 42
CLASSES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车")
COLORS = ("#2067bc", "#ed882d", "#2a9d65", "#d23e59", "#9062c1",
          "#885032", "#db66ae", "#75828d", "#bcac11", "#009ca9")


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def load_inputs():
    with np.load(RAW / "split.npz") as split:
        n, v, m = map(int, split["sizes"])
        ids, y = split["ids"], split["y"]
    if (n, v, m) != (4000, 1000, 2000) or len(np.unique(ids)) != n + v + m:
        raise ValueError("Unexpected CIFAR-10 split")
    train, test = [], []
    source = {"ids": digest(ids), "labels": digest(y)}
    for t in TIMES:
        with np.load(RAW / f"ddpm_{t}.npz") as data:
            np.testing.assert_array_equal(data["ids"], ids)
            a = data["up"]
        if a.shape != (len(ids), 1024) or not np.isfinite(a).all():
            raise ValueError(f"Invalid up activations at t={t}")
        source[f"up_{t}"] = digest(a)
        train.append(a[:n].copy())
        test.append(a[n+v:].astype(np.float64))
    return train, test, ids[:n], ids[n+v:], y[n+v:], source


def neighbors(a):
    # Center first to retain precision for activations with a large global offset.
    x = np.asarray(a, dtype=np.float64)
    x = x - x.mean(0)
    norm = np.einsum("ij,ij->i", x, x)
    d = norm[:, None] + norm[None, :] - 2 * x @ x.T
    np.fill_diagonal(d, np.inf)
    # Stable sort uses the original row order to break exact ties.
    return np.argsort(d, axis=1, kind="stable")[:, :K]


def overlap(a, b):
    return (a[:, :, None] == b[:, None, :]).any(axis=2).mean(axis=1)


def project(train, test, centers):
    import umap
    common = np.concatenate(train)
    # Fit on the pooled training rows. Exact covariance solver costs little at 1,024 columns.
    pca = PCA(n_components=64, whiten=False, svd_solver="covariance_eigh")
    pca.fit(common.astype(np.float64))
    propagated = np.asarray(pca.transform(common), dtype=np.float32)
    model = umap.UMAP(n_neighbors=K, n_components=2, min_dist=.1, metric="euclidean",
                      random_state=SEED, transform_seed=SEED, n_jobs=1, n_epochs=250,
                      compatibility_layout=True)
    print("Fitting UMAP on 20,000 training rows", flush=True)
    model.fit(propagated)
    pcs = np.stack([[pca.transform(x) for x in test],
                    [pca.transform(x - centers[i] + centers[REF]) if i != REF
                     else pca.transform(x) for i, x in enumerate(test)]])
    # Make one transform call for all distinct queries using the same graph and settings.
    keys = [(r, i) for r in range(2) for i in range(len(TIMES)) if (r, i) != (1, REF)]
    print("Transforming held-out activations", flush=True)
    queries = np.concatenate([pcs[key] for key in keys]).astype(np.float32)
    flat = model.transform(queries)
    umap_xy = np.empty(pcs.shape[:3] + (2,), dtype=flat.dtype)
    for key, group in zip(keys, np.split(flat, len(keys)), strict=True):
        umap_xy[key] = group
    umap_xy[1, REF] = umap_xy[0, REF]
    return dict(pc64=pcs, umap_xy=umap_xy, basis=pca.components_, mean=pca.mean_,
                variance_ratio=pca.explained_variance_ratio_)


def summarize(test, y, centers, pcs, xy):
    base_nbrs = neighbors(test[REF])
    rows, class_rows = [], []
    for i, (t, raw) in enumerate(zip(TIMES, test, strict=True)):
        delta = raw - test[REF]
        drift = delta.mean(0)
        total = float(np.sum(delta**2) / len(y))
        common = float(drift @ drift)
        residual = float(np.sum((delta - drift)**2) / len(y))
        np.testing.assert_allclose(common + residual, total, rtol=1e-11)
        shifted = raw - centers[i] + centers[REF]
        aligned_energy = float(np.sum((shifted - test[REF])**2) / len(y))
        native = neighbors(raw)
        np.testing.assert_array_equal(native, neighbors(shifted))
        pc_nbrs = neighbors(pcs[0, i])
        np.testing.assert_array_equal(pc_nbrs, neighbors(pcs[1, i]))
        retaining = overlap(native, base_nbrs)
        purity = (y[native] == y[:, None]).mean(1)
        rows.append(dict(t=t, total_energy=total, common_drift_energy=common,
                         image_residual_energy=residual, common_fraction=common/total if total else "",
                         after_train_mean_alignment_energy=aligned_energy,
                         original_agreement15=float(purity.mean()), overlap15_with_t100=float(retaining.mean()),
                         pc64_agreement15=float((y[pc_nbrs] == y[:, None]).mean()),
                         umap2_raw_agreement15=float((y[neighbors(xy[0, i])] == y[:, None]).mean()),
                         umap2_aligned_agreement15=float((y[neighbors(xy[1, i])] == y[:, None]).mean())))
        for c, label in enumerate(CLASSES):
            idx = y == c
            class_rows.append(dict(t=t, label=c, class_name=label, n=int(idx.sum()),
                                   original_agreement15=float(purity[idx].mean()),
                                   overlap15_with_t100=float(retaining[idx].mean())))
    return rows, class_rows


def plot(coords, y, rows, out):
    plt.rcParams.update({"font.family": ["Arial", "Hiragino Sans GB", "Heiti SC", "DejaVu Sans"],
                         "font.size": 10, "axes.unicode_minus": False, "pdf.fonttype": 42,
                         "text.color": "#193746", "axes.labelcolor": "#314e5f"})
    order = np.random.default_rng(SEED).permutation(len(y))
    for name, arr in [("PCA", coords["pc64"][:, :, :, :2]), ("UMAP", coords["umap_xy"])]:
        fig, axes = plt.subplots(2, 5, figsize=(14, 6.15), sharex=True, sharey=True)
        fig.subplots_adjust(top=.79, bottom=.15, left=.075, right=.985, hspace=.14, wspace=.08)
        fig.text(.06, .925, f"同一批测试图在共享 {name} 坐标中的上采样层激活", fontsize=19, weight="bold")
        fig.text(.06, .855, "上排为原始激活，下排按各时刻训练集均值平移至 t=100。每格包含同一批 2,000 张测试图，坐标范围一致。")
        # Fix global axis limits so that row and column comparisons retain displacement.
        lower, upper = arr.min(axis=(0, 1, 2)), arr.max(axis=(0, 1, 2))
        pad = .035*(upper-lower)
        for r in range(2):
            for i, t in enumerate(TIMES):
                ax = axes[r,i]
                ac = arr[r,i,order]
                ax.scatter(ac[:,0], ac[:,1], c=np.array(COLORS)[y[order]], s=3.5,
                           alpha=.55, linewidths=0, rasterized=True)
                ax.set_xlim(lower[0]-pad[0], upper[0]+pad[0])
                ax.set_ylim(lower[1]-pad[1], upper[1]+pad[1])
                ax.set_aspect("equal", adjustable="box")
                ax.set_facecolor("#f5f8fa")
                ax.tick_params(labelsize=7, length=2)
                for side in ax.spines.values():
                    side.set_color("#d1dee3")
                if r == 0:
                    ax.set_title(f"t = {t}", weight="bold")
                if i == 0:
                    ax.set_ylabel("原始" if r == 0 else "均值对齐")
        handles = [plt.Line2D([],[], marker="o", ls="", color=c, ms=6) for c in COLORS]
        fig.legend(handles, CLASSES, loc="lower center", ncol=10, frameon=False, bbox_to_anchor=(.5,.065))
        fig.text(.06,.027,"坐标仅用训练图拟合。类别颜色仅用于绘图。两排 t=100 显示同一组坐标。",fontsize=9)
        fig.savefig(out/f"共享{name}.png",dpi=155)
        plt.close(fig)
    fig, (left,right) = plt.subplots(1,2,figsize=(11.2,4.4))
    fig.subplots_adjust(bottom=.17,top=.80,wspace=.30)
    left.bar(np.arange(5),[r["common_drift_energy"] for r in rows],color="#24768a",label="共同位移")
    left.bar(np.arange(5),[r["image_residual_energy"] for r in rows],
             bottom=[r["common_drift_energy"] for r in rows],color="#bad7da",label="逐图剩余")
    left.set_ylabel("平均平方位移（原激活单位的平方）")
    left.set_title("相对于 t=100 的配对位移")
    left.legend(frameon=False)
    for field,label,color in [("original_agreement15","15 个近邻的同类比例","#21778b"),
                              ("overlap15_with_t100","与 t=100 的近邻重合率","#a45635")]:
        right.plot(np.arange(5),[100*r[field] for r in rows],".-",color=color,label=label)
    right.set_ylabel("比例（%）")
    right.set_ylim(-2,104)
    right.set_title("1,024 维原生空间的近邻")
    right.legend(frameon=False,fontsize=9)
    for ax in (left,right):
        ax.set_xticks(range(5),TIMES)
        ax.set_xlabel("前向时间步（横轴等距列举）")
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out/"位移与近邻.png",dpi=155)
    plt.close(fig)


def tables(path, rows, verify):
    if verify:
        with path.open(encoding="utf-8") as handle:
            old = list(csv.DictReader(handle))
        assert len(old) == len(rows)
        for expected, row in zip(old, rows, strict=True):
            assert expected.keys() == row.keys()
            for key, value in row.items():
                if isinstance(value, str):
                    assert expected[key] == value
                else:
                    np.testing.assert_allclose(float(expected[key]), value, atol=1e-11, rtol=1e-11)
    else:
        with path.open("w", encoding="utf-8",newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    out = args.out
    train, test, train_ids, ids, y, source = load_inputs()
    centers = np.stack([a.mean(axis=0,dtype=np.float64) for a in train])
    path = out/"coordinates.npz"
    if args.verify:
        meta = json.loads((out/"manifest.json").read_text())
        assert meta["source_sha256"] == source
        with np.load(path) as saved:
            for key, a in [("train_ids",train_ids),("ids",ids),("y",y),("times",TIMES),("train_means",centers)]:
                np.testing.assert_array_equal(saved[key], a)
            coords = {key:saved[key] for key in ("pc64","umap_xy","basis","mean","variance_ratio")}
        assert meta["coordinate_array_sha256"] == {k:digest(a) for k,a in coords.items()}
        np.testing.assert_allclose(coords["mean"],centers.mean(0),atol=1e-9)
        for i,a in enumerate(test):
            for row,x in enumerate((a,a-centers[i]+centers[REF])):
                expected = (x-coords["mean"]) @ coords["basis"].T
                np.testing.assert_allclose(coords["pc64"][row,i], expected,atol=1e-9)
    else:
        out.mkdir(parents=True,exist_ok=True)
        coords = project(train, test, centers)
        np.savez_compressed(path, **coords, train_ids=train_ids,ids=ids,y=y,times=TIMES,train_means=centers)
    rows, by_class = summarize(test, y, centers, coords["pc64"], coords["umap_xy"])
    tables(out/"geometry.csv", rows, args.verify)
    tables(out/"by_class.csv", by_class, args.verify)
    if not args.verify:
        plot(coords,y,rows,out)
        manifest = {"source_sha256":source, "coordinate_array_sha256":{k:digest(a) for k,a in coords.items()},
                    "train_shape":[len(train_ids)*len(TIMES),1024],"seed":SEED,"n_neighbors":K,
                    "variance_retained_pc2":float(coords["variance_ratio"][:2].sum()),
                    "variance_retained_pc64":float(coords["variance_ratio"].sum()),
                    "versions":{k:version(k) for k in ("numpy","scipy","scikit-learn","umap-learn",
                                                       "numba","matplotlib","pynndescent")}}
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print("Verified five matched timesteps, 2,000 test IDs, drift identity, 15-neighbor translation invariance and numeric tables.",flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
