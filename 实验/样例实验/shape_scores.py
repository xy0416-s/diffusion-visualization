"""Evaluate generated shapes in original pixel units. Labels exist only for clean shapes."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier


def fit_image_evaluators(train, ytrain, valid, yvalid):
    candidates = []
    for c in (0.01, 0.1, 1.0, 10.0):
        model = LogisticRegression(C=c, max_iter=1000).fit(train, ytrain)
        score = f1_score(yvalid, model.predict(valid), average="macro")
        candidates.append((score, -c, model))
    primary = max(candidates, key=lambda candidate: candidate[:2])[2]
    knn = KNeighborsClassifier(n_neighbors=5).fit(train, ytrain)
    return {"logistic": primary, "knn": knn}


def background_check(models, train, test, ytest, generated, seed):
    # Define the background using training pixels only. Keep the foreground intact.
    sigma = train.astype(np.float64).std(axis=0)
    mask = sigma < 0.05
    noisy = test.copy()
    rng = np.random.default_rng(seed)
    noisy[:, mask] = np.clip(test[:, mask] + rng.normal(0, 0.06, (len(test), mask.sum())), -1, 1)
    metrics, predictions = {}, {}
    for name, model in models.items():
        clean = model.predict(test)
        stressed = model.predict(noisy)
        generated_labels = model.predict(generated)
        predictions[name] = generated_labels
        metrics[name] = {
            "clean_accuracy": float(accuracy_score(ytest, clean)),
            "clean_macro_f1": float(f1_score(ytest, clean, average="macro")),
            "background_noise_accuracy": float(accuracy_score(ytest, stressed)),
            "background_flip_fraction": float(np.mean(clean != stressed)),
            "generated_square_count": int(generated_labels.sum()),
            "generated_square_fraction": float(generated_labels.mean()),
        }
    return {"metrics": metrics, "background_pixels": int(mask.sum()),
            "generated_disagreement_count": int(np.count_nonzero(predictions["logistic"] != predictions["knn"])),
            "minimum_nonzero_pixel_sd": float(sigma[sigma > 0].min()),
            "generated_background_rms": float(np.sqrt(np.mean((generated[:, mask] - train[:, mask].mean(0))**2))),
            "noise_sd_before_clip": 0.06, "stress_seed": seed, "n_generated": len(generated),
            "selected_C": models["logistic"].C, "k": models["knn"].n_neighbors}


def bootstrap_mean(values, seed):
    rng = np.random.default_rng(seed)
    estimates = values[rng.integers(0, len(values), size=(1000, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(estimates, [0.025, 0.975])]


def agreement(labels, seed):
    _, branches = labels.shape
    i, j = np.triu_indices(branches, k=1)
    per_root = (labels[:, i] == labels[:, j]).mean(axis=1)
    square = float(labels.mean())
    chance = square**2 + (1-square)**2
    return {"class_agreement": float(per_root.mean()), "ci95": bootstrap_mean(per_root, seed),
            "chance_from_marginal": chance, "square_fraction": square,
            "normalized_agreement": None if chance == 1 else float((per_root.mean()-chance)/(1-chance))}
