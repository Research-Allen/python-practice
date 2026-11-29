import os
import pickle
import tempfile
import time
import warnings
import numpy as np
from scipy.stats import wilcoxon
from sklearn.datasets import load_iris, load_breast_cancer, load_wine, load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from AGNN import OptimalCrossTowerAGNN, make_two_spirals

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except ImportError:
    HAS_CAT = False


def ci95(arr):
    arr = np.asarray(arr, dtype=float)
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    h = 1.96 * s / np.sqrt(max(1, len(arr)))
    return m, s, m - h, m + h


def wilcoxon_wtl(ours, other):
    diff = np.asarray(ours, dtype=float) - np.asarray(other, dtype=float)
    w = int(np.sum(diff > 1e-12))
    t = int(np.sum(np.abs(diff) <= 1e-12))
    l = int(np.sum(diff < -1e-12))
    if np.all(np.abs(diff) <= 1e-12):
        return f"{w}/{t}/{l}", 1.0000
    _, p = wilcoxon(ours, other, zero_method="wilcox", alternative="two-sided")
    return f"{w}/{t}/{l}", float(p)


def serialized_model_bytes(clf, kind):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as tmp:
        path = tmp.name
    try:
        if kind in ("xgb", "cat") and hasattr(clf, "save_model"):
            clf.save_model(path)
        else:
            with open(path, "wb") as f:
                pickle.dump(clf, f)
        return os.path.getsize(path)
    finally:
        if os.path.exists(path):
            os.remove(path)


def load_all_datasets():
    X_sp, y_sp = make_two_spirals(samples=1000, turns=2.0, noise=0.12, noise_dims=30, seed=42)
    iris = load_iris()
    bc = load_breast_cancer()
    wine = load_wine()
    digits = load_digits()
    return {
        "Two Spirals (32D)": (X_sp, y_sp, 20),
        "Iris (4D)": (iris.data, iris.target, 4),
        "Breast Cancer (30D)": (bc.data, bc.target, 18),
        "Wine (13D)": (wine.data, wine.target, 13),
        "UCI Digits (64D)": (digits.data, digits.target, 24),
    }


def main():
    datasets = load_all_datasets()
    out_lines = []

    def log(s=""):
        print(s)
        out_lines.append(s)

    log("=" * 96)
    log("BENCHMARK: OptimalCrossTowerAGNN vs. XGBoost & Boosting Baselines (15 SPLITS)")
    log("=" * 96)

    for ds_name, (X, y, m_axes) in datasets.items():
        n_classes = len(np.unique(y))
        agnn_accs, agnn_f1s, agnn_tr, agnn_inf = [], [], [], []
        xgb_accs, xgb_f1s, xgb_bytes, xgb_tr, xgb_inf = [], [], [], [], []
        bst_accs, bst_f1s, bst_bytes, bst_tr, bst_inf = [], [], [], [], []
        bst_label = "CatBoost (150 trees)" if HAS_CAT else "HistGBDT (150 iters)"

        for seed in range(15):
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=seed
            )
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

            agnn = OptimalCrossTowerAGNN(
                output_dim=n_classes,
                max_axes=m_axes,
                max_units=45,
                learning_rate=0.04,
                sparsity_penalty=0.025,
                max_bridges_per_unit=4,
                seed=seed,
            )
            t0 = time.perf_counter()
            agnn.fit(X_tr, y_tr)
            agnn_tr.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            p_agnn = agnn.predict(X_te)
            agnn_inf.append((time.perf_counter() - t1) * 1000.0)
            agnn_accs.append(accuracy_score(y_te, p_agnn))
            agnn_f1s.append(f1_score(y_te, p_agnn, average="macro"))

            if HAS_XGB:
                xgb = XGBClassifier(
                    n_estimators=100,
                    max_depth=4,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=seed,
                    n_jobs=1,
                    eval_metric="logloss",
                )
                t0 = time.perf_counter()
                xgb.fit(X_tr, y_tr)
                xgb_tr.append(time.perf_counter() - t0)
                t1 = time.perf_counter()
                p_xgb = xgb.predict(X_te)
                xgb_inf.append((time.perf_counter() - t1) * 1000.0)
                xgb_accs.append(accuracy_score(y_te, p_xgb))
                xgb_f1s.append(f1_score(y_te, p_xgb, average="macro"))
                xgb_bytes.append(serialized_model_bytes(xgb, "xgb"))

            if HAS_CAT:
                bst = CatBoostClassifier(
                    iterations=150,
                    depth=4,
                    learning_rate=0.1,
                    random_seed=seed,
                    thread_count=1,
                    verbose=0,
                )
                kind = "cat"
            else:
                bst = HistGradientBoostingClassifier(
                    max_iter=150,
                    max_depth=4,
                    learning_rate=0.1,
                    random_state=seed,
                )
                kind = "hgb"

            t0 = time.perf_counter()
            bst.fit(X_tr, y_tr)
            bst_tr.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            p_bst = np.asarray(bst.predict(X_te)).ravel()
            bst_inf.append((time.perf_counter() - t1) * 1000.0)
            bst_accs.append(accuracy_score(y_te, p_bst))
            bst_f1s.append(f1_score(y_te, p_bst, average="macro"))
            bst_bytes.append(serialized_model_bytes(bst, kind))

        log(f"\n--- {ds_name} ---")
        ma, sa, loa, hia = ci95(agnn_accs)
        mf, sf, _, _ = ci95(agnn_f1s)
        log(
            f"OptimalCrossTowerAGNN | Acc={ma:.4f}±{sa:.4f} [{loa:.4f},{hia:.4f}] | "
            f"F1={mf:.4f}±{sf:.4f} | Train={np.mean(agnn_tr):.2f}s | Infer={np.mean(agnn_inf):.3f}ms"
        )

        if HAS_XGB:
            ma, sa, loa, hia = ci95(xgb_accs)
            mf, sf, _, _ = ci95(xgb_f1s)
            wtl, p = wilcoxon_wtl(agnn_accs, xgb_accs)
            log(
                f"XGBoost (100 trees)   | Acc={ma:.4f}±{sa:.4f} [{loa:.4f},{hia:.4f}] | "
                f"F1={mf:.4f}±{sf:.4f} | Size={np.mean(xgb_bytes):.0f}B | "
                f"Train={np.mean(xgb_tr):.2f}s | Infer={np.mean(xgb_inf):.3f}ms | WTL={wtl} | p={p:.4f}"
            )

        ma, sa, loa, hia = ci95(bst_accs)
        mf, sf, _, _ = ci95(bst_f1s)
        wtl, p = wilcoxon_wtl(agnn_accs, bst_accs)
        log(
            f"{bst_label:<21} | Acc={ma:.4f}±{sa:.4f} [{loa:.4f},{hia:.4f}] | "
            f"F1={mf:.4f}±{sf:.4f} | Size={np.mean(bst_bytes):.0f}B | "
            f"Train={np.mean(bst_tr):.2f}s | Infer={np.mean(bst_inf):.3f}ms | WTL={wtl} | p={p:.4f}"
        )

    with open("gbdt_comparison_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines))
    print("\n[OK] Saved gbdt_comparison_report.txt")


if __name__ == "__main__":
    main() 