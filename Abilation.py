import time
import warnings
import numpy as np
from scipy.stats import wilcoxon
from scipy.optimize import minimize, linprog
from sklearn.datasets import load_iris, load_breast_cancer, load_wine, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

# Import the reference model and Two Spirals generator from AGNN.py
from AGNN import OptimalCrossTowerAGNN, make_two_spirals

warnings.filterwarnings("ignore")


# ==============================================================================
# 1. STATISTICAL & FULL TINYML MEMORY FOOTPRINT UTILITIES
# ==============================================================================
def ci95(arr):
    arr = np.asarray(arr, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    half = 1.96 * std / np.sqrt(max(1, len(arr)))
    return mean, std, mean - half, mean + half


def paired_wilcoxon_exact(ours, other):
    ours = np.asarray(ours, dtype=float)
    other = np.asarray(other, dtype=float)
    diff = ours - other
    w = int(np.sum(diff > 1e-12))
    t = int(np.sum(np.abs(diff) <= 1e-12))
    l = int(np.sum(diff < -1e-12))
    if np.all(np.abs(diff) <= 1e-12):
        return f"{w}/{t}/{l}", 1.0000
    try:
        _, p = wilcoxon(ours, other, zero_method="wilcox", alternative="two-sided")
        return f"{w}/{t}/{l}", float(p)
    except Exception:
        return f"{w}/{t}/{l}", 1.0000


def _extract_unit_input_indices(u):
    for key in ("axes", "inputs", "in_idx", "cols", "features", "idx", "indices"):
        if key in u and u[key] is not None:
            return list(u[key])
    for w_key in ("w", "weights"):
        if w_key in u and u[w_key] is not None:
            arr = np.asarray(u[w_key])
            return list(range(arr.shape[0] if arr.ndim >= 1 else 0))
    return []


def compute_full_tinyml_footprint(model):
    """
    Full 4-component memory audit:
      1. Weight storage (internal links, bridges, output weights W_out)
      2. Bias & Dome parameters (b_u, b_out, centers c_u, widths sigma_u)
      3. Connection indices (uint16 src/dst pairs for sparse routing)
      4. Topology metadata (CSR pointers, unit types, active feature axis mask)
    Plus exact MACs/sample and peak SRAM estimates.
    """
    n_internal_links = 0
    n_bridge_links = 0
    n_dome_units = 0
    n_deep_units = 0
    n_dome_scalar_params = 0
    n_biases = int(getattr(model, "output_dim", 1))
    macs = 0

    units = getattr(model, "units", []) or []
    for u in units:
        u_type = u.get("type", "deep_axis")
        in_indices = _extract_unit_input_indices(u)

        if u_type == "local_dome":
            n_dome_units += 1
            sub_dim = len(in_indices) if len(in_indices) > 0 else len(u.get("center", []))
            n_internal_links += sub_dim
            n_dome_scalar_params += (sub_dim + 1)
            macs += 2 * sub_dim

            b_mask = u.get("bridge_mask")
            if b_mask is not None:
                b_cnt = int(np.sum(np.asarray(b_mask) > 0.5))
                n_bridge_links += b_cnt
                macs += b_cnt
        else:
            n_deep_units += 1
            mask = u.get("mask")
            if mask is not None:
                in_cnt = int(np.sum(np.asarray(mask) > 0.5))
            else:
                in_cnt = len(in_indices)
            n_internal_links += in_cnt
            n_biases += 1
            macs += in_cnt

    w_out_mask = getattr(model, "W_out_mask", None)
    if w_out_mask is not None:
        n_out_links = int(np.sum(np.asarray(w_out_mask) > 0.5))
    elif hasattr(model, "W_out") and model.W_out is not None:
        n_out_links = int(np.sum(np.abs(np.asarray(model.W_out)) > 1e-12))
    else:
        n_out_links = 0
    macs += n_out_links

    total_active_links = n_internal_links + n_bridge_links + n_out_links
    total_units = len(units)
    active_axes = getattr(model, "active_axes", [])
    d_active = len(active_axes) if active_axes is not None else 0
    out_dim = int(getattr(model, "output_dim", 1))

    # 1. Weights
    w_f64 = total_active_links * 8
    w_f32 = total_active_links * 4
    w_i8 = total_active_links * 1

    # 2. Biases + Dome centers/widths
    b_count = n_biases + n_dome_scalar_params
    b_f64 = b_count * 8
    b_f32 = b_count * 4
    b_i8 = b_count * 2

    # 3. Connection indices (uint16 (src, dst) pairs = 4 bytes per link)
    idx_bytes = total_active_links * 4

    # 4. Topology metadata (CSR row pointers + unit type flags + active axis indices)
    meta_bytes = (total_units + out_dim + 1) * 2 + total_units * 1 + d_active * 2

    # Peak SRAM during inference
    sram_f32 = (d_active + total_units + out_dim) * 4
    sram_i8 = (d_active + total_units + out_dim) * 1 + out_dim * 4

    return {
        "units": total_units,
        "dome_units": n_dome_units,
        "deep_units": n_deep_units,
        "bridges": n_bridge_links,
        "active_links": total_active_links,
        "macs": macs,
        "weights_f64": w_f64,
        "biases_f64": b_f64,
        "weights_f32": w_f32,
        "biases_f32": b_f32,
        "weights_i8": w_i8,
        "biases_i16": b_i8,
        "indices_u16": idx_bytes,
        "metadata_b": meta_bytes,
        "total_f64": w_f64 + b_f64 + idx_bytes + meta_bytes,
        "total_f32": w_f32 + b_f32 + idx_bytes + meta_bytes,
        "total_i8": w_i8 + b_i8 + idx_bytes + meta_bytes,
        "sram_f32": sram_f32,
        "sram_i8": sram_i8,
    }


# ==============================================================================
# 2. INSTRUMENTED MODEL FOR SELECTION TIME & OPTIMIZER / RESIDUAL ABLATIONS
# ==============================================================================
class InstrumentedAGNN(OptimalCrossTowerAGNN):
    """
    Wraps OptimalCrossTowerAGNN to measure cardinality selection time (select_time_ms)
    and evaluate alternative configurations:
      - growth_policy: 'regional' | 'local' | 'random'
      - residual_mode: 'prob_gap' | 'margin' | 'cross_entropy'
      - search_mode:   'hybrid_golden' | 'nelder_mead' | 'lp_simplex' | 'omp'
    """
    def __init__(self, *args, growth_policy="regional", residual_mode="prob_gap",
                 search_mode="hybrid_golden", **kwargs):
        super().__init__(*args, **kwargs)
        self.growth_policy = growth_policy
        self.residual_mode = residual_mode
        self.search_mode = search_mode
        self.select_time_sec = 0.0

    def _compute_residuals(self, probs, y):
        n = len(y)
        p_true = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
        if self.residual_mode == "prob_gap":
            return 1.0 - p_true
        elif self.residual_mode == "margin":
            probs_other = probs.copy()
            probs_other[np.arange(n), y] = -1.0
            p_max_other = np.max(probs_other, axis=1)
            return 0.5 * (1.0 + p_max_other - p_true)
        elif self.residual_mode == "cross_entropy":
            ce = -np.log(p_true)
            return ce / (1.0 + ce)
        return 1.0 - p_true

    def _select_subset_cardinality(self, H_local, r_local, y_local, dom_class):
        t0 = time.perf_counter()
        M = H_local.shape[1]
        if M <= 2:
            self.select_time_sec += (time.perf_counter() - t0)
            return np.arange(M)

        r_c = r_local - np.mean(r_local)
        r_norm = np.linalg.norm(r_c) + 1e-8
        scores = np.zeros(M)
        for j in range(M):
            h_j = H_local[:, j]
            h_c = h_j - np.mean(h_j)
            corr = abs(np.dot(h_c, r_c)) / (np.linalg.norm(h_c) * r_norm + 1e-8)
            scores[j] = corr * (0.25 + np.std(h_j))
        order = np.argsort(-scores)
        target = (y_local == dom_class).astype(float)
        t_var = np.var(target) + 1e-8

        def eval_k(k):
            k_int = int(np.clip(round(k), 2, M))
            cols = order[:k_int]
            X_sub = H_local[:, cols]
            pos = target > 0.5
            if np.sum(pos) == 0 or np.sum(~pos) == 0:
                return 1.0 + self.sparsity_penalty * (k_int / M)
            w = np.mean(X_sub[pos], axis=0) - np.mean(X_sub[~pos], axis=0)
            w_n = np.linalg.norm(w) + 1e-8
            w = w / w_n
            b = -0.5 * np.dot(w, np.mean(X_sub[pos], axis=0) + np.mean(X_sub[~pos], axis=0))
            act = np.maximum(0.0, X_sub @ w + b)
            if np.max(act) > 1e-8:
                act = act / np.max(act)
            mse = np.mean((act - target) ** 2) / t_var
            return float(mse + self.sparsity_penalty * (k_int / M))

        if self.search_mode == "hybrid_golden":
            if M <= 20:
                ks = np.arange(2, M + 1)
                vals = [eval_k(k) for k in ks]
                best_k = int(ks[int(np.argmin(vals))])
            else:
                inv_phi = (np.sqrt(5.0) - 1.0) / 2.0
                a, b = 2, M
                x1 = int(round(b - inv_phi * (b - a)))
                x2 = int(round(a + inv_phi * (b - a)))
                f1, f2 = eval_k(x1), eval_k(x2)
                while (b - a) > 2:
                    if f1 <= f2:
                        b = x2
                        x2, f2 = x1, f1
                        x1 = int(round(b - inv_phi * (b - a)))
                        f1 = eval_k(x1)
                    else:
                        a = x1
                        x1, f1 = x2, f2
                        x2 = int(round(a + inv_phi * (b - a)))
                        f2 = eval_k(x2)
                cand_ks = list(range(a, b + 1))
                best_k = min(cand_ks, key=eval_k)
            chosen = order[:best_k]

        elif self.search_mode == "nelder_mead":
            res = minimize(
                lambda x: eval_k(x[0]),
                x0=[max(2.0, 0.35 * M)],
                method="Nelder-Mead",
                options={"maxiter": 18, "xatol": 0.5},
            )
            best_k = int(np.clip(round(float(res.x[0])), 2, M))
            chosen = order[:best_k]

        elif self.search_mode == "lp_simplex":
            n_s = H_local.shape[0]
            c_vec = np.concatenate([np.ones(2 * M), np.full(2 * n_s, 1.0 / max(1, n_s))])
            A_eq = np.hstack([H_local, -H_local, np.eye(n_s), -np.eye(n_s)])
            res = linprog(
                c_vec,
                A_eq=A_eq,
                b_eq=target - np.mean(target),
                bounds=(0, None),
                method="highs",
            )
            if res.success:
                w_lp = np.abs(res.x[:M] - res.x[M:2 * M])
                k_lp = int(np.clip(np.sum(w_lp > 1e-3), 2, M))
                chosen = np.argsort(-w_lp)[:k_lp]
            else:
                chosen = order[:min(4, M)]

        elif self.search_mode == "omp":
            selected = []
            res_vec = target - np.mean(target)
            max_omp = min(M, max(4, int(0.4 * M)))
            best_j, best_cols = float("inf"), order[:2]
            for _ in range(max_omp):
                rem = [j for j in range(M) if j not in selected]
                if not rem:
                    break
                corrs = [
                    abs(np.dot(H_local[:, j], res_vec)) / (np.linalg.norm(H_local[:, j]) + 1e-8)
                    for j in rem
                ]
                nxt = rem[int(np.argmax(corrs))]
                selected.append(nxt)
                if len(selected) >= 2:
                    X_s = H_local[:, selected]
                    coef, _, _, _ = np.linalg.lstsq(X_s, target - np.mean(target), rcond=None)
                    res_vec = (target - np.mean(target)) - X_s @ coef
                    cur_j = eval_k(len(selected))
                    if cur_j < best_j:
                        best_j = cur_j
                        best_cols = np.array(selected, dtype=int)
            chosen = best_cols

        self.select_time_sec += (time.perf_counter() - t0)
        return chosen


# ==============================================================================
# 3. 15-SPLIT BENCHMARK RUNNER
# ==============================================================================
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


def eval_variant_15_splits(X, y, max_axes, **model_kwargs):
    accs, f1s, links, units, bridges = [], [], [], [], []
    train_s, infer_ms, select_ms = [], [], []
    footprints = []

    n_classes = len(np.unique(y))
    for seed in range(15):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed
        )
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

        model = InstrumentedAGNN(
            output_dim=n_classes,
            max_axes=max_axes,
            max_units=45,
            learning_rate=0.04,
            sparsity_penalty=0.025,
            max_bridges_per_unit=4,
            seed=seed,
            **model_kwargs,
        )
        model.raw_input_dim = X.shape[1]

        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        t_train = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = model.predict(X_te)
        t_inf = (time.perf_counter() - t1) * 1000.0

        fp = compute_full_tinyml_footprint(model)
        accs.append(accuracy_score(y_te, preds))
        f1s.append(f1_score(y_te, preds, average="macro"))
        links.append(fp["active_links"])
        units.append(fp["units"])
        bridges.append(fp["bridges"])
        train_s.append(t_train)
        infer_ms.append(t_inf)
        select_ms.append(model.select_time_sec * 1000.0)
        footprints.append(fp)

    return {
        "accs": np.array(accs),
        "f1s": np.array(f1s),
        "links": np.array(links),
        "units": np.array(units),
        "bridges": np.array(bridges),
        "train_s": np.array(train_s),
        "infer_ms": np.array(infer_ms),
        "select_ms": np.array(select_ms),
        "footprints": footprints,
    }


def main():
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    datasets = load_all_datasets()

    log("=" * 96)
    log("1. FULL TINYML MEMORY AUDIT (WEIGHTS + BIASES/DOME + INDICES + METADATA) & MACs")
    log("=" * 96)
    header = (
        f"{'Dataset':<20} | {'Links':>5} | {'MACs':>5} | {'W(f64)':>6} | {'B+D(f64)':>8} | "
        f"{'Idx(u16)':>8} | {'Meta':>5} | {'Tot(f64)':>8} | {'Tot(f32)':>8} | {'Tot(int8)':>9} | {'SRAM(i8)':>8}"
    )
    log(header)
    log("-" * len(header))

    base_results = {}
    for name, (X, y, m_axes) in datasets.items():
        res = eval_variant_15_splits(X, y, max_axes=m_axes)
        base_results[name] = res
        fps = res["footprints"]
        avg = lambda k: np.mean([d[k] for d in fps])
        log(
            f"{name:<20} | {avg('active_links'):>5.1f} | {avg('macs'):>5.1f} | "
            f"{avg('weights_f64'):>6.0f} | {avg('biases_f64'):>8.0f} | "
            f"{avg('indices_u16'):>8.0f} | {avg('metadata_b'):>5.0f} | "
            f"{avg('total_f64'):>8.0f} | {avg('total_f32'):>8.0f} | "
            f"{avg('total_i8'):>9.0f} | {avg('sram_i8'):>8.0f}"
        )

    log("\n" + "=" * 96)
    log("2. 95% CONFIDENCE INTERVALS (CI_95) FOR MAIN BENCHMARKS (15 SPLITS)")
    log("=" * 96)
    for name, res in base_results.items():
        m_a, s_a, lo_a, hi_a = ci95(res["accs"])
        m_f, s_f, lo_f, hi_f = ci95(res["f1s"])
        log(
            f"{name:<20} | Acc = {m_a:.4f} ± {s_a:.4f} [{lo_a:.4f}, {hi_a:.4f}] | "
            f"F1 = {m_f:.4f} ± {s_f:.4f} [{lo_f:.4f}, {hi_f:.4f}]"
        )

    log("\n" + "=" * 96)
    log("3. GROWTH POLICY & RESIDUAL SIGNAL ABLATIONS (WITH SELECT_MS, W/T/L, AND P-VALUES)")
    log("=" * 96)
    X_sp, y_sp, _ = datasets["Two Spirals (32D)"]
    X_dg, y_dg, _ = datasets["UCI Digits (64D)"]

    ablation_specs = [
        ("Growth Policy", "Regional Residual (Ours)", dict(growth_policy="regional", residual_mode="prob_gap")),
        ("Growth Policy", "Classic Local Growth",     dict(growth_policy="local",    residual_mode="prob_gap")),
        ("Growth Policy", "Random Candidate Growth",  dict(growth_policy="random",   residual_mode="prob_gap")),
        ("Residual Signal", "Probability Gap (1-p)",  dict(growth_policy="regional", residual_mode="prob_gap")),
        ("Residual Signal", "Classification Margin",  dict(growth_policy="regional", residual_mode="margin")),
        ("Residual Signal", "Cross-Entropy (-log p)", dict(growth_policy="regional", residual_mode="cross_entropy")),
    ]

    ref_sp, ref_dg = None, None
    for axis, label, kw in ablation_specs:
        r_sp = eval_variant_15_splits(X_sp, y_sp, max_axes=20, **kw)
        r_dg = eval_variant_15_splits(X_dg, y_dg, max_axes=56, **kw)
        if ref_sp is None:
            ref_sp, ref_dg = r_sp, r_dg
            wtl_sp, p_sp = "---", "---"
            wtl_dg, p_dg = "---", "---"
        else:
            wtl_sp, p_sp_v = paired_wilcoxon_exact(ref_sp["accs"], r_sp["accs"])
            wtl_dg, p_dg_v = paired_wilcoxon_exact(ref_dg["accs"], r_dg["accs"])
            p_sp = f"{p_sp_v:.4f}"
            p_dg = f"{p_dg_v:.4f}"

        log(
            f"{axis:<15} | {label:<24} | "
            f"SpAcc={np.mean(r_sp['accs']):.4f}±{np.std(r_sp['accs'], ddof=1):.4f} | "
            f"SpF1={np.mean(r_sp['f1s']):.4f}±{np.std(r_sp['f1s'], ddof=1):.4f} | "
            f"L/U={np.mean(r_sp['links']):.1f}/{np.mean(r_sp['units']):.1f} | "
            f"Sel={np.mean(r_sp['select_ms']):.2f}ms | "
            f"DgAcc={np.mean(r_dg['accs']):.4f}±{np.std(r_dg['accs'], ddof=1):.4f} | "
            f"WTL_Sp={wtl_sp} (p={p_sp}) | WTL_Dg={wtl_dg} (p={p_dg})"
        )

    log("\n" + "=" * 96)
    log("4. CARDINALITY OPTIMIZER COMPARISON (UNITS, LINKS, SELECT MS, W/T/L, P-VALUES)")
    log("=" * 96)
    opt_specs = [
        ("Hybrid Golden Search (Ours)", "hybrid_golden"),
        ("Nelder-Mead Simplex",         "nelder_mead"),
        ("LP Simplex (L1 Pursuit)",     "lp_simplex"),
        ("Orthogonal Matching Pursuit", "omp"),
    ]
    for ds_name, X_d, y_d, m_ax in [
        ("Two Spirals (32D)", X_sp, y_sp, 20),
        ("UCI Digits (64D)",  X_dg, y_dg, 48),
    ]:
        ref_opt = None
        for opt_label, s_mode in opt_specs:
            r_opt = eval_variant_15_splits(X_d, y_d, max_axes=m_ax, search_mode=s_mode)
            if ref_opt is None:
                ref_opt = r_opt
                wtl_o, p_o = "---", "---"
            else:
                wtl_o, p_ov = paired_wilcoxon_exact(ref_opt["accs"], r_opt["accs"])
                p_o = f"{p_ov:.4f}"
            log(
                f"{ds_name:<18} | {opt_label:<28} | "
                f"Acc={np.mean(r_opt['accs']):.4f}±{np.std(r_opt['accs'], ddof=1):.4f} | "
                f"F1={np.mean(r_opt['f1s']):.4f}±{np.std(r_opt['f1s'], ddof=1):.4f} | "
                f"Links={np.mean(r_opt['links']):.1f} | Units={np.mean(r_opt['units']):.1f} | "
                f"Sel={np.mean(r_opt['select_ms']):.2f}ms | WTL={wtl_o} (p={p_o})"
            )

    with open("missing_metrics_full_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n[OK] Report saved to missing_metrics_full_report.txt")


if __name__ == "__main__":
    main()
    