import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from AGNN import OptimalCrossTowerAGNN, make_two_spirals

N_SPLITS = 15
BUDGETS = [0, 5, 10, 15, 20, 30, 45]


class CheckpointAGNN(OptimalCrossTowerAGNN):
    """Обучается один раз до max(budgets) и снимает метрики на каждом бюджете."""

    def fit_with_checkpoints(self, X, y, budgets, epochs_per_stage=95, patience=8):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=self.seed)
        tr_idx, val_idx = next(sss.split(X, y))
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        self.active_axes = self.active_axes if hasattr(self, "active_axes") else None
        from AGNN import detect_informative_axes, cross_entropy
        self.active_axes = detect_informative_axes(X_tr, y_tr, max_axes=self.max_axes)
        X_tr_sub = X_tr[:, self.active_axes]
        X_val_sub = X_val[:, self.active_axes]
        y_tr_oh = np.eye(self.output_dim)[y_tr]
        y_val_oh = np.eye(self.output_dim)[y_val]

        self._init_graph(len(self.active_axes))
        for _ in range(epochs_per_stage):
            self.train_epoch(X_tr_sub, y_tr_oh)

        probs_val = self.forward_sub(X_val_sub)
        best_acc = np.mean(np.argmax(probs_val, axis=1) == y_val)
        best_loss = cross_entropy(y_val_oh, probs_val)
        best_state = self.save_state()

        snapshots = {0: self.save_state()}
        tabu_actions = set()
        stall = 0
        max_b = max(budgets)

        while len(self.units) < max_b:
            if best_acc >= 0.990 or stall >= patience:
                break
            global_pool = self.build_global_candidates(X_tr_sub, y_tr, tabu_actions)
            if not global_pool:
                break

            best_cand = global_pool[0]
            checkpoint = self.save_state()
            new_unit_idx = len(self.units)

            self.apply_growth(
                X_tr_sub, y_tr, best_cand["action"], best_cand["seed_id"],
                best_cand["local_idx"], best_cand["local_gaps"], best_cand["sub_axes"]
            )
            self.lr = self.base_lr
            for _ in range(epochs_per_stage):
                self.train_epoch(X_tr_sub, y_tr_oh, frozen_before_idx=new_unit_idx)

            self.prune_weak_connections(X_tr_sub, rel_threshold=0.16)
            self.lr = self.base_lr * 0.3
            for _ in range(epochs_per_stage // 3):
                self.train_epoch(X_tr_sub, y_tr_oh, frozen_before_idx=0)

            probs_val = self.forward_sub(X_val_sub)
            acc = np.mean(np.argmax(probs_val, axis=1) == y_val)
            loss = cross_entropy(y_val_oh, probs_val)

            if (acc > best_acc + 0.002) or (loss < best_loss - 0.004 and acc >= best_acc - 0.003):
                best_acc = max(best_acc, acc)
                best_loss = min(best_loss, loss)
                best_state = self.save_state()
                stall = 0
                u_cnt = len(self.units)
                if u_cnt in budgets:
                    snapshots[u_cnt] = self.save_state()
            else:
                self.restore_state(checkpoint)
                tabu_actions.add(best_cand["action_key"])
                stall += 1

        # Заполняем оставшиеся бюджеты последним лучшим состоянием (после остановки роста)
        last_valid = best_state
        for b in sorted(budgets):
            if b in snapshots:
                last_valid = snapshots[b]
            else:
                snapshots[b] = last_valid

        # Применяем финальную оптимизацию мостов и прунинг для каждого снимка
        evaluated = {}
        for b in sorted(budgets):
            self.restore_state(snapshots[b])
            self.optimize_inter_tower_bridges(X_tr_sub, y_tr_oh, X_val_sub, y_val, y_val_oh)
            self.prune_weak_connections(X_tr_sub, rel_threshold=0.16)
            self.prune_redundant_outputs(X_tr_sub, X_val_sub, y_val, y_val_oh, loss_tol=0.002)
            evaluated[b] = self.save_state()
        return evaluated


def run_fast_tradeoff(n_splits=N_SPLITS, budgets=BUDGETS):
    datasets = {
        "Two Spirals (32D)": (*make_two_spirals(seed=42), 20, 0.04),
        "UCI Digits (16 axes)": (load_digits().data, load_digits().target, 16, 0.05),
    }

    for ds_name, (X, y, max_ax, lr) in datasets.items():
        t_ds = time.perf_counter()
        out_dim = len(np.unique(y))
        sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=42)
        res = {b: {"acc": [], "f1": [], "units": [], "links": [], "bytes": []} for b in budgets}

        for seed, (tr, te) in enumerate(sss.split(X, y)):
            sc = StandardScaler()
            X_tr, X_te = sc.fit_transform(X[tr]), sc.transform(X[te])
            y_tr, y_te = y[tr], y[te]

            model = CheckpointAGNN(
                output_dim=out_dim, max_axes=max_ax, max_units=max(budgets),
                learning_rate=lr, max_bridges_per_unit=4, seed=seed
            )
            snaps = model.fit_with_checkpoints(X_tr, y_tr, budgets)

            for b in budgets:
                model.restore_state(snaps[b])
                preds = model.predict(X_te)
                st = model.get_topology_stats()
                res[b]["acc"].append(accuracy_score(y_te, preds))
                res[b]["f1"].append(f1_score(y_te, preds, average="macro"))
                res[b]["units"].append(st["units"])
                res[b]["links"].append(st["active_links"])
                res[b]["bytes"].append(st["model_bytes"])

        print(f"\n=== Compression-Accuracy Tradeoff: {ds_name} (done in {time.perf_counter()-t_ds:.1f}s) ===")
        print(f"{'Budget':<8}{'Units':<8}{'Links':<10}{'Bytes':<10}{'Accuracy':<18}{'Macro-F1':<10}")
        for b in budgets:
            r = res[b]
            print(
                f"{b:<8d}{np.mean(r['units']):<8.1f}{np.mean(r['links']):<10.1f}"
                f"{np.mean(r['bytes']):<10.0f}{np.mean(r['acc']):.4f}±{np.std(r['acc']):.4f}  "
                f"{np.mean(r['f1']):<10.4f}"
            )


if __name__ == "__main__":
    run_fast_tradeoff()