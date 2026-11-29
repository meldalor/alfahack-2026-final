"""Схема валидации и обучение моделей (LightGBM, CatBoost, XGBoost) с ограничением по времени."""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from ag_features import time_periods
from ag_metrics import fold_scores, oof_score, score
from ag_utils import log, log_exc


@dataclass
class FoldPlan:
    folds: list
    mode: str  # "cv": тест = среднее моделей фолдов; "refit": модель заново на всех данных (время)
    oof_mask: np.ndarray
    time_col: str | None = None
    desc: str = ""
    row_weight: np.ndarray | None = None  # веса строк train (похожесть на тест) — только в финальных моделях


def subset_plan(plan: FoldPlan, rows) -> FoldPlan:
    """Keep original time boundaries when evaluating a subsample of a large task."""
    rows = np.asarray(rows, dtype=int)
    folds = [(np.flatnonzero(np.isin(rows, tr)), np.flatnonzero(np.isin(rows, va)))
             for tr, va in plan.folds]
    if any(not len(tr) or not len(va) for tr, va in folds):
        raise ValueError("Subsample left an empty validation fold")
    return FoldPlan(folds=folds, mode=plan.mode, oof_mask=plan.oof_mask[rows],
                    time_col=plan.time_col, desc=plan.desc + " (subset, same boundaries)",
                    row_weight=None if plan.row_weight is None else plan.row_weight[rows])


def make_plan(X: pd.DataFrame, y: np.ndarray, task_type: str, time_col=None, n_folds=5, seed=42) -> FoldPlan:
    n = len(X)
    if time_col is not None:
        per = time_periods(X[time_col])
        uniq = np.sort(per.dropna().unique())
        folds = []
        max_time_folds = 3 if n <= 50_000 else 2
        for p in uniq[::-1]:
            tr = np.where(per.values < p)[0]
            va = np.where(per.values == p)[0]
            if len(tr) < 0.25 * n or len(va) < 50:
                continue
            folds.append((tr, va))
            if len(folds) == max_time_folds:
                break
        if folds:
            mask = np.zeros(n, bool)
            for _, va in folds:
                mask[va] = True
            desc = f"по времени ({time_col}): валидация на последних периодах " + ", ".join(
                f"{len(va)} строк" for _, va in folds)
            return FoldPlan(folds=folds, mode="refit", oof_mask=mask, time_col=time_col, desc=desc)
        log("временной сплит найден, но периодов мало — используем обычную кросс-валидацию")
    if n > 400_000:
        n_folds = 3
    if task_type != "regression":
        counts = np.bincount(y)
        min_cls = int(counts[counts > 0].min()) if (counts > 0).any() else 0
        if min_cls >= 2:
            k = int(min(n_folds, min_cls))
            splitter = StratifiedKFold(k, shuffle=True, random_state=seed)
            folds = list(splitter.split(np.zeros(n), y))
        else:
            folds = list(KFold(min(n_folds, max(2, n)), shuffle=True, random_state=seed).split(np.zeros(n)))
    else:
        folds = list(KFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(n)))
    return FoldPlan(folds=folds, mode="cv", oof_mask=np.ones(n, bool), desc=f"{len(folds)}-fold CV")


# ---------------------------------------------------------------- цели и параметры


def lgb_objective(task_type, metric, n_classes, variant=None):
    if task_type == "binary":
        return {"objective": "binary", "metric": {"roc_auc": "auc", "average_precision": "average_precision"}.get(metric, "binary_logloss")}
    if task_type == "multiclass":
        return {"objective": "multiclass", "num_class": n_classes, "metric": "multi_logloss"}
    eval_m = "l1" if metric in ("mae", "medae", "smape") else ("mape" if metric == "mape" else "rmse")
    if variant == "huber":
        return {"objective": "huber", "metric": eval_m}
    if variant == "fair":
        return {"objective": "fair", "metric": eval_m}
    if variant == "l2":
        return {"objective": "regression", "metric": eval_m}
    if metric in ("mae", "medae", "smape"):
        return {"objective": "l1", "metric": "l1"}
    if metric == "mape":
        return {"objective": "mape", "metric": "mape"}
    return {"objective": "regression", "metric": "rmse"}


DEFAULT_LGB = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_bin": 255,
    "verbose": -1,
}


@dataclass
class ModelConfig:
    """Конфигурация эксперимента: что меняется относительно базовой модели."""

    lgb_params: dict = field(default_factory=dict)
    objective_variant: str | None = None  # None | huber | fair
    huber_alpha: float | None = None
    target_transform: str = "none"  # none | log1p
    class_weight_power: float = 0.0
    recency_weight: float = 0.0
    drop: list = field(default_factory=list)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class FitResult:
    name: str
    oof: np.ndarray
    test: np.ndarray | None
    score: float
    fold_scores: list
    iters: list
    importance: pd.Series | None
    seconds: float
    config: dict = field(default_factory=dict)


def transform_target(y, how):
    if how == "log1p":
        return np.log1p(np.clip(y, 0, None))
    return y


def inverse_target(p, how):
    if how == "log1p":
        return np.expm1(p)
    return p


def sample_weights(y, task_type, cfg: ModelConfig, time_values=None, row_weight=None, mape_weights: bool = False):
    w = np.ones(len(y), dtype=float)
    if row_weight is not None and len(row_weight) == len(y):
        w *= np.asarray(row_weight, dtype=float)
    if mape_weights and task_type == "regression":
        yy = np.abs(np.asarray(y, dtype=float))
        nz = np.isfinite(yy) & (yy > 1e-12)
        if nz.any():
            q05 = float(np.quantile(yy[nz], 0.05))
            denom = np.maximum(yy, max(q05, 1e-6))
            mw = np.where(nz, 1.0 / denom, 0.0)
            med = float(np.median(mw[nz]))
            if med > 0 and np.isfinite(med):
                mw = np.where(nz, np.clip(mw / med, 0.1, 20.0), 0.05)
                w *= mw
    if task_type != "regression" and cfg.class_weight_power:
        cnt = np.bincount(y).astype(float)
        cw = (cnt.max() / np.maximum(cnt, 1)) ** cfg.class_weight_power
        w *= cw[y]
    if time_values is not None and cfg.recency_weight:
        t = np.asarray(time_values, dtype=float)
        span = np.nanmax(t) - np.nanmin(t)
        if span > 0:
            rel = (t - np.nanmin(t)) / span
            w *= np.exp(cfg.recency_weight * np.nan_to_num(rel))
    return w


def _as_proba(p, task_type):
    if task_type == "binary":
        p = np.asarray(p).reshape(-1)
        return np.column_stack([1 - p, p])
    return p


class _TimeGuard:
    def __init__(self, seconds):
        self.deadline = time.time() + max(5.0, seconds)
        self.cut = False  # обучение какого-то фолда прервано по времени: модель недоучена

    def expired(self):
        return time.time() > self.deadline

    def stop_training(self) -> bool:
        """Для колбэков обучения: время вышло — обучение прерывается, модель помечается недоученной."""
        if self.expired():
            self.cut = True
            return True
        return False


# ---------------------------------------------------------------- LightGBM


def _sanitize_tree_frames(X: pd.DataFrame, Xt: pd.DataFrame | None):
    """Ensure no raw object/string columns remain for LightGBM/XGBoost (cast to shared Categorical)."""
    bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])
           and not isinstance(X[c].dtype, pd.CategoricalDtype)]
    if not bad:
        return X, Xt
    X = X.copy()
    Xt = Xt.copy() if Xt is not None else None
    for c in bad:
        sa = X[c].astype("string")
        sb = Xt[c].astype("string") if Xt is not None else None
        both = pd.concat([sa, sb], ignore_index=True) if sb is not None else sa
        cats = pd.CategoricalDtype(categories=list(both.dropna().unique()))
        X[c] = pd.Categorical(sa.astype(object), dtype=cats)
        if Xt is not None:
            Xt[c] = pd.Categorical(sb.astype(object), dtype=cats)
    return X, Xt


def _rmse_raw_log1p(preds, data):
    """RMSE на исходной шкале для LightGBM, обученной на log1p(таргета)."""
    err = inverse_target(preds, "log1p") - inverse_target(data.get_label(), "log1p")
    return "rmse_raw", float(np.sqrt(np.average(err ** 2, weights=data.get_weight()))), False


def fit_lgb(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float,
            lr: float | None = None, rounds: int = 5000, es: int = 100, seed: int = 0, predict_test: bool = True,
            name: str = "lgb", offset_col: str | None = None) -> FitResult:
    """offset_col (регрессия): модель учит поправку к значению этой колонки (например, прошлому таргету объекта);
    где значения нет — к медиане таргета."""
    import lightgbm as lgb

    t0 = time.time()
    guard = _TimeGuard(time_limit)
    n_classes = len(spec.classes) if spec.task_type != "regression" else 1
    params = dict(DEFAULT_LGB)
    params.update(lgb_objective(spec.task_type, spec.metric, n_classes, cfg.objective_variant))
    params.update(cfg.lgb_params or {})
    if lr:
        params["learning_rate"] = lr
    params.update({"num_threads": n_jobs, "seed": seed, "verbose": -1})
    cols = [c for c in X.columns if c not in set(cfg.drop)]
    X, Xt = _sanitize_tree_frames(X[cols], Xt[cols] if Xt is not None else None)
    yt = transform_target(y, cfg.target_transform) if spec.task_type == "regression" else y
    if cfg.objective_variant == "huber" and "alpha" not in (cfg.lgb_params or {}):
        # порог Huber — в шкале, в которой учится модель (после log1p он другой)
        params["alpha"] = cfg.huber_alpha or float(np.std(yt) * 0.5)
    tvals = X[plan.time_col].values if plan.time_col and plan.time_col in X.columns else None
    use_mw = (spec.task_type == "regression" and spec.metric == "mape" and cfg.objective_variant in ("huber", "fair"))
    w = sample_weights(y, spec.task_type, cfg, tvals, plan.row_weight, mape_weights=use_mw)
    feval = None
    if spec.task_type == "regression" and cfg.target_transform == "log1p" and spec.metric in ("rmse", "mse", "r2"):
        # модель учится на log1p, а метрика задачи — на исходной шкале: останавливаемся по ней, а не по RMSE
        # логарифмов (WiDS: поправка к прошлому значению 34.34 -> 34.18, без поправки 34.87 -> 34.81)
        params["metric"] = "None"
        feval = _rmse_raw_log1p

    def stopper(env):
        if guard.stop_training():
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)

    use_offset = offset_col is not None and spec.task_type == "regression" and offset_col in X.columns
    raw_off = raw_off_t = None
    if use_offset:
        raw_off = transform_target(X[offset_col].astype(float).values, cfg.target_transform)
        raw_off_t = transform_target(Xt[offset_col].astype(float).values, cfg.target_transform) if Xt is not None else None

    def offset(values, fill):
        return np.where(np.isfinite(values), values, fill) if use_offset else None

    shape = (len(X), n_classes) if spec.task_type != "regression" else (len(X),)
    oof = np.full(shape, np.nan)
    test = []
    iters, imps = [], []
    for k, (tr, va) in enumerate(plan.folds):
        fill = float(np.median(yt[tr])) if use_offset else None
        off = offset(raw_off, fill) if use_offset else None
        dtr = lgb.Dataset(X.iloc[tr], yt[tr], weight=w[tr], free_raw_data=True,
                          init_score=off[tr] if use_offset else None)
        dva = lgb.Dataset(X.iloc[va], yt[va], weight=w[va], reference=dtr,
                          init_score=off[va] if use_offset else None)
        m = lgb.train(params, dtr, rounds, valid_sets=[dva], feval=feval,
                      callbacks=[lgb.early_stopping(es, verbose=False), stopper])
        bi = m.best_iteration or m.current_iteration()
        iters.append(bi)
        p = m.predict(X.iloc[va], num_iteration=bi) + (off[va] if use_offset else 0.0)
        oof[va] = _as_proba(p, spec.task_type) if spec.task_type != "regression" else inverse_target(p, cfg.target_transform)
        imps.append(pd.Series(m.feature_importance("gain"), index=cols))
        if predict_test and plan.mode == "cv" and Xt is not None:
            pt = m.predict(Xt, num_iteration=bi) + (offset(raw_off_t, fill) if use_offset else 0.0)
            pt = _as_proba(pt, spec.task_type) if spec.task_type != "regression" else inverse_target(pt, cfg.target_transform)
            test.append(pt)
        if guard.expired() and k < len(plan.folds) - 1:
            log(f"{name}: время вышло на фолде {k + 1}/{len(plan.folds)}")
            break
    if predict_test and plan.mode == "refit" and Xt is not None:
        if len(iters) == len(plan.folds) or name in ("base", "lgb_main"):
            n_round = refit_rounds(iters, plan, len(X))
            guard.deadline = max(guard.deadline, time.time() + max(45.0, 0.45 * time_limit))
            fill = float(np.median(yt)) if use_offset else None
            m = lgb.train(params, lgb.Dataset(X, yt, weight=w, init_score=offset(raw_off, fill) if use_offset else None),
                          n_round, callbacks=[stopper])
            if m.current_iteration() >= max(1, int(0.5 * n_round)):
                pt = m.predict(Xt) + (offset(raw_off_t, fill) if use_offset else 0.0)
                test = _as_proba(pt, spec.task_type) if spec.task_type != "regression" else inverse_target(pt, cfg.target_transform)
            else:
                test = None
        else:
            test = None
    return _finish(name, oof, test, plan, spec, y, iters, imps, t0, cfg, cut=guard.cut)


def refit_rounds(best_iters, plan: FoldPlan, n_total: int) -> int:
    """Итерации модели, дообучаемой на всех периодах: медиана по фолдам, умноженная на рост выборки.
    На слабосигнальных задачах (медиана <= 5) не раздуваем число деревьев искусственным минимумом 20."""
    if isinstance(best_iters, (list, tuple, np.ndarray)):
        vals = [int(v) for v in best_iters if v is not None and v > 0]
        med = float(np.median(vals)) if vals else 20.0
    else:
        med = float(best_iters or 20)
    growth = n_total / max(1, len(plan.folds[0][0]))
    base = med if med <= 5 else max(med, 20.0)
    return max(1, int(round(base * float(np.clip(growth, 1.1, 1.8)))))


def _finish(name, oof, test_parts, plan, spec, y, iters, imps, t0, cfg, cut: bool = False):
    done = ~np.isnan(oof).reshape(len(oof), -1).any(1)
    mask = plan.oof_mask & done
    s = oof_score(spec.metric, spec.task_type, y, oof, plan=plan, mask=mask) if mask.any() else float("nan")
    fs = fold_scores(spec.metric, spec.task_type, y, oof, [f for f in plan.folds if done[f[1]].all()])
    imp = sum(imps) / len(imps) if imps else None
    if isinstance(test_parts, list):
        test = sum(test_parts) / len(test_parts) if test_parts else None
    else:
        test = test_parts
    config = cfg.to_dict() if cfg else {}
    if cut:
        config["time_cut"] = True
    return FitResult(name=name, oof=oof, test=test, score=s, fold_scores=fs, iters=iters, importance=imp,
                     seconds=time.time() - t0, config=config)


# ---------------------------------------------------------------- CatBoost


def fit_cat(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, cat_cols, n_jobs: int, time_limit: float,
            lr: float = 0.06, depth: int = 6, rounds: int = 4000, es: int = 150, seed: int = 0,
            name: str = "cat", abort_if_slow: bool = True, loss_override: str | None = None,
            l2_leaf_reg: float | None = None) -> FitResult | None:
    from catboost import CatBoostClassifier, CatBoostRegressor, Pool

    t0 = time.time()
    guard = _TimeGuard(time_limit)
    n_classes = len(spec.classes) if spec.task_type != "regression" else 1
    cols = [c for c in X.columns if c not in set(cfg.drop)]
    cat_set = set(cat_cols)
    cats = [c for c in cols if c in cat_set or isinstance(X[c].dtype, pd.CategoricalDtype)
            or not pd.api.types.is_numeric_dtype(X[c])]

    def conv(df):
        df = df[cols].copy()
        for c in cats:
            df[c] = df[c].astype("string").fillna("__nan__").astype(str)
        return df

    Xc, Xtc = conv(X), (conv(Xt) if Xt is not None else None)
    yt = transform_target(y, cfg.target_transform) if spec.task_type == "regression" else y
    tvals = X[plan.time_col].values if plan.time_col and plan.time_col in X.columns else None
    use_mw = (spec.task_type == "regression" and spec.metric == "mape" and loss_override in ("MAE", "Huber"))
    w = sample_weights(y, spec.task_type, cfg, tvals, plan.row_weight, mape_weights=use_mw)
    if spec.task_type == "regression":
        eval_m = {"mae": "MAE", "medae": "MAE", "smape": "MAE", "mape": "MAPE"}.get(spec.metric, "RMSE")
        loss = loss_override or eval_m
        if loss == "Huber":
            delta = float(np.std(yt) * 0.5)
            if not np.isfinite(delta) or delta <= 1e-4:
                delta = 1.0
            loss = f"Huber:delta={delta:.4f}"
        model_cls, extra = CatBoostRegressor, {"loss_function": loss, "eval_metric": eval_m}
    elif spec.task_type == "binary":
        ev = {"roc_auc": "AUC", "average_precision": "PRAUC"}.get(spec.metric, "Logloss")
        model_cls, extra = CatBoostClassifier, {"loss_function": "Logloss", "eval_metric": ev}
    else:
        model_cls, extra = CatBoostClassifier, {"loss_function": "MultiClass", "eval_metric": "MultiClass"}
    if l2_leaf_reg is not None:
        extra["l2_leaf_reg"] = float(l2_leaf_reg)

    n_parts = len(plan.folds) + (1 if plan.mode == "refit" else 0)
    fold0 = {"deadline": None, "cut": False}

    class Stopper:
        def after_iteration(self, info):
            if fold0["deadline"] is not None and time.time() > fold0["deadline"]:
                fold0["cut"] = True
                return False
            return not guard.stop_training()

    def make(iters, use_es):
        p = dict(iterations=iters, learning_rate=lr, depth=depth, random_seed=seed, thread_count=n_jobs,
                 verbose=False, allow_writing_files=False, **extra)
        if len(cols) > 100 and spec.task_type != "multiclass":
            p["rsm"] = 0.75
        if len(cols) > 200 or (spec.task_type == "multiclass" and n_classes >= 6):
            p["border_count"] = 128
        if use_es:
            p.update(od_type="Iter", od_wait=es, use_best_model=True)
        return model_cls(**p)

    shape = (len(X), n_classes) if spec.task_type != "regression" else (len(X),)
    oof = np.full(shape, np.nan)
    test = []
    iters, imps = [], []

    def pred(m, df):
        if spec.task_type == "regression":
            return inverse_target(m.predict(df), cfg.target_transform)
        return m.predict_proba(df)

    for k, (tr, va) in enumerate(plan.folds):
        # первый фолд должен уложиться в свою долю времени, иначе модель целиком не успеет
        fold0["deadline"] = time.time() + 1.3 * time_limit / n_parts if (abort_if_slow and k == 0) else None
        m = make(rounds, True)
        m.fit(Pool(Xc.iloc[tr], yt[tr], cat_features=cats, weight=w[tr]),
              eval_set=Pool(Xc.iloc[va], yt[va], cat_features=cats, weight=w[va]), callbacks=[Stopper()])
        if fold0["cut"]:
            log(f"{name}: первый фолд не уложился в {1.3 * time_limit / n_parts:.0f}s — модель пропущена")
            return None
        bi = int(m.get_best_iteration() or m.tree_count_)
        iters.append(bi)
        oof[va] = pred(m, Xc.iloc[va])
        imps.append(pd.Series(m.get_feature_importance(), index=cols))
        if plan.mode == "cv" and Xtc is not None:
            test.append(pred(m, Xtc))
        if abort_if_slow and k == 0 and _too_slow(t0, plan, time_limit, name):
            return None
        if guard.expired():
            log(f"{name}: время вышло на фолде {k + 1}/{len(plan.folds)}")
            if k < len(plan.folds) - 1:
                return _finish(name, oof, None, plan, spec, y, iters, imps, t0, cfg, cut=guard.cut)
    if plan.mode == "refit" and Xtc is not None:
        m = make(refit_rounds(iters, plan, len(X)), False)
        m.fit(Pool(Xc, yt, cat_features=cats, weight=w))
        test = pred(m, Xtc)
    return _finish(name, oof, test, plan, spec, y, iters, imps, t0, cfg, cut=guard.cut)


# ---------------------------------------------------------------- XGBoost


def fit_xgb(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float,
            lr: float = 0.05, depth: int = 7, rounds: int = 5000, es: int = 150, seed: int = 0,
            name: str = "xgb", abort_if_slow: bool = True, objective_override: str | None = None) -> FitResult | None:
    import xgboost as xgb

    t0 = time.time()
    guard = _TimeGuard(time_limit)
    n_classes = len(spec.classes) if spec.task_type != "regression" else 1
    cols = [c for c in X.columns if c not in set(cfg.drop)]
    X, Xt = _sanitize_tree_frames(X[cols], Xt[cols] if Xt is not None else None)
    yt = transform_target(y, cfg.target_transform) if spec.task_type == "regression" else y
    tvals = X[plan.time_col].values if plan.time_col and plan.time_col in X.columns else None
    use_mw = (spec.task_type == "regression" and spec.metric == "mape")
    w = sample_weights(y, spec.task_type, cfg, tvals, plan.row_weight, mape_weights=use_mw)
    wide = len(cols) > 100
    mc_many = spec.task_type == "multiclass" and n_classes >= 10
    params = {"tree_method": "hist", "eta": lr, "max_depth": min(depth, 5) if mc_many else depth, "subsample": 0.8,
              "colsample_bytree": 0.5 if mc_many else (0.55 if wide else 0.7), "min_child_weight": 5 if wide else 3,
              "lambda": 3.0 if wide else 1.0, "nthread": n_jobs, "seed": seed, "max_cat_to_onehot": 1,
              "max_bin": 128 if mc_many else 256}
    if spec.task_type == "regression":
        eval_m = "mae" if spec.metric in ("mae", "medae", "smape") else "rmse"
        if objective_override == "pseudohuber":
            slope = float(np.std(yt) * 0.5)
            if not np.isfinite(slope) or slope <= 1e-6:
                slope = 1.0
            params.update(objective="reg:pseudohubererror", eval_metric=eval_m, huber_slope=slope)
        elif objective_override == "l2":
            params.update(objective="reg:squarederror", eval_metric=eval_m)
        elif spec.metric in ("mae", "medae", "smape"):
            params.update(objective="reg:absoluteerror", eval_metric="mae")
        else:
            params.update(objective="reg:squarederror", eval_metric="rmse")
    elif spec.task_type == "binary":
        ev = {"roc_auc": "auc", "average_precision": "aucpr"}.get(spec.metric, "logloss")
        params.update(objective="binary:logistic", eval_metric=ev)
    else:
        params.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")

    n_parts = len(plan.folds) + (1 if plan.mode == "refit" else 0)
    fold0 = {"deadline": None, "cut": False}

    class Stopper(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            if fold0["deadline"] is not None and time.time() > fold0["deadline"]:
                fold0["cut"] = True
                return True
            return guard.stop_training()

    def dm(df, lab=None, wt=None):
        return xgb.DMatrix(df, label=lab, weight=wt, enable_categorical=True, nthread=n_jobs)

    def pred(b, d, it):
        p = b.predict(d, iteration_range=(0, it))
        if spec.task_type == "regression":
            return inverse_target(p, cfg.target_transform)
        return _as_proba(p, spec.task_type)

    shape = (len(X), n_classes) if spec.task_type != "regression" else (len(X),)
    oof = np.full(shape, np.nan)
    test = []
    dtest = dm(Xt) if Xt is not None else None
    iters, imps = [], []
    for k, (tr, va) in enumerate(plan.folds):
        fold0["deadline"] = time.time() + 1.3 * time_limit / n_parts if (abort_if_slow and k == 0) else None
        p_fold = dict(params)
        if spec.task_type == "binary":
            p_fold["base_score"] = float(np.clip(np.average(yt[tr], weights=w[tr]), 1e-4, 1.0 - 1e-4))
        elif spec.task_type == "regression" and (objective_override == "pseudohuber" or spec.metric in ("mae", "medae", "smape")):
            p_fold["base_score"] = float(np.median(yt[tr]))
        dtr, dva = dm(X.iloc[tr], yt[tr], w[tr]), dm(X.iloc[va], yt[va], w[va])
        b = xgb.train(p_fold, dtr, rounds, evals=[(dva, "valid")], early_stopping_rounds=es, verbose_eval=False,
                      callbacks=[Stopper()])
        if fold0["cut"]:
            log(f"{name}: первый фолд не уложился в {1.3 * time_limit / n_parts:.0f}s — модель пропущена")
            return None
        bi = int(getattr(b, "best_iteration", b.num_boosted_rounds() - 1)) + 1
        iters.append(bi)
        oof[va] = pred(b, dva, bi)
        sc = b.get_score(importance_type="gain")
        imps.append(pd.Series({c: sc.get(c, 0.0) for c in cols}))
        if plan.mode == "cv" and dtest is not None:
            test.append(pred(b, dtest, bi))
        if abort_if_slow and k == 0 and _too_slow(t0, plan, time_limit, name):
            return None
        if guard.expired():
            log(f"{name}: время вышло на фолде {k + 1}/{len(plan.folds)}")
            if k < len(plan.folds) - 1:
                return _finish(name, oof, None, plan, spec, y, iters, imps, t0, cfg, cut=guard.cut)
    if plan.mode == "refit" and dtest is not None:
        n_round = refit_rounds(iters, plan, len(X))
        p_refit = dict(params)
        if spec.task_type == "binary":
            p_refit["base_score"] = float(np.clip(np.average(yt, weights=w), 1e-4, 1.0 - 1e-4))
        elif spec.task_type == "regression" and (objective_override == "pseudohuber" or spec.metric in ("mae", "medae", "smape")):
            p_refit["base_score"] = float(np.median(yt))
        b = xgb.train(p_refit, dm(X, yt, w), n_round)
        test = pred(b, dtest, n_round)
    return _finish(name, oof, test, plan, spec, y, iters, imps, t0, cfg, cut=guard.cut)


# ---------------------------------------------------------------- ExtraTrees


def _matrix_pair(X: pd.DataFrame, Xt: pd.DataFrame | None):
    """Таблицы (X, Xt) -> float32 для sklearn с единым словарём кодирования категорий строго по X."""
    a_cols, b_cols = [], []
    for c in X.columns:
        sa = X[c]
        sb = Xt[c] if Xt is not None else None
        if isinstance(sa.dtype, pd.CategoricalDtype):
            a_cols.append(sa.cat.codes.to_numpy(np.float32))
            if sb is not None:
                b_cols.append(sb.cat.codes.to_numpy(np.float32))
        elif pd.api.types.is_numeric_dtype(sa):
            a_cols.append(sa.to_numpy(np.float32, na_value=np.nan))
            if sb is not None:
                b_cols.append(pd.to_numeric(sb, errors="coerce").to_numpy(np.float32, na_value=np.nan))
        else:
            codes, uniques = pd.factorize(sa.astype("string"), sort=False)
            a_cols.append(codes.astype(np.float32))
            if sb is not None:
                umap = {v: i for i, v in enumerate(uniques)}
                b_cols.append(sb.astype("string").map(umap).fillna(-1.0).to_numpy(np.float32))
    A = np.column_stack(a_cols) if a_cols else np.zeros((len(X), 1), np.float32)
    A = np.where(np.isfinite(A), A, -1e9).astype(np.float32)
    if Xt is None:
        return A, None
    B = np.column_stack(b_cols) if b_cols else np.zeros((len(Xt), 1), np.float32)
    B = np.where(np.isfinite(B), B, -1e9).astype(np.float32)
    return A, B


def fit_et(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float, seed: int = 0,
           name: str = "et", n_estimators: int = 200, top_cols: list | None = None,
           max_cols: int | None = None) -> FitResult | None:
    """ExtraTrees: другая индуктивная предвзятость, чем у бустинга, — полезна в смеси (на UNSW-NB15 под долями
    классов теста одна почти не хуже LightGBM, а четвертью в смеси даёт +0.005 macro-F1)."""
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    t0 = time.time()
    cols = [c for c in X.columns if c not in set(cfg.drop)]
    if top_cols and max_cols and len(cols) > max_cols:
        chosen = [c for c in top_cols if c in cols][:max_cols]
        if len(chosen) >= 15:
            cols = chosen
    A, B = _matrix_pair(X[cols], Xt[cols] if Xt is not None else None)
    n = len(A)
    n_classes = len(spec.classes) if spec.task_type != "regression" else 1
    yt = transform_target(y, cfg.target_transform) if spec.task_type == "regression" else y
    tvals = X[plan.time_col].values if plan.time_col and plan.time_col in X.columns else None
    use_mw = (spec.task_type == "regression" and spec.metric == "mape")
    w = sample_weights(y, spec.task_type, cfg, tvals, plan.row_weight, mape_weights=use_mw)
    n_est_eff = min(n_estimators, 120) if n > 150_000 else n_estimators
    params = dict(n_estimators=n_est_eff, min_samples_leaf=3 if n < 150_000 else 15, max_features=0.5,
                  n_jobs=n_jobs, random_state=seed)

    def make(n_fit: int):
        p = dict(params)
        if n_fit > 150_000:
            p.update(bootstrap=True, max_samples=150_000)  # память и время: деревья на подвыборках
        return ExtraTreesRegressor(**p) if spec.task_type == "regression" else ExtraTreesClassifier(**p)

    def pred(m, a):
        if spec.task_type == "regression":
            return inverse_target(m.predict(a), cfg.target_transform)
        p = np.zeros((len(a), n_classes))
        p[:, m.classes_.astype(int)] = m.predict_proba(a)
        return p

    shape = (n, n_classes) if spec.task_type != "regression" else (n,)
    oof = np.full(shape, np.nan)
    test, imps = [], []
    for k, (tr, va) in enumerate(plan.folds):
        m = make(len(tr)).fit(A[tr], yt[tr], sample_weight=w[tr])
        oof[va] = pred(m, A[va])
        imps.append(pd.Series(m.feature_importances_, index=cols))
        if plan.mode == "cv" and B is not None:
            test.append(pred(m, B))
        del m
        if k == 0 and _too_slow(t0, plan, time_limit, name):
            return None
    if plan.mode == "refit" and B is not None:
        test = pred(make(n).fit(A, yt, sample_weight=w), B)
    return _finish(name, oof, test, plan, spec, y, [n_estimators] * len(plan.folds), imps, t0, cfg)


# ---------------------------------------------------------------- Linear (Ridge / Huber / LogReg)


def fit_linear(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float,
               kind: str = "ridge", seed: int = 0, name: str | None = None,
               top_cols: list | None = None, max_cols: int = 90) -> FitResult | None:
    """Линейная/аддитивная модель (RidgeCV / LassoCV / HuberRegressor / LogisticRegression):
    быстрое и сильное дополнение к деревьям на гладких зависимостях и в ансамбле."""
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import HuberRegressor, LassoCV, LogisticRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    t0 = time.time()
    name = name or kind
    cols = [c for c in X.columns if c not in set(cfg.drop)]
    if plan.time_col is not None and spec.task_type == "regression":
        # Исключаем монотонные координаты времени: линейная модель иначе экстраполирует тренд на будущие периоды
        non_mono = [c for c in cols if c != plan.time_col and not str(c).endswith(("__ord", "__year"))]
        if len(non_mono) >= 5:
            cols = non_mono
    if top_cols and len(cols) > max_cols:
        chosen = _select_neural_cols(X, cols, top_cols, max_cols)
        if len(chosen) >= 10:
            cols = chosen
    if not cols:
        return None
    n = len(X)
    if kind in ("huber", "lasso") and n > 100_000:
        return None  # плотный L-BFGS / coordinate descent на >100k строк медленный
    cat_cols = [c for c in cols if isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == object or str(X[c].dtype) == "string"]
    num_cols = [c for c in cols if c not in cat_cols]
    X_in = X[cols].copy()
    Xt_in = Xt[cols].copy() if Xt is not None else None
    for c in cat_cols:
        X_in[c] = X_in[c].astype("string").fillna("__missing__").astype(str)
        if Xt_in is not None:
            Xt_in[c] = Xt_in[c].astype("string").fillna("__missing__").astype(str)
    for c in num_cols:
        X_in[c] = pd.to_numeric(X_in[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if Xt_in is not None:
            Xt_in[c] = pd.to_numeric(Xt_in[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    n_classes = len(spec.classes) if spec.task_type != "regression" else 1
    yt = transform_target(y, cfg.target_transform) if spec.task_type == "regression" else y
    tvals = X[plan.time_col].values if plan.time_col and plan.time_col in X.columns else None
    use_mw = (spec.task_type == "regression" and spec.metric == "mape")
    w = sample_weights(y, spec.task_type, cfg, tvals, plan.row_weight, mape_weights=use_mw)
    dense = kind in ("huber", "lasso")
    y_lo = float(np.nanmin(y)) if spec.task_type == "regression" else None
    y_hi = float(np.nanmax(y)) if spec.task_type == "regression" else None

    def build_model():
        transformers = []
        if num_cols:
            transformers.append(("num", make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(with_mean=dense),
            ), num_cols))
        if cat_cols:
            transformers.append(("cat", OneHotEncoder(
                handle_unknown="ignore", min_frequency=10, max_categories=60, sparse_output=not dense,
            ), cat_cols))
        pre = ColumnTransformer(transformers, sparse_threshold=0.0 if dense else 0.3)
        if spec.task_type == "regression":
            if kind == "huber":
                reg = HuberRegressor(alpha=10.0, epsilon=1.2, max_iter=500, tol=1e-3)
            elif kind == "lasso":
                reg = LassoCV(cv=3, n_alphas=25, max_iter=500, tol=1e-3, random_state=seed, n_jobs=min(n_jobs, 4))
            else:
                reg = RidgeCV(alphas=np.logspace(-1, 4, 11))
            return make_pipeline(pre, TransformedTargetRegressor(regressor=reg, transformer=StandardScaler()))
        clf = LogisticRegression(C=0.1, max_iter=120, tol=1e-3, solver="lbfgs")
        return make_pipeline(pre, clf)

    def fit_one(df_tr, y_tr, w_tr):
        m = build_model()
        step_name = m.steps[-1][0]
        try:
            m.fit(df_tr, y_tr, **{f"{step_name}__sample_weight": w_tr})
        except TypeError:
            m.fit(df_tr, y_tr)
        return m

    def pred(m, df):
        if spec.task_type == "regression":
            p = inverse_target(m.predict(df), cfg.target_transform)
            return np.clip(p, y_lo, y_hi)
        p = np.zeros((len(df), n_classes))
        clf = m.steps[-1][1]
        p[:, clf.classes_.astype(int)] = m.predict_proba(df)
        return p

    shape = (n, n_classes) if spec.task_type != "regression" else (n,)
    oof = np.full(shape, np.nan)
    test = []
    for k, (tr, va) in enumerate(plan.folds):
        m = fit_one(X_in.iloc[tr], yt[tr], w[tr])
        oof[va] = pred(m, X_in.iloc[va])
        if plan.mode == "cv" and Xt_in is not None:
            test.append(pred(m, Xt_in))
        if k == 0 and _too_slow(t0, plan, time_limit, name):
            return None
    if plan.mode == "refit" and Xt_in is not None:
        m = fit_one(X_in, yt, w)
        test = pred(m, Xt_in)
    return _finish(name, oof, test, plan, spec, y, [1] * len(plan.folds), [], t0, cfg)


# ---------------------------------------------------------------- HistGradientBoosting & Tabular MLP


def fit_hgb(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float,
            lr: float = 0.05, max_leaf_nodes: int = 31, max_iter: int = 450, seed: int = 0,
            name: str = "hgb", top_cols: list | None = None, max_cols: int = 160) -> FitResult | None:
    """HistGradientBoosting (sklearn): быстрый независимый бустинг на CPU, нативная поддержка категорий и L1.
    Обучается чанками через warm_start с ранней остановкой и строгим контролем time_limit (без двойного refit)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from ag_metrics import better

    t0 = time.time()
    guard = _TimeGuard(time_limit)
    cols = [c for c in X.columns if c not in set(cfg.drop)]
    if top_cols and len(cols) > max_cols:
        chosen = [c for c in top_cols if c in cols][:max_cols]
        if len(chosen) >= 15:
            cols = chosen
    if not cols:
        return None
    X_in = X[cols].copy()
    Xt_in = Xt[cols].copy() if Xt is not None else None
    cat_mask = []
    for c in cols:
        if isinstance(X_in[c].dtype, pd.CategoricalDtype):
            if X_in[c].cat.categories.size > 255:
                X_in[c] = X_in[c].cat.codes.astype("float32")
                if Xt_in is not None:
                    Xt_in[c] = Xt_in[c].cat.codes.astype("float32")
                cat_mask.append(False)
            else:
                cat_mask.append(True)
        elif pd.api.types.is_numeric_dtype(X_in[c]):
            cat_mask.append(False)
        else:
            codes, uniques = pd.factorize(X_in[c].astype("string"), sort=False)
            X_in[c] = codes.astype("float32")
            if Xt_in is not None:
                umap = {v: i for i, v in enumerate(uniques)}
                Xt_in[c] = Xt_in[c].astype("string").map(umap).fillna(-1.0).astype("float32")
            cat_mask.append(False)
    n = len(X_in)
    n_classes = len(spec.classes) if spec.task_type != "regression" else 1
    if n > 100_000:
        max_iter = min(max_iter, 300)
    if spec.task_type == "multiclass" and n_classes >= 6:
        max_iter = min(max_iter, 150 if (n_classes >= 10 and n > 30_000) else 200)
        lr = max(lr, 0.08)
    yt = transform_target(y, cfg.target_transform) if spec.task_type == "regression" else y
    tvals = X[plan.time_col].values if plan.time_col and plan.time_col in X.columns else None
    use_mw = (spec.task_type == "regression" and spec.metric == "mape")
    w = sample_weights(y, spec.task_type, cfg, tvals, plan.row_weight, mape_weights=use_mw)
    cats_arg = cat_mask if any(cat_mask) else None
    n_parts = len(plan.folds) + (1 if plan.mode == "refit" else 0)

    def make(iters, warm: bool = True):
        common = dict(learning_rate=lr, max_leaf_nodes=max_leaf_nodes, max_iter=iters,
                      min_samples_leaf=30 if n < 100_000 else 80, l2_regularization=1.0,
                      categorical_features=cats_arg, early_stopping=False, warm_start=warm, random_state=seed)
        if spec.task_type == "regression":
            loss = "absolute_error" if spec.metric in ("mae", "medae", "smape") else "squared_error"
            return HistGradientBoostingRegressor(loss=loss, **common)
        return HistGradientBoostingClassifier(**common)

    def pred(m, df):
        if spec.task_type == "regression":
            return inverse_target(m.predict(df), cfg.target_transform)
        p = np.zeros((len(df), n_classes))
        p[:, m.classes_.astype(int)] = m.predict_proba(df)
        return p

    chunk = 20 if (spec.task_type == "multiclass" and n_classes >= 6) else 30
    shape = (n, n_classes) if spec.task_type != "regression" else (n,)
    oof = np.full(shape, np.nan)
    test, iters = [], []
    try:
        from threadpoolctl import threadpool_limits
        _omp_ctx = lambda: threadpool_limits(limits=max(1, min(8, n_jobs)))  # noqa: E731
    except Exception:
        from contextlib import nullcontext
        _omp_ctx = nullcontext
    with _omp_ctx():
        for k, (tr, va) in enumerate(plan.folds):
            if spec.task_type != "regression" and len(np.unique(yt[tr])) < 2:
                return None
            fold0_lim = t0 + 1.3 * time_limit / n_parts if k == 0 else None
            m = make(min(chunk, max_iter), warm=True)
            best_it, best_sc, best_p, best_tp = 0, None, None, None
            no_imp = 0
            cur_it = 0
            while cur_it < max_iter:
                cur_it = min(max_iter, cur_it + chunk)
                m.max_iter = cur_it
                m.fit(X_in.iloc[tr], yt[tr], sample_weight=w[tr])
                cand = pred(m, X_in.iloc[va])
                sc = score(spec.metric, spec.task_type, y[va], cand)
                if best_sc is None or better(sc, best_sc, spec.metric):
                    best_sc, best_it, best_p = sc, cur_it, cand
                    if plan.mode == "cv" and Xt_in is not None:
                        best_tp = pred(m, Xt_in)
                    no_imp = 0
                else:
                    no_imp += 1
                if no_imp >= 3:
                    break
                if fold0_lim is not None and time.time() > fold0_lim:
                    log(f"{name}: первый фолд не уложился в {1.3 * time_limit / n_parts:.0f}s — модель пропущена")
                    return None
                if guard.stop_training():
                    break
            iters.append(max(best_it, chunk))
            oof[va] = best_p if best_p is not None else pred(m, X_in.iloc[va])
            if plan.mode == "cv" and Xt_in is not None:
                test.append(best_tp if best_tp is not None else pred(m, Xt_in))
            if k == 0 and _too_slow(t0, plan, time_limit, name):
                return None
            if guard.expired() and k < len(plan.folds) - 1:
                log(f"{name}: время вышло на фолде {k + 1}/{len(plan.folds)}")
                return _finish(name, oof, None, plan, spec, y, iters, [], t0, cfg, cut=guard.cut)
        if plan.mode == "refit" and Xt_in is not None:
            n_round = min(max_iter, refit_rounds(iters, plan, len(X)))
            m = make(n_round, warm=False)
            m.fit(X_in, yt, sample_weight=w)
            test = pred(m, Xt_in)
    return _finish(name, oof, test, plan, spec, y, iters, [], t0, cfg, cut=guard.cut)


class _NumpyTabularResNet:
    """Компактная табличная нейросеть SwiGLU-ResNet + Wide&Deep Skip + RealMLP Feature-Scale на чистом
    NumPy/OpenBLAS с поддержкой L1, SmoothL1 (Huber), MSE, BCEWithLogits и CrossEntropy, LayerNorm, SiLU,
    Dropout, AdamW, bias-corrected EMA и Top-K SWA усреднения весов."""

    def __init__(self, d_in: int, d_out: int, loss_kind: str = "l1", hidden: int = 128,
                 h2: int = 64, dropout: float | None = None, lr: float = 2.5e-3, wd: float | None = None,
                 huber_delta: float = 0.35, ema_decay: float = 0.985, topk_avg: int = 3,
                 rank_lambda: float = 0.0, seed: int = 0):
        self.loss_kind = loss_kind
        self.d_out = d_out
        self.dropout = float(dropout if dropout is not None else (0.14 if d_in >= 30 else 0.10))
        self.lr = float(lr)
        self.wd = float(wd if wd is not None else (1.5e-2 if d_in >= 30 else 1.0e-2))
        self.delta = float(huber_delta)
        self.ema_decay = float(ema_decay)
        self.topk_avg = int(topk_avg)
        self.rank_lambda = float(rank_lambda)
        self.rng = np.random.default_rng(seed)

        def _lin(a, b, sc: float = 1.0):
            lim = sc / np.sqrt(max(a, 1))
            return self.rng.uniform(-lim, lim, size=(a, b)).astype(np.float32)

        self.p = {
            "s_in": np.ones(d_in, np.float32),
            "W1": _lin(d_in, hidden), "b1": np.zeros(hidden, np.float32),
            "g1": np.ones(hidden, np.float32), "be1": np.zeros(hidden, np.float32),
            "Wr": _lin(hidden, hidden), "br": np.zeros(hidden, np.float32),
            "gr": np.ones(hidden, np.float32), "ber": np.zeros(hidden, np.float32),
            "Wv": _lin(hidden, hidden), "bv": np.zeros(hidden, np.float32),
            "W2": _lin(hidden, h2), "b2": np.zeros(h2, np.float32),
            "g2": np.ones(h2, np.float32), "be2": np.zeros(h2, np.float32),
            "W3": _lin(h2, d_out), "b3": np.zeros(d_out, np.float32),
            "Ws": _lin(d_in, d_out, sc=0.25),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step_t = 0
        self.n_iter_ = 0

    @staticmethod
    def _ln_fwd(x, g, be):
        mu = x.mean(axis=1, keepdims=True)
        xc = x - mu
        inv = 1.0 / np.sqrt(np.mean(xc * xc, axis=1, keepdims=True) + 1e-5)
        xh = xc * inv
        return xh * g + be, (xh, inv, g)

    @staticmethod
    def _ln_bwd(dy, cache):
        xh, inv, g = cache
        dg = np.sum(dy * xh, axis=0)
        dbe = np.sum(dy, axis=0)
        dxh = dy * g
        dx = inv * (dxh - np.mean(dxh, axis=1, keepdims=True) - xh * np.mean(dxh * xh, axis=1, keepdims=True))
        return dx, dg, dbe

    @staticmethod
    def _silu_fwd(x):
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
        return x * s, (x, s)

    @staticmethod
    def _silu_bwd(dy, cache):
        x, s = cache
        return dy * (s * (1.0 + x * (1.0 - s)))

    def _forward(self, x_raw: np.ndarray, train: bool = False):
        p = self.p
        x = x_raw * p["s_in"]
        z1 = x @ p["W1"] + p["b1"]
        n1, c_n1 = self._ln_fwd(z1, p["g1"], p["be1"])
        a1, c_a1 = self._silu_fwd(n1)
        if train and self.dropout > 0:
            m1 = (self.rng.random(a1.shape, dtype=np.float32) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
            a1d = a1 * m1
        else:
            m1, a1d = None, a1
        zr = a1d @ p["Wr"] + p["br"]
        nr, c_nr = self._ln_fwd(zr, p["gr"], p["ber"])
        ar_g, c_ar = self._silu_fwd(nr)
        vr = a1d @ p["Wv"] + p["bv"]
        ar = ar_g * vr
        if train and self.dropout > 0:
            mr = (self.rng.random(ar.shape, dtype=np.float32) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
            h1 = a1d + ar * mr
        else:
            mr, h1 = None, a1d + ar
        z2 = h1 @ p["W2"] + p["b2"]
        n2, c_n2 = self._ln_fwd(z2, p["g2"], p["be2"])
        a2, c_a2 = self._silu_fwd(n2)
        if train and self.dropout > 0:
            m2 = (self.rng.random(a2.shape, dtype=np.float32) >= self.dropout * 0.7).astype(np.float32) / (1.0 - self.dropout * 0.7)
            a2d = a2 * m2
        else:
            m2, a2d = None, a2
        out = a2d @ p["W3"] + p["b3"] + x @ p["Ws"]
        if not train:
            return out, None
        return out, (x_raw, x, c_n1, c_a1, m1, a1d, c_nr, c_ar, ar_g, vr, mr, h1, c_n2, c_a2, m2, a2d)

    def _loss_grad(self, out: np.ndarray, y: np.ndarray, sw: np.ndarray):
        w = sw / max(float(sw.sum()), 1e-12)
        if self.loss_kind == "huber":
            diff = out[:, 0] - y
            ad = np.abs(diff)
            loss = float(np.sum(w * np.where(ad <= self.delta, 0.5 * diff * diff / self.delta, ad - 0.5 * self.delta)))
            g = np.where(ad <= self.delta, diff / self.delta, np.sign(diff)) * w
            return loss, g[:, None].astype(np.float32)
        if self.loss_kind == "l1":
            diff = out[:, 0] - y
            loss = float(np.sum(w * np.abs(diff)))
            g = np.sign(diff) * w
            return loss, g[:, None].astype(np.float32)
        if self.loss_kind == "mse":
            diff = out[:, 0] - y
            loss = float(np.sum(w * 0.5 * diff * diff))
            return loss, (diff * w)[:, None].astype(np.float32)
        if self.loss_kind == "bce":
            z = np.clip(out[:, 0], -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.sum(w * (np.logaddexp(0.0, z) - y * z)))
            g = (p - y) * w
            if self.rank_lambda > 0.0:
                pi = np.flatnonzero(y > 0.5)[:64]
                ni = np.flatnonzero(y <= 0.5)[:256]
                if len(pi) >= 1 and len(ni) >= 1:
                    diff = z[pi][:, None] - z[ni][None, :]
                    loss += self.rank_lambda * float(np.mean(np.logaddexp(0.0, -diff)))
                    q = 1.0 / (1.0 + np.exp(np.clip(diff, -20.0, 20.0)))
                    sc = self.rank_lambda / float(len(pi) * len(ni))
                    g = g.copy()
                    g[pi] -= sc * q.sum(axis=1)
                    g[ni] += sc * q.sum(axis=0)
            return loss, g[:, None].astype(np.float32)
        z = out - np.max(out, axis=1, keepdims=True)
        ez = np.exp(np.clip(z, -30.0, 0.0))
        pr = ez / np.sum(ez, axis=1, keepdims=True)
        yi = y.astype(np.int64)
        loss = float(-np.sum(w * np.log(np.clip(pr[np.arange(len(yi)), yi], 1e-12, 1.0))))
        pr[np.arange(len(yi)), yi] -= 1.0
        return loss, (pr * w[:, None]).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray, sw: np.ndarray, max_epochs: int = 55,
            batch_size: int = 256, patience: int = 10, guard: _TimeGuard | None = None,
            n_jobs: int = 4):
        try:
            from threadpoolctl import threadpool_limits
            ctx = threadpool_limits(limits=min(4, max(1, n_jobs)))
        except Exception:
            from contextlib import nullcontext
            ctx = nullcontext()

        n = len(X)
        n_va = max(32, min(int(0.1 * n), 5000))
        if n < 160:
            n_va = max(16, int(0.15 * n))
        if self.loss_kind in ("bce", "ce"):
            yi = y.astype(np.int64)
            va_parts, tr_parts = [], []
            frac_va = n_va / max(float(n), 1.0)
            for cls in np.unique(yi):
                ci = np.flatnonzero(yi == cls)
                self.rng.shuffle(ci)
                kv = max(1, min(len(ci) - 1, int(round(len(ci) * frac_va)))) if len(ci) >= 2 else 0
                va_parts.append(ci[:kv])
                tr_parts.append(ci[kv:])
            va_i = np.concatenate(va_parts) if va_parts else np.array([], dtype=np.int64)
            tr_i = np.concatenate(tr_parts) if tr_parts else np.arange(n, dtype=np.int64)
            if len(va_i) < 8 or len(tr_i) < 16:
                idx = self.rng.permutation(n)
                va_i, tr_i = idx[:n_va], idx[n_va:]
        else:
            idx = self.rng.permutation(n)
            va_i, tr_i = idx[:n_va], idx[n_va:]
        Xtr, ytr, wtr = X[tr_i], y[tr_i], sw[tr_i]
        Xva, yva, wva = X[va_i], y[va_i], sw[va_i]
        best_val = float("inf")
        top_ckpts = []
        ema_p = {k: v.copy() for k, v in self.p.items()} if self.ema_decay > 0 else None
        no_imp = 0

        with ctx:
            for ep in range(max_epochs):
                if guard is not None and guard.stop_training():
                    break
                warm = min(1.0, (ep + 1) / 3.0)
                cos_f = 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * ep / max(max_epochs, 1)))
                lr_ep = self.lr * warm * cos_f
                pos_tr = np.flatnonzero(ytr > 0.5) if (self.loss_kind == "bce" and self.rank_lambda > 0.0) else None
                if pos_tr is not None and 0 < len(pos_tr) < 0.15 * len(Xtr) and len(Xtr) > batch_size:
                    neg_tr = np.flatnonzero(ytr <= 0.5)
                    self.rng.shuffle(pos_tr)
                    self.rng.shuffle(neg_tr)
                    n_b = max(1, (len(neg_tr) + batch_size - 1) // max(1, batch_size - 4))
                    k_pos = max(2, min(16, max(4, len(pos_tr) // n_b)))
                    pos_ptr = 0
                    neg_bs = max(16, batch_size - k_pos)
                    batches = []
                    for s in range(0, len(neg_tr), neg_bs):
                        nb = neg_tr[s:s + neg_bs]
                        if pos_ptr + k_pos <= len(pos_tr):
                            pb = pos_tr[pos_ptr:pos_ptr + k_pos]
                            pos_ptr += k_pos
                        else:
                            pb = self.rng.choice(pos_tr, size=min(k_pos, len(pos_tr)), replace=False)
                        bi = np.concatenate([nb, pb])
                        w_bi = wtr[bi].copy()
                        if len(pos_tr) < n_b * k_pos:
                            w_bi[len(nb):] *= float(len(pos_tr)) / float(max(n_b * len(pb), 1))
                        batches.append((bi, w_bi))
                else:
                    perm = self.rng.permutation(len(Xtr))
                    batches = [(perm[s:s + batch_size], wtr[perm[s:s + batch_size]]) for s in range(0, len(Xtr), batch_size)]
                for bi, w_bi in batches:
                    out, cache = self._forward(Xtr[bi], train=True)
                    _, dout = self._loss_grad(out, ytr[bi], w_bi)
                    x_raw, x, c_n1, c_a1, m1, a1d, c_nr, c_ar, ar_g, vr, mr, h1, c_n2, c_a2, m2, a2d = cache
                    grads = {}
                    grads["W3"] = a2d.T @ dout
                    grads["b3"] = dout.sum(axis=0)
                    da2d = dout @ self.p["W3"].T
                    da2 = da2d * m2 if m2 is not None else da2d
                    dn2 = self._silu_bwd(da2, c_a2)
                    dz2, grads["g2"], grads["be2"] = self._ln_bwd(dn2, c_n2)
                    grads["W2"] = h1.T @ dz2
                    grads["b2"] = dz2.sum(axis=0)
                    dh1 = dz2 @ self.p["W2"].T
                    dar = dh1 * mr if mr is not None else dh1
                    dar_g = dar * vr
                    dvr = dar * ar_g
                    grads["Wv"] = a1d.T @ dvr
                    grads["bv"] = dvr.sum(axis=0)
                    dnr = self._silu_bwd(dar_g, c_ar)
                    dzr, grads["gr"], grads["ber"] = self._ln_bwd(dnr, c_nr)
                    grads["Wr"] = a1d.T @ dzr
                    grads["br"] = dzr.sum(axis=0)
                    da1d = dh1 + dzr @ self.p["Wr"].T + dvr @ self.p["Wv"].T
                    da1 = da1d * m1 if m1 is not None else da1d
                    dn1 = self._silu_bwd(da1, c_a1)
                    dz1, grads["g1"], grads["be1"] = self._ln_bwd(dn1, c_n1)
                    grads["W1"] = x.T @ dz1
                    grads["b1"] = dz1.sum(axis=0)
                    grads["Ws"] = x.T @ dout
                    dx = dz1 @ self.p["W1"].T + dout @ self.p["Ws"].T
                    grads["s_in"] = np.sum(dx * x_raw, axis=0)

                    gnorm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
                    gscale = (5.0 / gnorm) if gnorm > 5.0 else 1.0

                    self.step_t += 1
                    bc1 = 1.0 - 0.9 ** self.step_t
                    bc2 = 1.0 - 0.999 ** self.step_t
                    for k, g in grads.items():
                        if gscale < 1.0:
                            g = g * gscale
                        if k.startswith("W") or k == "s_in":
                            self.p[k] *= (1.0 - lr_ep * self.wd)
                        self.m[k] = 0.9 * self.m[k] + 0.1 * g
                        self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
                        mh = self.m[k] / bc1
                        vh = self.v[k] / bc2
                        self.p[k] -= lr_ep * mh / (np.sqrt(vh) + 1e-8)
                    if ema_p is not None:
                        d_e = min(self.ema_decay, (1.0 + self.step_t) / (10.0 + self.step_t))
                        for k in ema_p:
                            ema_p[k] = d_e * ema_p[k] + (1.0 - d_e) * self.p[k]

                eval_p = ema_p if ema_p is not None else self.p
                orig_p = self.p
                self.p = eval_p
                va_out, _ = self._forward(Xva, train=False)
                self.p = orig_p
                vloss, _ = self._loss_grad(va_out, yva, wva)
                self.n_iter_ = ep + 1
                if np.isfinite(vloss):
                    if self.topk_avg > 1:
                        if len(top_ckpts) < self.topk_avg or vloss < top_ckpts[-1][0]:
                            top_ckpts.append((vloss, {k: v.copy() for k, v in eval_p.items()}))
                            top_ckpts.sort(key=lambda t: t[0])
                            top_ckpts = top_ckpts[:self.topk_avg]
                    if vloss < best_val - 1e-5:
                        best_val = vloss
                        if self.topk_avg <= 1:
                            top_ckpts = [(vloss, {k: v.copy() for k, v in eval_p.items()})]
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break
            if top_ckpts:
                if len(top_ckpts) == 1:
                    self.p = top_ckpts[0][1]
                else:
                    avg_p = {k: sum(c[1][k] for c in top_ckpts) / len(top_ckpts) for k in self.p}
                    self.p = avg_p
                    vo_avg, _ = self._forward(Xva, train=False)
                    vl_avg, _ = self._loss_grad(vo_avg, yva, wva)
                    if not (np.isfinite(vl_avg) and vl_avg <= top_ckpts[0][0]):
                        self.p = top_ckpts[0][1]
        return self

    def predict(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        n = len(X)
        if n <= batch_size:
            out, _ = self._forward(X, train=False)
        else:
            out = np.empty((n, self.d_out), dtype=np.float32)
            for s in range(0, n, batch_size):
                o, _ = self._forward(X[s:s + batch_size], train=False)
                out[s:s + batch_size] = o
        if self.loss_kind in ("huber", "l1", "mse"):
            return out[:, 0].astype(np.float64)
        if self.loss_kind == "bce":
            p1 = 1.0 / (1.0 + np.exp(-np.clip(out[:, 0], -20.0, 20.0)))
            return np.column_stack([1.0 - p1, p1]).astype(np.float64)
        z = out - np.max(out, axis=1, keepdims=True)
        ez = np.exp(np.clip(z, -30.0, 0.0))
        return (ez / np.sum(ez, axis=1, keepdims=True)).astype(np.float64)


def fit_mlp(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float,
            seed: int = 0, name: str = "mlp", top_cols: list | None = None,
            max_cols: int = 80, prep_mode: str = "qt", loss_override: str | None = None) -> FitResult | None:
    """Табличная нейросеть ResNet/MLP (обучается строго с нуля на CPU): гауссизация числовых признаков
    (QuantileTransformer или Dual [Quantile+Standard]) + OHE категорий, bias-corrected EMA + Top-3 SWA,
    нативная поддержка L1 (под MAE/MAPE), Huber, MSE, BCE и CrossEntropy, батч-инференс до 1.2M строк."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

    t0 = time.time()
    guard = _TimeGuard(time_limit)
    cols = [c for c in X.columns if c not in set(cfg.drop)]
    if plan.time_col is not None and spec.task_type == "regression":
        non_mono = [c for c in cols if c != plan.time_col and not str(c).endswith(("__ord", "__year"))]
        if len(non_mono) >= 5:
            cols = non_mono
    if top_cols and len(cols) > max_cols:
        chosen = _select_neural_cols(X, cols, top_cols, max_cols)
        if len(chosen) >= 10:
            cols = chosen
    n = len(X)
    if not cols or n < 100 or n > 1_200_000:
        return None
    cat_cols = [c for c in cols if isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == object or str(X[c].dtype) == "string"]
    num_cols = [c for c in cols if c not in cat_cols]
    X_in = X[cols].copy()
    Xt_in = Xt[cols].copy() if Xt is not None else None
    for c in cat_cols:
        X_in[c] = X_in[c].astype("string").fillna("__missing__").astype(str)
        if Xt_in is not None:
            Xt_in[c] = Xt_in[c].astype("string").fillna("__missing__").astype(str)
    for c in num_cols:
        X_in[c] = pd.to_numeric(X_in[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if Xt_in is not None:
            Xt_in[c] = pd.to_numeric(Xt_in[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    n_classes = len(spec.classes) if spec.task_type != "regression" else 1
    yt = transform_target(y, cfg.target_transform) if spec.task_type == "regression" else y
    tvals = X[plan.time_col].values if plan.time_col and plan.time_col in X.columns else None
    use_mw = (spec.task_type == "regression" and spec.metric == "mape")
    w = sample_weights(y, spec.task_type, cfg, tvals, plan.row_weight, mape_weights=use_mw).astype(np.float32)
    y_lo = float(np.nanmin(y)) if spec.task_type == "regression" else None
    y_hi = float(np.nanmax(y)) if spec.task_type == "regression" else None
    if spec.task_type == "regression":
        loss_kind = loss_override or ("l1" if spec.metric in ("mae", "medae", "smape", "mape") else "mse")
        d_out = 1
    elif spec.task_type == "binary":
        loss_kind, d_out = "bce", 1
    else:
        loss_kind, d_out = "ce", n_classes

    max_fit_rows = 80_000 if n > 120_000 else 120_000

    def _cap_rows(tr_idx, ep_seed: int):
        if len(tr_idx) <= max_fit_rows:
            return tr_idx
        rng_s = np.random.default_rng(ep_seed)
        if spec.task_type != "regression":
            # Stratified subsample preserves rare classes & minority positives on large imbalanced datasets
            yv = yt[tr_idx].astype(int)
            parts = []
            for cls in np.unique(yv):
                ci = tr_idx[yv == cls]
                k_take = max(1, int(round(max_fit_rows * len(ci) / len(tr_idx))))
                parts.append(rng_s.choice(ci, size=min(len(ci), k_take), replace=False) if len(ci) > k_take else ci)
            sel = np.concatenate(parts)
            sel.sort()
            return sel
        if tvals is not None:
            # Prefer recent chronological slice on huge temporal regression tables
            ord_t = np.argsort(np.nan_to_num(tvals[tr_idx], nan=-1e18), kind="mergesort")
            sel = tr_idx[ord_t[-max_fit_rows:]]
            sel.sort()
            return sel
        sel = rng_s.choice(tr_idx, size=max_fit_rows, replace=False)
        sel.sort()
        return sel

    def build_pre(n_fit: int):
        tf = []
        nq = max(10, min(500, n_fit // 2 if n_fit < 500 else max(50, n_fit // 10)))
        if num_cols:
            tf.append(("num", make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(n_quantiles=nq, subsample=50_000, output_distribution="normal", random_state=seed),
            ), num_cols))
            if prep_mode == "dual":
                tf.append(("num_std", make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                ), num_cols))
        if cat_cols:
            tf.append(("cat", OneHotEncoder(
                handle_unknown="ignore", min_frequency=10, max_categories=40, sparse_output=False,
            ), cat_cols))
        return ColumnTransformer(tf, sparse_threshold=0.0)

    def fit_one(df_tr, y_tr, w_tr, ep_seed: int):
        pre = build_pre(len(df_tr))
        Z = np.asarray(pre.fit_transform(df_tr), dtype=np.float32)
        if Z.ndim != 2 or Z.shape[1] == 0:
            return None
        Z = np.where(np.isfinite(Z), Z, 0.0)
        if prep_mode == "dual":
            Z = np.clip(Z, -6.0, 6.0)
        if spec.task_type == "regression":
            y_med = float(np.median(y_tr))
            y_sc = float(np.std(y_tr))
            if not np.isfinite(y_sc) or y_sc < 1e-6:
                y_sc = 1.0
            y_norm = ((y_tr - y_med) / y_sc).astype(np.float32)
        else:
            y_med, y_sc = 0.0, 1.0
            y_norm = y_tr.astype(np.float32) if spec.task_type == "binary" else y_tr.astype(np.int64)
        bs = 512 if len(df_tr) > 50_000 else int(min(256, max(32, len(df_tr) // 30)))
        max_ep = 25 if len(df_tr) > 50_000 else (45 if len(df_tr) > 30_000 else 65)
        pat = 8 if len(df_tr) > 50_000 else 12
        rl = 0.25 if (spec.task_type == "binary" and spec.metric in ("average_precision", "roc_auc")) else 0.0
        net = _NumpyTabularResNet(Z.shape[1], d_out, loss_kind=loss_kind, rank_lambda=rl, seed=ep_seed)
        net.fit(Z, y_norm, w_tr, max_epochs=max_ep, batch_size=bs, patience=pat, guard=guard, n_jobs=n_jobs)
        return pre, net, y_med, y_sc

    def pred_one(bundle, df, chunk: int = 65_536):
        pre, net, y_med, y_sc = bundle
        n_df = len(df)
        parts = []
        for s in range(0, n_df, chunk):
            Z = np.asarray(pre.transform(df.iloc[s:s + chunk]), dtype=np.float32)
            Z = np.where(np.isfinite(Z), Z, 0.0)
            if prep_mode == "dual":
                Z = np.clip(Z, -6.0, 6.0)
            parts.append(net.predict(Z))
        p = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        if spec.task_type == "regression":
            return np.clip(inverse_target(p * y_sc + y_med, cfg.target_transform), y_lo, y_hi)
        return p

    shape = (n, n_classes) if spec.task_type != "regression" else (n,)
    oof = np.full(shape, np.nan)
    test, iters = [], []
    for k, (tr, va) in enumerate(plan.folds):
        if spec.task_type != "regression" and len(np.unique(yt[tr])) < 2:
            return None
        tr_use = _cap_rows(tr, seed + 17 * k)
        bundle = fit_one(X_in.iloc[tr_use], yt[tr_use], w[tr_use], seed + 17 * k)
        if bundle is None or bundle[1].n_iter_ < 1:
            return None
        oof[va] = pred_one(bundle, X_in.iloc[va])
        iters.append(int(bundle[1].n_iter_))
        if plan.mode == "cv" and Xt_in is not None:
            test.append(pred_one(bundle, Xt_in))
        if k == 0 and _too_slow(t0, plan, time_limit, name):
            return None
        if guard.expired() and k < len(plan.folds) - 1:
            log(f"{name}: время вышло на фолде {k + 1}/{len(plan.folds)}")
            return _finish(name, oof, None, plan, spec, y, iters, [], t0, cfg, cut=guard.cut)
    if plan.mode == "refit" and Xt_in is not None:
        all_idx = _cap_rows(np.arange(n), seed + 99)
        # Свежий запас времени на refit: если последний фолд упёрся в guard.deadline, без этого b1 выйдет на 0-й эпохе!
        guard.deadline = max(guard.deadline, time.time() + max(25.0, 0.40 * time_limit))
        t_ref0 = time.time()
        b1 = fit_one(X_in.iloc[all_idx], yt[all_idx], w[all_idx], seed + 99)
        min_ref_ep = max(2, int(0.3 * float(np.median(iters)))) if iters else 2
        if b1 is None or b1[1].n_iter_ < min_ref_ep:
            test = None
        else:
            p1 = pred_one(b1, Xt_in)
            # On temporal refit, average a second complementary 90/10 bag if plenty of time remains (covers 100% of train)
            dt_ref = time.time() - t_ref0
            if not guard.expired() and (guard.deadline - time.time()) > max(12.0, 1.5 * dt_ref):
                b2 = fit_one(X_in.iloc[all_idx], yt[all_idx], w[all_idx], seed + 199)
                if b2 is not None and b2[1].n_iter_ >= min_ref_ep:
                    p2 = pred_one(b2, Xt_in)
                    test = 0.5 * (p1 + p2)
                else:
                    test = p1
            else:
                test = p1
    return _finish(name, oof, test, plan, spec, y, iters, [], t0, cfg, cut=guard.cut)


def _too_slow(t0, plan, time_limit, name) -> bool:
    """После первого фолда: успеет ли модель целиком? Если нет — не тратим время впустую."""
    per = time.time() - t0
    need = per * (len(plan.folds) + (1 if plan.mode == "refit" else 0))
    if need > time_limit * 1.1:
        log(f"{name}: прогноз {need:.0f}s > лимита {time_limit:.0f}s — модель пропущена")
        return True
    return False


def _select_neural_cols(X: pd.DataFrame, cols: list, top_cols: list | None, max_cols: int) -> list:
    """MRMR-lite отбор признаков для нейросетей: жадная дедупликация числовых клонов (|corr| > 0.97)
    строго на train (подвыборка <= 15k строк) перед обрезкой до max_cols."""
    if not top_cols or len(cols) <= max_cols:
        return cols[:max_cols] if not top_cols else [c for c in top_cols if c in set(cols)][:max_cols] or cols[:max_cols]
    col_set = set(cols)
    cands = [c for c in top_cols if c in col_set][:min(len(cols), max_cols * 3)]
    if len(cands) < 3:
        return cols[:max_cols]
    num_cands = [c for c in cands if pd.api.types.is_numeric_dtype(X[c])
                 and not isinstance(X[c].dtype, pd.CategoricalDtype)]
    if len(num_cands) < 2:
        return cands[:max_cols]
    n = len(X)
    if n > 15_000:
        idx = np.linspace(0, n - 1, 15_000, dtype=int)
        sub = X[num_cands].iloc[idx]
    else:
        sub = X[num_cands]
    arr = sub.to_numpy(dtype=np.float32, copy=True)
    med = np.nanmedian(arr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(arr)
    if bad.any():
        arr[bad] = np.take(med, np.where(bad)[1])
    std = arr.std(axis=0)
    ok_std = std > 1e-8
    Z = np.zeros_like(arr)
    if ok_std.any():
        Z[:, ok_std] = (arr[:, ok_std] - arr[:, ok_std].mean(axis=0)) / std[ok_std]
    num_pos = {c: i for i, c in enumerate(num_cands)}
    chosen, chosen_num_idx = [], []
    skipped = []
    for c in cands:
        if len(chosen) >= max_cols:
            break
        if c not in num_pos:
            chosen.append(c)
            continue
        i = num_pos[c]
        if not ok_std[i]:
            continue
        if chosen_num_idx:
            corrs = np.abs((Z[:, chosen_num_idx].T @ Z[:, i]) / float(len(Z)))
            if float(np.max(corrs)) > 0.999:
                skipped.append(c)
                continue
        chosen.append(c)
        chosen_num_idx.append(i)
    if len(chosen) < min(max_cols, len(cands)):
        for c in skipped:
            if len(chosen) >= max_cols:
                break
            chosen.append(c)
    return chosen


class _NeuralPreprocessor:
    """Единый строго per-fold препроцессор для глубоких табличных моделей (ModernNCA / TabM / DCN-v2 / ResNet):
    - QuantileTransformer (+ optional StandardScaler для dual) + индикаторы пропусков;
    - PLE (Piecewise Linear Encoding, NeurIPS 2022) на топ-20 числовых признаков (6 квантильных бинов);
    - OOF (CV) или строго каузальный (< период) High-Cardinality Target + Frequency Encoding;
    - Stochastic Cold-Start ID-Dropout (5% случайное маскирование high-card ID строго на train-фолде)."""

    def __init__(self, num_cols: list, cat_cols: list, task_type: str, n_classes: int = 1,
                 prep_mode: str = "qt", use_ple: bool = True, ple_cols: int = 10, ple_bins: int = 4,
                 use_hc_te: bool = True, id_dropout: float = 0.05, seed: int = 0):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.task_type = task_type
        self.n_classes = int(n_classes)
        self.prep_mode = prep_mode
        self.use_ple = bool(use_ple)
        self.ple_cols = int(ple_cols)
        self.ple_bins = int(ple_bins)
        self.use_hc_te = bool(use_hc_te)
        self.id_dropout = float(id_dropout)
        self.seed = int(seed)
        self.pre = None
        self.ple_edges: list[tuple[str, np.ndarray, float]] = []
        self.hc_cols: list[str] = []
        self.hc_maps: dict = {}
        self.hc_priors: list[float] = []
        self.hc_freq_maps: dict = {}
        self.hc_n_tr: int = 1
        self.te_mean = None
        self.te_std = None

    def _fit_ple(self, df_tr: pd.DataFrame):
        self.ple_edges = []
        if not self.use_ple or not self.num_cols:
            return
        qs = np.linspace(0.0, 1.0, self.ple_bins + 1)
        for c in self.num_cols[:self.ple_cols]:
            v = df_tr[c].to_numpy(dtype=np.float64, copy=False)
            ok = v[np.isfinite(v)]
            if len(ok) < 20:
                continue
            med = float(np.median(ok))
            edges = np.unique(np.quantile(ok, qs))
            if len(edges) >= 3:
                self.ple_edges.append((c, edges.astype(np.float32), med))

    def _transform_ple(self, df: pd.DataFrame) -> np.ndarray | None:
        if not self.ple_edges:
            return None
        parts = []
        for c, edges, med in self.ple_edges:
            v = df[c].to_numpy(dtype=np.float32, copy=False)
            v = np.where(np.isfinite(v), v, np.float32(med))
            lo = edges[:-1][None, :]
            hi = edges[1:][None, :]
            den = np.maximum(hi - lo, np.float32(1e-8))
            enc = np.clip((v[:, None] - lo) / den, np.float32(0.0), np.float32(1.0))
            parts.append(enc)
        return np.hstack(parts).astype(np.float32) if parts else None

    def _fit_transform_hc_te(self, df_tr: pd.DataFrame, y_tr: np.ndarray,
                             t_tr: np.ndarray | None, rng: np.random.Generator) -> np.ndarray | None:
        self.hc_cols = []
        self.hc_maps = {}
        self.hc_freq_maps = {}
        self.hc_n_tr = max(len(df_tr), 1)
        if not self.use_hc_te or not self.cat_cols or len(df_tr) < 80:
            return None
        hc = [c for c in self.cat_cols if df_tr[c].nunique(dropna=True) >= 25][:12]
        if not hc:
            return None
        self.hc_cols = hc
        yy = np.asarray(y_tr, dtype=np.float64)
        if self.task_type == "multiclass":
            cnts = np.bincount(yy.astype(int), minlength=self.n_classes)
            top_k = np.argsort(cnts)[::-1][:min(self.n_classes, 6)]
            targets = [(yy == int(k)).astype(np.float64) for k in top_k]
        else:
            targets = [yy]
        self.hc_priors = [float(np.mean(t)) for t in targets]
        smooth = 25.0
        n = len(df_tr)
        # Разбиение для внутреннего OOF TE (или строго каузальное по времени < t)
        causal_mode = t_tr is not None and np.isfinite(t_tr).mean() >= 0.95
        inner_folds = None
        t_ord = t_keys = None
        if causal_mode:
            t_arr = np.nan_to_num(np.asarray(t_tr, dtype=np.float64), nan=-1e18)
            t_ord = np.argsort(t_arr, kind="mergesort")
            t_sorted = t_arr[t_ord]
            t_keys = np.searchsorted(t_sorted, t_sorted, side="left")  # strictly < t!
        else:
            perm = rng.permutation(n)
            n_in = 4
            inner_folds = [perm[i::n_in] for i in range(n_in)]

        feats = []
        for c in hc:
            s_raw = df_tr[c].astype(str).to_numpy()
            # Stochastic Cold-Start ID-Dropout (строго на train): учим модель не падать на невиданных ID
            if self.id_dropout > 0.0:
                drop_m = rng.random(n) < self.id_dropout
                s_work = np.where(drop_m, "__unseen__", s_raw)
            else:
                s_work = s_raw
            # Частотная карта по полному tr-фолду (для val/test) и строго каузальная / OOF частота на train
            vc_full = pd.Series(s_raw).value_counts()
            self.hc_freq_maps[c] = vc_full.to_dict()
            if causal_mode:
                s_ord_f = s_work[t_ord]
                cd_f, _ = pd.factorize(s_ord_f, sort=False)
                n_uf = int(cd_f.max()) + 1 if len(cd_f) else 0
                f_cnt = np.zeros(max(n_uf, 1), dtype=np.float64)
                freq_ord = np.zeros(n, dtype=np.float64)
                i_f = 0
                while i_f < n:
                    j_f = i_f + 1
                    tc_f = t_keys[i_f]
                    while j_f < n and t_keys[j_f] == tc_f:
                        j_f += 1
                    seg = cd_f[i_f:j_f]
                    ok_s = seg >= 0
                    if ok_s.any():
                        freq_ord[i_f:j_f][ok_s] = f_cnt[seg[ok_s]]
                        np.add.at(f_cnt, seg[ok_s], 1.0)
                    i_f = j_f
                freq_tr = np.zeros(n, dtype=np.float64)
                freq_tr[t_ord] = np.log1p(freq_ord) / np.log1p(n)
            else:
                freq_tr = np.log1p(pd.Series(s_work).map(vc_full).fillna(0.0).to_numpy(dtype=np.float64)) / np.log1p(n)
            feats.append(freq_tr.astype(np.float32))

            self.hc_maps[c] = []
            for t_idx, (tgt, pri) in enumerate(zip(targets, self.hc_priors)):
                # Полная карта для transform(val/test)
                g_full = pd.DataFrame({"k": s_raw, "y": tgt}).groupby("k").y.agg(["sum", "count"])
                mp_full = ((g_full["sum"] + smooth * pri) / (g_full["count"] + smooth)).to_dict()
                self.hc_maps[c].append(mp_full)

                enc_tr = np.full(n, pri, dtype=np.float64)
                if causal_mode:
                    # Строго каузальное расширяющееся кодирование (только строки со строго меньшим временем < t)
                    s_ord = s_work[t_ord]
                    y_ord = tgt[t_ord]
                    codes, _ = pd.factorize(s_ord, sort=False)
                    n_u = int(codes.max()) + 1 if len(codes) else 0
                    if n_u > 0:
                        c_sum = np.zeros(n_u, dtype=np.float64)
                        c_cnt = np.zeros(n_u, dtype=np.float64)
                        enc_ord = np.full(n, pri, dtype=np.float64)
                        # Обрабатываем группами одинакового timestamp (t_keys[i] == start_of_tie_group)
                        i = 0
                        while i < n:
                            j = i + 1
                            t_cur = t_keys[i]
                            while j < n and t_keys[j] == t_cur:
                                j += 1
                            cd = codes[i:j]
                            ok_c = cd >= 0
                            if ok_c.any():
                                cd_ok = cd[ok_c]
                                enc_ord[i:j][ok_c] = (c_sum[cd_ok] + smooth * pri) / (c_cnt[cd_ok] + smooth)
                                np.add.at(c_sum, cd_ok, y_ord[i:j][ok_c])
                                np.add.at(c_cnt, cd_ok, 1.0)
                            i = j
                        enc_tr[t_ord] = enc_ord
                else:
                    for va_i in inner_folds:
                        m_tr = np.ones(n, dtype=bool)
                        m_tr[va_i] = False
                        g = pd.DataFrame({"k": s_work[m_tr], "y": tgt[m_tr]}).groupby("k").y.agg(["sum", "count"])
                        mp = (g["sum"] + smooth * pri) / (g["count"] + smooth)
                        enc_tr[va_i] = pd.Series(s_work[va_i]).map(mp).fillna(pri).to_numpy(dtype=np.float64)
                feats.append(enc_tr.astype(np.float32))
        mat = np.column_stack(feats).astype(np.float32)
        self.te_mean = mat.mean(axis=0, keepdims=True)
        self.te_std = np.maximum(mat.std(axis=0, keepdims=True), np.float32(1e-4))
        return np.clip((mat - self.te_mean) / self.te_std, np.float32(-5.0), np.float32(5.0))

    def _transform_hc_te(self, df: pd.DataFrame) -> np.ndarray | None:
        if not self.hc_cols:
            return None
        feats = []
        denom = np.log1p(self.hc_n_tr)
        for c in self.hc_cols:
            s = df[c].astype(str)
            fmp = self.hc_freq_maps[c]
            feats.append((np.log1p(s.map(fmp).fillna(0.0).to_numpy(dtype=np.float64)) / denom).astype(np.float32))
            for mp, pri in zip(self.hc_maps[c], self.hc_priors):
                feats.append(s.map(mp).fillna(pri).to_numpy(dtype=np.float32))
        mat = np.column_stack(feats).astype(np.float32)
        return np.clip((mat - self.te_mean) / self.te_std, np.float32(-5.0), np.float32(5.0))

    def fit_transform(self, df_tr: pd.DataFrame, y_tr: np.ndarray, t_tr: np.ndarray | None = None) -> np.ndarray:
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

        rng = np.random.default_rng(self.seed + 313)
        df_fit = df_tr.copy()
        if self.id_dropout > 0.0 and self.cat_cols:
            for c in self.cat_cols:
                if df_fit[c].nunique(dropna=True) >= 25:
                    dm = rng.random(len(df_fit)) < self.id_dropout
                    if dm.any():
                        arr_c = df_fit[c].astype(str).to_numpy()
                        arr_c[dm] = "__unseen__"
                        df_fit[c] = arr_c
        tf = []
        n_fit = len(df_fit)
        nq = max(10, min(500, n_fit // 2 if n_fit < 500 else max(50, n_fit // 10)))
        if self.num_cols:
            tf.append(("num", make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                QuantileTransformer(n_quantiles=nq, subsample=50_000, output_distribution="normal", random_state=self.seed),
            ), self.num_cols))
            if self.prep_mode == "dual":
                tf.append(("num_std", make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                ), self.num_cols))
        if self.cat_cols:
            tf.append(("cat", OneHotEncoder(
                handle_unknown="ignore", min_frequency=10, max_categories=40, sparse_output=False,
            ), self.cat_cols))
        self.pre = ColumnTransformer(tf, sparse_threshold=0.0)
        Z = np.asarray(self.pre.fit_transform(df_fit), dtype=np.float32)
        Z = np.where(np.isfinite(Z), Z, np.float32(0.0))
        if self.prep_mode == "dual":
            Z = np.clip(Z, np.float32(-6.0), np.float32(6.0))
        parts = [Z]
        self._fit_ple(df_tr)
        ple = self._transform_ple(df_tr)
        if ple is not None:
            parts.append(ple)
        te = self._fit_transform_hc_te(df_tr, y_tr, t_tr, rng)
        if te is not None:
            parts.append(te)
        return np.hstack(parts).astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        Z = np.asarray(self.pre.transform(df), dtype=np.float32)
        Z = np.where(np.isfinite(Z), Z, np.float32(0.0))
        if self.prep_mode == "dual":
            Z = np.clip(Z, np.float32(-6.0), np.float32(6.0))
        parts = [Z]
        ple = self._transform_ple(df)
        if ple is not None:
            parts.append(ple)
        te = self._transform_hc_te(df)
        if te is not None:
            parts.append(te)
        return np.hstack(parts).astype(np.float32)


class _NumpyModernNCA:
    """Pure-NumPy ModernNCA (ICLR 2025): дифференцируемое непараметрическое метрическое обучение
    с Leave-One-Out Soft Attention Retrieval в выученном 64D пространстве (и строгим каузальным < t
    маскированием на временных сплитах). Поддерживает регрессию (L1/Huber/MSE), бинарную и мультикласс
    на любое число классов K без раздувания головы классификатора."""

    def __init__(self, d_in: int, d_out: int, loss_kind: str = "l1", hidden: int = 128,
                 emb_dim: int = 64, dropout: float | None = None, lr: float = 2.5e-3,
                 wd: float = 1.2e-2, huber_delta: float = 0.35, ema_decay: float = 0.985,
                 topk_avg: int = 3, seed: int = 0):
        self.loss_kind = loss_kind
        self.d_out = int(d_out)
        self.emb_dim = int(emb_dim)
        self.dropout = float(dropout if dropout is not None else (0.14 if d_in >= 30 else 0.08))
        self.lr = float(lr)
        self.wd = float(wd)
        self.delta = float(huber_delta)
        self.ema_decay = float(ema_decay)
        self.topk_avg = int(topk_avg)
        self.rng = np.random.default_rng(seed)

        def _lin(a, b, sc: float = 1.0):
            lim = sc / np.sqrt(max(a, 1))
            return self.rng.uniform(-lim, lim, size=(a, b)).astype(np.float32)

        self.p = {
            "s_in": np.ones(d_in, np.float32),
            "W1": _lin(d_in, hidden), "b1": np.zeros(hidden, np.float32),
            "g1": np.ones(hidden, np.float32), "be1": np.zeros(hidden, np.float32),
            "Wr": _lin(hidden, hidden), "br": np.zeros(hidden, np.float32),
            "gr": np.ones(hidden, np.float32), "ber": np.zeros(hidden, np.float32),
            "W2": _lin(hidden, emb_dim), "b2": np.zeros(emb_dim, np.float32),
            "g2": np.ones(emb_dim, np.float32), "be2": np.zeros(emb_dim, np.float32),
            "log_gamma": np.array([-0.5 * np.log(max(emb_dim, 2))], dtype=np.float32),
        }
        self.use_skip = loss_kind in ("l1", "huber", "mse")
        if self.use_skip:
            self.p["Ws"] = _lin(d_in, 1, sc=0.25)
            self.p["bs"] = np.zeros(1, np.float32)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step_t = 0
        self.n_iter_ = 0
        self.Z_bank = None
        self.sq_bank = None
        self.Y_bank = None

    def _encode(self, x_raw: np.ndarray, train: bool = False):
        p = self.p
        x = x_raw * p["s_in"]
        z1 = x @ p["W1"] + p["b1"]
        n1, c_n1 = _NumpyTabularResNet._ln_fwd(z1, p["g1"], p["be1"])
        a1, c_a1 = _NumpyTabularResNet._silu_fwd(n1)
        if train and self.dropout > 0:
            m1 = (self.rng.random(a1.shape, dtype=np.float32) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
            a1d = a1 * m1
        else:
            m1, a1d = None, a1
        zr = a1d @ p["Wr"] + p["br"]
        nr, c_nr = _NumpyTabularResNet._ln_fwd(zr, p["gr"], p["ber"])
        ar, c_ar = _NumpyTabularResNet._silu_fwd(nr)
        if train and self.dropout > 0:
            mr = (self.rng.random(ar.shape, dtype=np.float32) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
            h1 = a1d + ar * mr
        else:
            mr, h1 = None, a1d + ar
        z2 = h1 @ p["W2"] + p["b2"]
        z, c_n2 = _NumpyTabularResNet._ln_fwd(z2, p["g2"], p["be2"])
        if not train:
            return z, None
        return z, (x_raw, x, c_n1, c_a1, m1, a1d, c_nr, c_ar, mr, h1, c_n2)

    def _nca_loss_grad(self, z: np.ndarray, Y: np.ndarray, sw: np.ndarray, t_batch: np.ndarray | None = None,
                       x_raw: np.ndarray | None = None):
        """Точный LOO (или строго каузальный t_j < t_i) Soft-Attention Retrieval loss (+ Parametric-Skip
        Residual Retrieval y_hat = y_lin + P @ (Y - y_lin) для регрессии) и точный градиент по z, log_gamma, Ws, bs."""
        B = len(z)
        zf = z.astype(np.float64, copy=False)
        sq = np.sum(zf * zf, axis=1, keepdims=True)
        D = np.maximum(sq + sq.T - 2.0 * (zf @ zf.T), 0.0)
        mask = ~np.eye(B, dtype=bool)
        if t_batch is not None:
            mask &= (t_batch[None, :] < t_batch[:, None])
        valid_q = mask.any(axis=1)
        if not valid_q.any():
            g_ws = np.zeros_like(self.p["Ws"]) if self.use_skip else None
            g_bs = np.zeros_like(self.p["bs"]) if self.use_skip else None
            return 0.0, np.zeros_like(z, dtype=np.float32), np.zeros(1, dtype=np.float32), g_ws, g_bs
        gamma = float(np.exp(np.clip(float(self.p["log_gamma"][0]), -5.0, 3.5)))
        logits = np.where(mask, -gamma * D, -1e9)
        lmax = np.max(logits, axis=1, keepdims=True)
        E = np.where(mask, np.exp(np.clip(logits - lmax, -30.0, 0.0)), 0.0)
        P = E / np.maximum(np.sum(E, axis=1, keepdims=True), 1e-12)
        if self.use_skip and x_raw is not None:
            y_lin = (x_raw.astype(np.float64) @ self.p["Ws"].astype(np.float64)) + self.p["bs"].astype(np.float64)
            Y_ret = Y - y_lin
            pred = y_lin + P @ Y_ret
        else:
            y_lin = None
            Y_ret = Y
            pred = P @ Y

        w = np.where(valid_q, np.asarray(sw, dtype=np.float64), 0.0)
        w = w / max(float(w.sum()), 1e-12)
        G_pred = np.zeros_like(pred, dtype=np.float64)
        if self.loss_kind == "l1":
            diff = pred[:, 0] - Y[:, 0]
            loss = float(np.sum(w * np.abs(diff)))
            G_pred[:, 0] = np.sign(diff) * w
        elif self.loss_kind == "huber":
            diff = pred[:, 0] - Y[:, 0]
            ad = np.abs(diff)
            loss = float(np.sum(w * np.where(ad <= self.delta, 0.5 * diff * diff / self.delta, ad - 0.5 * self.delta)))
            G_pred[:, 0] = np.where(ad <= self.delta, diff / self.delta, np.sign(diff)) * w
        elif self.loss_kind == "mse":
            diff = pred[:, 0] - Y[:, 0]
            loss = float(np.sum(w * 0.5 * diff * diff))
            G_pred[:, 0] = diff * w
        elif self.loss_kind == "bce":
            pc = np.clip(pred[:, 0], 1e-4, 1.0 - 1e-4)
            yb = Y[:, 0]
            loss = float(-np.sum(w * (yb * np.log(pc) + (1.0 - yb) * np.log(1.0 - pc))))
            G_pred[:, 0] = w * (pc - yb) / (pc * (1.0 - pc))
        else:
            pc = np.clip(pred, 1e-4, 1.0)
            yi = np.argmax(Y, axis=1)
            rows = np.arange(B)
            loss = float(-np.sum(w * np.log(pc[rows, yi])))
            G_pred[rows, yi] = -w / pc[rows, yi]

        g_ws = g_bs = None
        if self.use_skip and x_raw is not None:
            G_ylin = G_pred - (P.T @ G_pred)
            g_ws = (x_raw.astype(np.float64).T @ G_ylin).astype(np.float32)
            g_bs = G_ylin.sum(axis=0).astype(np.float32)

        G_P = G_pred @ Y_ret.T
        dot = np.sum(P * G_P, axis=1, keepdims=True)
        S = P * (G_P - dot)
        g_lg = np.array([-gamma * float(np.sum(S * D))], dtype=np.float32)
        G_D = -gamma * S
        W = G_D + G_D.T
        dz = (2.0 * (np.sum(W, axis=1, keepdims=True) * zf - W @ zf)).astype(np.float32)
        return loss, dz, g_lg, g_ws, g_bs

    def _encode_batched(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        n = len(X)
        if n <= batch_size:
            z, _ = self._encode(X, train=False)
            return z
        out = np.empty((n, self.emb_dim), dtype=np.float32)
        for s in range(0, n, batch_size):
            z, _ = self._encode(X[s:s + batch_size], train=False)
            out[s:s + batch_size] = z
        return out

    def _retrieve(self, Z_q: np.ndarray, Z_b: np.ndarray, sq_b: np.ndarray, Y_b: np.ndarray,
                  chunk: int = 1024) -> np.ndarray:
        gamma = float(np.exp(np.clip(float(self.p["log_gamma"][0]), -5.0, 3.5)))
        n_q = len(Z_q)
        out = np.empty((n_q, Y_b.shape[1]), dtype=np.float64)
        for s in range(0, n_q, chunk):
            zq = Z_q[s:s + chunk]
            sq_q = np.sum(zq * zq, axis=1, keepdims=True)
            D = np.maximum(sq_q + sq_b.T - 2.0 * (zq @ Z_b.T), np.float32(0.0))
            logits = -np.float32(gamma) * D
            logits -= np.max(logits, axis=1, keepdims=True)
            E = np.exp(np.clip(logits, np.float32(-30.0), np.float32(0.0)))
            P = E / np.maximum(np.sum(E, axis=1, keepdims=True), np.float32(1e-12))
            out[s:s + chunk] = P @ Y_b
        return out

    def _val_loss(self, pred: np.ndarray, Yva: np.ndarray, wva: np.ndarray) -> float:
        w = wva / max(float(wva.sum()), 1e-12)
        if self.loss_kind == "l1":
            return float(np.sum(w * np.abs(pred[:, 0] - Yva[:, 0])))
        if self.loss_kind == "huber":
            ad = np.abs(pred[:, 0] - Yva[:, 0])
            return float(np.sum(w * np.where(ad <= self.delta, 0.5 * ad * ad / self.delta, ad - 0.5 * self.delta)))
        if self.loss_kind == "mse":
            diff = pred[:, 0] - Yva[:, 0]
            return float(np.sum(w * 0.5 * diff * diff))
        if self.loss_kind == "bce":
            pc = np.clip(pred[:, 0], 1e-6, 1.0 - 1e-6)
            return float(-np.sum(w * (Yva[:, 0] * np.log(pc) + (1.0 - Yva[:, 0]) * np.log(1.0 - pc))))
        pc = np.clip(pred, 1e-6, 1.0)
        yi = np.argmax(Yva, axis=1)
        return float(-np.sum(w * np.log(pc[np.arange(len(yi)), yi])))

    def fit(self, X: np.ndarray, y: np.ndarray, sw: np.ndarray, t_vals: np.ndarray | None = None,
            max_epochs: int = 45, batch_size: int = 384, patience: int = 9,
            max_bank: int = 20_000, guard: _TimeGuard | None = None, n_jobs: int = 4):
        try:
            from threadpoolctl import threadpool_limits
            ctx = threadpool_limits(limits=min(4, max(1, n_jobs)))
        except Exception:
            from contextlib import nullcontext
            ctx = nullcontext()

        n = len(X)
        if self.loss_kind == "ce":
            Y = np.zeros((n, self.d_out), dtype=np.float32)
            Y[np.arange(n), y.astype(np.int64)] = 1.0
        else:
            Y = y.astype(np.float32)[:, None]

        n_va = max(32, min(int(0.12 * n), 3000))
        if n < 160:
            n_va = max(16, int(0.15 * n))
        if t_vals is not None and np.isfinite(t_vals).mean() >= 0.95:
            ord_t = np.argsort(np.nan_to_num(t_vals, nan=-1e18), kind="mergesort")
            va_i, tr_i = ord_t[-n_va:], ord_t[:-n_va]
        elif self.loss_kind in ("bce", "ce"):
            yi = y.astype(np.int64)
            va_parts, tr_parts = [], []
            frac = n_va / max(float(n), 1.0)
            for cls in np.unique(yi):
                ci = np.flatnonzero(yi == cls)
                self.rng.shuffle(ci)
                kv = max(1, min(len(ci) - 1, int(round(len(ci) * frac)))) if len(ci) >= 2 else 0
                va_parts.append(ci[:kv]); tr_parts.append(ci[kv:])
            va_i = np.concatenate(va_parts) if va_parts else np.array([], dtype=np.int64)
            tr_i = np.concatenate(tr_parts) if tr_parts else np.arange(n, dtype=np.int64)
            if len(va_i) < 8 or len(tr_i) < 16:
                idx = self.rng.permutation(n); va_i, tr_i = idx[:n_va], idx[n_va:]
        else:
            idx = self.rng.permutation(n)
            va_i, tr_i = idx[:n_va], idx[n_va:]

        Xtr, Ytr, wtr = X[tr_i], Y[tr_i], sw[tr_i]
        Xva, Yva, wva = X[va_i], Y[va_i], sw[va_i]
        t_tr = t_vals[tr_i] if t_vals is not None else None
        # Опорный банк для быстрой оценки валидации
        if len(Xtr) > 8000:
            vb_i = self.rng.choice(len(Xtr), 8000, replace=False)
            Xvb, Yvb = Xtr[vb_i], Ytr[vb_i]
        else:
            Xvb, Yvb = Xtr, Ytr

        best_val = float("inf")
        top_ckpts = []
        ema_p = {k: v.copy() for k, v in self.p.items()} if self.ema_decay > 0 else None
        no_imp = 0

        with ctx:
            for ep in range(max_epochs):
                if guard is not None and guard.stop_training():
                    break
                warm = min(1.0, (ep + 1) / 3.0)
                cos_f = 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * ep / max(max_epochs, 1)))
                lr_ep = self.lr * warm * cos_f
                perm = self.rng.permutation(len(Xtr))
                for s in range(0, len(Xtr), batch_size):
                    bi = perm[s:s + batch_size]
                    if len(bi) < 8:
                        continue
                    tb = t_tr[bi] if t_tr is not None else None
                    xb = Xtr[bi]
                    z, cache = self._encode(xb, train=True)
                    _, dz, g_lg, g_ws, g_bs = self._nca_loss_grad(z, Ytr[bi], wtr[bi], t_batch=tb, x_raw=xb)
                    x_raw, x, c_n1, c_a1, m1, a1d, c_nr, c_ar, mr, h1, c_n2 = cache
                    grads = {"log_gamma": g_lg}
                    if self.use_skip and g_ws is not None:
                        grads["Ws"] = g_ws
                        grads["bs"] = g_bs
                    dz2, grads["g2"], grads["be2"] = _NumpyTabularResNet._ln_bwd(dz, c_n2)
                    grads["W2"] = h1.T @ dz2
                    grads["b2"] = dz2.sum(axis=0)
                    dh1 = dz2 @ self.p["W2"].T
                    dar = dh1 * mr if mr is not None else dh1
                    dnr = _NumpyTabularResNet._silu_bwd(dar, c_ar)
                    dzr, grads["gr"], grads["ber"] = _NumpyTabularResNet._ln_bwd(dnr, c_nr)
                    grads["Wr"] = a1d.T @ dzr
                    grads["br"] = dzr.sum(axis=0)
                    da1d = dh1 + dzr @ self.p["Wr"].T
                    da1 = da1d * m1 if m1 is not None else da1d
                    dn1 = _NumpyTabularResNet._silu_bwd(da1, c_a1)
                    dz1, grads["g1"], grads["be1"] = _NumpyTabularResNet._ln_bwd(dn1, c_n1)
                    grads["W1"] = x.T @ dz1
                    grads["b1"] = dz1.sum(axis=0)
                    dx = dz1 @ self.p["W1"].T
                    grads["s_in"] = np.sum(dx * x_raw, axis=0)

                    self.step_t += 1
                    b1c = 1.0 - 0.9 ** self.step_t
                    b2c = 1.0 - 0.999 ** self.step_t
                    for k, g in grads.items():
                        g = np.clip(g, -5.0, 5.0)
                        self.m[k] = 0.9 * self.m[k] + 0.1 * g
                        self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
                        m_hat = self.m[k] / b1c
                        v_hat = self.v[k] / b2c
                        if k.startswith("W"):
                            self.p[k] *= (1.0 - lr_ep * self.wd)
                        self.p[k] -= lr_ep * m_hat / (np.sqrt(v_hat) + 1e-8)
                    self.p["log_gamma"][0] = np.clip(self.p["log_gamma"][0], -5.0, 3.5)
                    if ema_p is not None:
                        d_ema = min(self.ema_decay, 1.0 - 1.0 / (self.step_t + 10.0))
                        for k in self.p:
                            ema_p[k] = d_ema * ema_p[k] + (1.0 - d_ema) * self.p[k]
                self.n_iter_ = ep + 1
                def _eval_va():
                    zv = self._encode_batched(Xva)
                    zb = self._encode_batched(Xvb)
                    if self.use_skip:
                        yb_r = (Yvb - (Xvb @ self.p["Ws"] + self.p["bs"])).astype(np.float32)
                        pv = (Xva @ self.p["Ws"] + self.p["bs"]).astype(np.float64) + self._retrieve(
                            zv, zb, np.sum(zb * zb, axis=1, keepdims=True), yb_r)
                    else:
                        pv = self._retrieve(zv, zb, np.sum(zb * zb, axis=1, keepdims=True), Yvb)
                    return self._val_loss(pv, Yva, wva)

                if ema_p is not None and ep >= 2:
                    raw_p = self.p
                    self.p = ema_p
                    vl = _eval_va()
                    eval_p = ema_p
                    self.p = raw_p
                else:
                    vl = _eval_va()
                    eval_p = self.p
                if np.isfinite(vl):
                    if len(top_ckpts) < self.topk_avg or vl < top_ckpts[-1][0]:
                        top_ckpts.append((vl, {k: v.copy() for k, v in eval_p.items()}))
                        top_ckpts.sort(key=lambda c: c[0])
                        if len(top_ckpts) > self.topk_avg:
                            top_ckpts.pop()
                    if vl < best_val - 1e-6:
                        best_val = vl
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break
            if top_ckpts:
                if len(top_ckpts) == 1:
                    self.p = top_ckpts[0][1]
                else:
                    avg_p = {k: sum(c[1][k] for c in top_ckpts) / len(top_ckpts) for k in self.p}
                    self.p = avg_p
                    zv = self._encode_batched(Xva)
                    zb = self._encode_batched(Xvb)
                    if self.use_skip:
                        yb_r = (Yvb - (Xvb @ self.p["Ws"] + self.p["bs"])).astype(np.float32)
                        pv_avg = (Xva @ self.p["Ws"] + self.p["bs"]).astype(np.float64) + self._retrieve(
                            zv, zb, np.sum(zb * zb, axis=1, keepdims=True), yb_r)
                    else:
                        pv_avg = self._retrieve(zv, zb, np.sum(zb * zb, axis=1, keepdims=True), Yvb)
                    vl_avg = self._val_loss(pv_avg, Yva, wva)
                    if not (np.isfinite(vl_avg) and vl_avg <= top_ckpts[0][0]):
                        self.p = top_ckpts[0][1]
            # Сохраняем полный опорный банк всего фолда X (<= max_bank, стратифицированный или недавний)
            if n > max_bank:
                if t_vals is not None and np.isfinite(t_vals).mean() >= 0.95:
                    ord_all = np.argsort(np.nan_to_num(t_vals, nan=-1e18), kind="mergesort")
                    k_rec = int(0.75 * max_bank)
                    k_old = max_bank - k_rec
                    older = ord_all[:-k_rec]
                    old_sel = older[np.linspace(0, len(older) - 1, min(k_old, len(older)), dtype=int)] if len(older) else np.array([], dtype=int)
                    b_idx = np.sort(np.concatenate([old_sel, ord_all[-k_rec:]]))
                else:
                    b_idx = np.sort(self.rng.choice(n, max_bank, replace=False))
                X_b, Y_b = X[b_idx], Y[b_idx]
            else:
                X_b, Y_b = X, Y
            self.Z_bank = self._encode_batched(X_b)
            if self.use_skip:
                self.Y_bank = (Y_b - (X_b @ self.p["Ws"] + self.p["bs"])).astype(np.float32)
            else:
                self.Y_bank = Y_b.astype(np.float32)
            self.sq_bank = np.sum(self.Z_bank * self.Z_bank, axis=1, keepdims=True)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Zq = self._encode_batched(X)
        pred = self._retrieve(Zq, self.Z_bank, self.sq_bank, self.Y_bank)
        if self.use_skip:
            pred = pred + (X @ self.p["Ws"] + self.p["bs"]).astype(np.float64)
        if self.loss_kind in ("l1", "huber", "mse"):
            return pred[:, 0].astype(np.float64)
        if self.loss_kind == "bce":
            p1 = np.clip(pred[:, 0], 1e-6, 1.0 - 1e-6)
            return np.column_stack([1.0 - p1, p1]).astype(np.float64)
        p = np.clip(pred, 1e-7, 1.0)
        return (p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)).astype(np.float64)


def fit_mnca(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float,
             seed: int = 0, name: str = "mnca", top_cols: list | None = None,
             max_cols: int = 80, loss_override: str | None = None) -> FitResult | None:
    """ModernNCA (ICLR 2025) на чистом NumPy: непараметрическая retrieval-нейросеть с PLE,
    каузальным/OOF High-Card TE, MRMR-дедупликацией и Stochastic Cold-Start ID-Dropout."""
    t0 = time.time()
    guard = _TimeGuard(time_limit)
    cols = [c for c in X.columns if c not in set(cfg.drop)]
    if plan.time_col is not None and spec.task_type == "regression":
        non_mono = [c for c in cols if c != plan.time_col and not str(c).endswith(("__ord", "__year"))]
        if len(non_mono) >= 5:
            cols = non_mono
    cols = _select_neural_cols(X, cols, top_cols, max_cols)
    n = len(X)
    if not cols or n < 100 or n > 600_000:
        return None
    cat_cols = [c for c in cols if isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == object or str(X[c].dtype) == "string"]
    num_cols = [c for c in cols if c not in cat_cols]
    X_in = X[cols].copy()
    Xt_in = Xt[cols].copy() if Xt is not None else None
    for c in cat_cols:
        X_in[c] = X_in[c].astype("string").fillna("__missing__").astype(str)
        if Xt_in is not None:
            Xt_in[c] = Xt_in[c].astype("string").fillna("__missing__").astype(str)
    for c in num_cols:
        X_in[c] = pd.to_numeric(X_in[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if Xt_in is not None:
            Xt_in[c] = pd.to_numeric(Xt_in[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    n_classes = len(spec.classes) if spec.task_type != "regression" else 1
    yt = transform_target(y, cfg.target_transform) if spec.task_type == "regression" else y
    tvals = X[plan.time_col].to_numpy(dtype=np.float64, copy=False) if plan.time_col and plan.time_col in X.columns else None
    use_mw = (spec.task_type == "regression" and spec.metric == "mape")
    w = sample_weights(y, spec.task_type, cfg, tvals, plan.row_weight, mape_weights=use_mw).astype(np.float32)
    y_lo = float(np.nanmin(y)) if spec.task_type == "regression" else None
    y_hi = float(np.nanmax(y)) if spec.task_type == "regression" else None
    if spec.task_type == "regression":
        loss_kind = loss_override or ("l1" if spec.metric in ("mae", "medae", "smape", "mape") else "mse")
        d_out = 1
    elif spec.task_type == "binary":
        loss_kind, d_out = "bce", 1
    else:
        loss_kind, d_out = "ce", n_classes

    max_fit_rows = 50_000 if n > 80_000 else 80_000

    def _cap_rows(tr_idx, ep_seed: int):
        if len(tr_idx) <= max_fit_rows:
            return tr_idx
        rng_s = np.random.default_rng(ep_seed)
        if spec.task_type != "regression":
            yv = yt[tr_idx].astype(int)
            parts = []
            for cls in np.unique(yv):
                ci = tr_idx[yv == cls]
                kt = max(1, int(round(max_fit_rows * len(ci) / len(tr_idx))))
                parts.append(rng_s.choice(ci, size=min(len(ci), kt), replace=False) if len(ci) > kt else ci)
            return np.sort(np.concatenate(parts))
        if tvals is not None:
            ord_t = np.argsort(np.nan_to_num(tvals[tr_idx], nan=-1e18), kind="mergesort")
            return np.sort(tr_idx[ord_t[-max_fit_rows:]])
        return np.sort(rng_s.choice(tr_idx, size=max_fit_rows, replace=False))

    def fit_one(df_tr, y_tr, w_tr, t_tr, ep_seed: int):
        pre = _NeuralPreprocessor(num_cols, cat_cols, spec.task_type, n_classes=n_classes,
                                  prep_mode="qt", use_ple=True, use_hc_te=True, id_dropout=0.05, seed=ep_seed)
        Z = pre.fit_transform(df_tr, y_tr, t_tr=t_tr)
        if Z.ndim != 2 or Z.shape[1] == 0:
            return None
        if spec.task_type == "regression":
            y_med = float(np.median(y_tr))
            y_sc = float(np.std(y_tr))
            if not np.isfinite(y_sc) or y_sc < 1e-6:
                y_sc = 1.0
            y_norm = ((y_tr - y_med) / y_sc).astype(np.float32)
        else:
            y_med, y_sc = 0.0, 1.0
            y_norm = y_tr.astype(np.float32) if spec.task_type == "binary" else y_tr.astype(np.int64)
        bs = 384 if len(df_tr) > 15_000 else int(min(256, max(48, len(df_tr) // 12)))
        max_ep = 18 if len(df_tr) > 40_000 else (28 if len(df_tr) > 15_000 else 36)
        pat = 6 if len(df_tr) > 40_000 else 8
        net = _NumpyModernNCA(Z.shape[1], d_out, loss_kind=loss_kind, hidden=96, emb_dim=48, seed=ep_seed)
        net.fit(Z, y_norm, w_tr, t_vals=t_tr, max_epochs=max_ep, batch_size=bs, patience=pat,
                guard=guard, n_jobs=n_jobs)
        return pre, net, y_med, y_sc

    def pred_one(bundle, df, chunk: int = 32_768):
        pre, net, y_med, y_sc = bundle
        parts = [net.predict(pre.transform(df.iloc[s:s + chunk])) for s in range(0, len(df), chunk)]
        p = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        if spec.task_type == "regression":
            return np.clip(inverse_target(p * y_sc + y_med, cfg.target_transform), y_lo, y_hi)
        return p

    shape = (n, n_classes) if spec.task_type != "regression" else (n,)
    oof = np.full(shape, np.nan)
    test, iters = [], []
    for k, (tr, va) in enumerate(plan.folds):
        if spec.task_type != "regression" and len(np.unique(yt[tr])) < 2:
            return None
        tr_use = _cap_rows(tr, seed + 17 * k)
        t_tr = tvals[tr_use] if tvals is not None else None
        bundle = fit_one(X_in.iloc[tr_use], yt[tr_use], w[tr_use], t_tr, seed + 17 * k)
        if bundle is None or bundle[1].n_iter_ < 1:
            return None
        oof[va] = pred_one(bundle, X_in.iloc[va])
        iters.append(int(bundle[1].n_iter_))
        if plan.mode == "cv" and Xt_in is not None:
            test.append(pred_one(bundle, Xt_in))
        if k == 0 and _too_slow(t0, plan, time_limit, name):
            return None
        if guard.expired() and k < len(plan.folds) - 1:
            log(f"{name}: время вышло на фолде {k + 1}/{len(plan.folds)}")
            return _finish(name, oof, None, plan, spec, y, iters, [], t0, cfg, cut=guard.cut)
    if plan.mode == "refit" and Xt_in is not None:
        all_idx = _cap_rows(np.arange(n), seed + 99)
        guard.deadline = max(guard.deadline, time.time() + max(20.0, 0.35 * time_limit))
        t_all = tvals[all_idx] if tvals is not None else None
        b1 = fit_one(X_in.iloc[all_idx], yt[all_idx], w[all_idx], t_all, seed + 99)
        min_ref_ep = max(2, int(0.3 * float(np.median(iters)))) if iters else 2
        if b1 is None or b1[1].n_iter_ < min_ref_ep:
            test = None
        else:
            test = pred_one(b1, Xt_in)
    return _finish(name, oof, test, plan, spec, y, iters, [], t0, cfg, cut=guard.cut)


class _NumpyTabM:
    """Pure-NumPy TabM (ICLR 2025 BatchEnsemble): K параллельных rank-1 адаптеров (R_k, S_k) поверх общих
    матриц весов W в едином батчевом OpenBLAS SGEMM (K*B, H) с независимым обучением каждой головы
    (mean_k L(y_hat_k, y)) и усреднением ансамбля на инференсе."""

    def __init__(self, d_in: int, d_out: int, loss_kind: str = "l1", k_ens: int = 4,
                 hidden: int = 128, h2: int = 64, dropout: float | None = None,
                 lr: float = 2.5e-3, wd: float = 1.5e-2, huber_delta: float = 0.35,
                 ema_decay: float = 0.985, topk_avg: int = 3, rank_lambda: float = 0.0, seed: int = 0):
        self.loss_kind = loss_kind
        self.d_out = int(d_out)
        self.k_ens = int(max(2, k_ens))
        self.dropout = float(dropout if dropout is not None else (0.14 if d_in >= 30 else 0.10))
        self.lr = float(lr)
        self.wd = float(wd)
        self.delta = float(huber_delta)
        self.ema_decay = float(ema_decay)
        self.topk_avg = int(topk_avg)
        self.rank_lambda = float(rank_lambda)
        self.rng = np.random.default_rng(seed)
        K = self.k_ens

        def _lin(a, b, sc: float = 1.0):
            lim = sc / np.sqrt(max(a, 1))
            return self.rng.uniform(-lim, lim, size=(a, b)).astype(np.float32)

        def _adp(k, d):
            return (1.0 + self.rng.normal(0.0, 0.08, size=(k, d))).astype(np.float32)

        self.p = {
            "W1": _lin(d_in, hidden), "R1": _adp(K, d_in), "S1": _adp(K, hidden), "b1": np.zeros((K, hidden), np.float32),
            "g1": np.ones(hidden, np.float32), "be1": np.zeros(hidden, np.float32),
            "Wr": _lin(hidden, hidden), "Rr": _adp(K, hidden), "Sr": _adp(K, hidden), "br": np.zeros((K, hidden), np.float32),
            "gr": np.ones(hidden, np.float32), "ber": np.zeros(hidden, np.float32),
            "Wv": _lin(hidden, hidden), "Rv": _adp(K, hidden), "Sv": _adp(K, hidden), "bv": np.zeros((K, hidden), np.float32),
            "W2": _lin(hidden, h2), "R2": _adp(K, hidden), "S2": _adp(K, h2), "b2": np.zeros((K, h2), np.float32),
            "g2": np.ones(h2, np.float32), "be2": np.zeros(h2, np.float32),
            "W3": self.rng.uniform(-1.0 / np.sqrt(max(h2, 1)), 1.0 / np.sqrt(max(h2, 1)), size=(K, h2, d_out)).astype(np.float32),
            "b3": np.zeros((K, d_out), np.float32),
            "Ws": _lin(d_in, d_out, sc=0.25),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step_t = 0
        self.n_iter_ = 0

    @staticmethod
    def _be_fwd(h: np.ndarray, W: np.ndarray, R: np.ndarray, S: np.ndarray, b: np.ndarray):
        # h: (K, B, Din) -> out: (K, B, Dout) через один плоский SGEMM
        K, B, Din = h.shape
        hR = h * R[:, None, :]
        u = (hR.reshape(K * B, Din) @ W).reshape(K, B, W.shape[1])
        z = u * S[:, None, :] + b[:, None, :]
        return z, (h, hR, u, W, R, S)

    @staticmethod
    def _be_bwd(dz: np.ndarray, cache):
        h, hR, u, W, R, S = cache
        K, B, Din = h.shape
        Dout = W.shape[1]
        db = dz.sum(axis=1)
        dS = np.sum(dz * u, axis=1)
        du = dz * S[:, None, :]
        dW = hR.reshape(K * B, Din).T @ du.reshape(K * B, Dout)
        dhR = (du.reshape(K * B, Dout) @ W.T).reshape(K, B, Din)
        dR = np.sum(dhR * h, axis=1)
        dh = dhR * R[:, None, :]
        return dh, dW, dR, dS, db

    def _forward(self, x_raw: np.ndarray, train: bool = False):
        p = self.p
        K = self.k_ens
        B, D = x_raw.shape
        x_k = np.broadcast_to(x_raw[None, :, :], (K, B, D))
        z1, c_be1 = self._be_fwd(x_k, p["W1"], p["R1"], p["S1"], p["b1"])
        n1_2d, c_n1 = _NumpyTabularResNet._ln_fwd(z1.reshape(K * B, -1), p["g1"], p["be1"])
        a1_2d, c_a1 = _NumpyTabularResNet._silu_fwd(n1_2d)
        a1 = a1_2d.reshape(K, B, -1)
        if train and self.dropout > 0:
            m1 = (self.rng.random(a1.shape, dtype=np.float32) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
            a1d = a1 * m1
        else:
            m1, a1d = None, a1
        zr, c_ber = self._be_fwd(a1d, p["Wr"], p["Rr"], p["Sr"], p["br"])
        nr_2d, c_nr = _NumpyTabularResNet._ln_fwd(zr.reshape(K * B, -1), p["gr"], p["ber"])
        ar_g_2d, c_ar = _NumpyTabularResNet._silu_fwd(nr_2d)
        ar_g = ar_g_2d.reshape(K, B, -1)
        vr, c_bev = self._be_fwd(a1d, p["Wv"], p["Rv"], p["Sv"], p["bv"])
        ar = ar_g * vr
        if train and self.dropout > 0:
            mr = (self.rng.random(ar.shape, dtype=np.float32) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
            h1 = a1d + ar * mr
        else:
            mr, h1 = None, a1d + ar
        z2, c_be2 = self._be_fwd(h1, p["W2"], p["R2"], p["S2"], p["b2"])
        n2_2d, c_n2 = _NumpyTabularResNet._ln_fwd(z2.reshape(K * B, -1), p["g2"], p["be2"])
        a2_2d, c_a2 = _NumpyTabularResNet._silu_fwd(n2_2d)
        a2 = a2_2d.reshape(K, B, -1)
        if train and self.dropout > 0:
            m2 = (self.rng.random(a2.shape, dtype=np.float32) >= self.dropout * 0.7).astype(np.float32) / (1.0 - self.dropout * 0.7)
            a2d = a2 * m2
        else:
            m2, a2d = None, a2
        skip = (x_raw @ p["Ws"])[None, :, :]
        out = np.matmul(a2d, p["W3"]) + p["b3"][:, None, :] + skip
        if not train:
            return out, None
        return out, (x_raw, c_be1, c_n1, c_a1, m1, c_ber, c_nr, c_ar, ar_g, c_bev, vr, mr, c_be2, c_n2, c_a2, m2, a2d)

    def _member_loss_grad(self, out_k: np.ndarray, y: np.ndarray, sw: np.ndarray):
        w = sw / max(float(sw.sum()), 1e-12)
        if self.loss_kind == "huber":
            diff = out_k[:, 0] - y
            ad = np.abs(diff)
            loss = float(np.sum(w * np.where(ad <= self.delta, 0.5 * diff * diff / self.delta, ad - 0.5 * self.delta)))
            g = np.where(ad <= self.delta, diff / self.delta, np.sign(diff)) * w
            return loss, g[:, None].astype(np.float32)
        if self.loss_kind == "l1":
            diff = out_k[:, 0] - y
            return float(np.sum(w * np.abs(diff))), (np.sign(diff) * w)[:, None].astype(np.float32)
        if self.loss_kind == "mse":
            diff = out_k[:, 0] - y
            return float(np.sum(w * 0.5 * diff * diff)), (diff * w)[:, None].astype(np.float32)
        if self.loss_kind == "bce":
            z = np.clip(out_k[:, 0], -20.0, 20.0)
            pr = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.sum(w * (np.logaddexp(0.0, z) - y * z)))
            g = (pr - y) * w
            if self.rank_lambda > 0.0:
                pi = np.flatnonzero(y > 0.5)[:64]
                ni = np.flatnonzero(y <= 0.5)[:256]
                if len(pi) >= 1 and len(ni) >= 1:
                    diff = z[pi][:, None] - z[ni][None, :]
                    loss += self.rank_lambda * float(np.mean(np.logaddexp(0.0, -diff)))
                    q = 1.0 / (1.0 + np.exp(np.clip(diff, -20.0, 20.0)))
                    sc = self.rank_lambda / float(len(pi) * len(ni))
                    g = g.copy()
                    g[pi] -= sc * q.sum(axis=1)
                    g[ni] += sc * q.sum(axis=0)
            return loss, g[:, None].astype(np.float32)
        z = out_k - np.max(out_k, axis=1, keepdims=True)
        ez = np.exp(np.clip(z, -30.0, 0.0))
        pr = ez / np.sum(ez, axis=1, keepdims=True)
        yi = y.astype(np.int64)
        loss = float(-np.sum(w * np.log(np.clip(pr[np.arange(len(yi)), yi], 1e-12, 1.0))))
        pr[np.arange(len(yi)), yi] -= 1.0
        return loss, (pr * w[:, None]).astype(np.float32)

    def _loss_grad(self, out: np.ndarray, y: np.ndarray, sw: np.ndarray):
        K = self.k_ens
        tot = 0.0
        dout = np.empty_like(out, dtype=np.float32)
        for k in range(K):
            lk, gk = self._member_loss_grad(out[k], y, sw)
            tot += lk
            dout[k] = gk / float(K)
        return tot / float(K), dout

    def _eval_ensemble_loss(self, Xva: np.ndarray, yva: np.ndarray, wva: np.ndarray) -> float:
        out, _ = self._forward(Xva, train=False)
        if self.loss_kind in ("l1", "huber", "mse"):
            mean_out = out.mean(axis=0)
            l, _ = self._member_loss_grad(mean_out, yva, wva)
            return l
        if self.loss_kind == "bce":
            p = (1.0 / (1.0 + np.exp(-np.clip(out[:, :, 0], -20.0, 20.0)))).mean(axis=0)
            pc = np.clip(p, 1e-6, 1.0 - 1e-6)
            w = wva / max(float(wva.sum()), 1e-12)
            return float(-np.sum(w * (yva * np.log(pc) + (1.0 - yva) * np.log(1.0 - pc))))
        z = out - np.max(out, axis=2, keepdims=True)
        ez = np.exp(np.clip(z, -30.0, 0.0))
        pr = (ez / np.sum(ez, axis=2, keepdims=True)).mean(axis=0)
        yi = yva.astype(np.int64)
        w = wva / max(float(wva.sum()), 1e-12)
        return float(-np.sum(w * np.log(np.clip(pr[np.arange(len(yi)), yi], 1e-12, 1.0))))

    def _backward(self, dout: np.ndarray, cache) -> dict:
        x_raw, c_be1, c_n1, c_a1, m1, c_ber, c_nr, c_ar, ar_g, c_bev, vr, mr, c_be2, c_n2, c_a2, m2, a2d = cache
        K, B, _ = dout.shape
        grads = {}
        grads["W3"] = np.matmul(np.transpose(a2d, (0, 2, 1)), dout)
        grads["b3"] = dout.sum(axis=1)
        grads["Ws"] = x_raw.T @ dout.sum(axis=0)
        da2d = np.matmul(dout, np.transpose(self.p["W3"], (0, 2, 1)))
        da2 = da2d * m2 if m2 is not None else da2d
        dn2 = _NumpyTabularResNet._silu_bwd(da2.reshape(K * B, -1), c_a2)
        dz2_2d, grads["g2"], grads["be2"] = _NumpyTabularResNet._ln_bwd(dn2, c_n2)
        dh1, grads["W2"], grads["R2"], grads["S2"], grads["b2"] = self._be_bwd(dz2_2d.reshape(K, B, -1), c_be2)
        dar = dh1 * mr if mr is not None else dh1
        dar_g = dar * vr
        dvr = dar * ar_g
        da1d_v, grads["Wv"], grads["Rv"], grads["Sv"], grads["bv"] = self._be_bwd(dvr, c_bev)
        dnr = _NumpyTabularResNet._silu_bwd(dar_g.reshape(K * B, -1), c_ar)
        dzr_2d, grads["gr"], grads["ber"] = _NumpyTabularResNet._ln_bwd(dnr, c_nr)
        da1d_r, grads["Wr"], grads["Rr"], grads["Sr"], grads["br"] = self._be_bwd(dzr_2d.reshape(K, B, -1), c_ber)
        da1d = dh1 + da1d_r + da1d_v
        da1 = da1d * m1 if m1 is not None else da1d
        dn1 = _NumpyTabularResNet._silu_bwd(da1.reshape(K * B, -1), c_a1)
        dz1_2d, grads["g1"], grads["be1"] = _NumpyTabularResNet._ln_bwd(dn1, c_n1)
        _, grads["W1"], grads["R1"], grads["S1"], grads["b1"] = self._be_bwd(dz1_2d.reshape(K, B, -1), c_be1)
        return grads

    def fit(self, X: np.ndarray, y: np.ndarray, sw: np.ndarray, max_epochs: int = 45,
            batch_size: int = 256, patience: int = 9, guard: _TimeGuard | None = None, n_jobs: int = 4):
        try:
            from threadpoolctl import threadpool_limits
            ctx = threadpool_limits(limits=min(4, max(1, n_jobs)))
        except Exception:
            from contextlib import nullcontext
            ctx = nullcontext()

        n = len(X)
        n_va = max(32, min(int(0.1 * n), 4000))
        if n < 160:
            n_va = max(16, int(0.15 * n))
        if self.loss_kind in ("bce", "ce"):
            yi = y.astype(np.int64)
            va_parts, tr_parts = [], []
            frac = n_va / max(float(n), 1.0)
            for cls in np.unique(yi):
                ci = np.flatnonzero(yi == cls)
                self.rng.shuffle(ci)
                kv = max(1, min(len(ci) - 1, int(round(len(ci) * frac)))) if len(ci) >= 2 else 0
                va_parts.append(ci[:kv]); tr_parts.append(ci[kv:])
            va_i = np.concatenate(va_parts) if va_parts else np.array([], dtype=np.int64)
            tr_i = np.concatenate(tr_parts) if tr_parts else np.arange(n, dtype=np.int64)
            if len(va_i) < 8 or len(tr_i) < 16:
                idx = self.rng.permutation(n); va_i, tr_i = idx[:n_va], idx[n_va:]
        else:
            idx = self.rng.permutation(n)
            va_i, tr_i = idx[:n_va], idx[n_va:]
        Xtr, ytr, wtr = X[tr_i], y[tr_i], sw[tr_i]
        Xva, yva, wva = X[va_i], y[va_i], sw[va_i]
        best_val = float("inf")
        top_ckpts = []
        ema_p = {k: v.copy() for k, v in self.p.items()} if self.ema_decay > 0 else None
        no_imp = 0

        with ctx:
            for ep in range(max_epochs):
                if guard is not None and guard.stop_training():
                    break
                warm = min(1.0, (ep + 1) / 3.0)
                cos_f = 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * ep / max(max_epochs, 1)))
                lr_ep = self.lr * warm * cos_f
                perm = self.rng.permutation(len(Xtr))
                for s in range(0, len(Xtr), batch_size):
                    bi = perm[s:s + batch_size]
                    out, cache = self._forward(Xtr[bi], train=True)
                    _, dout = self._loss_grad(out, ytr[bi], wtr[bi])
                    grads = self._backward(dout, cache)
                    self.step_t += 1
                    b1c = 1.0 - 0.9 ** self.step_t
                    b2c = 1.0 - 0.999 ** self.step_t
                    for k, g in grads.items():
                        g = np.clip(g, -5.0, 5.0)
                        self.m[k] = 0.9 * self.m[k] + 0.1 * g
                        self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
                        m_hat = self.m[k] / b1c
                        v_hat = self.v[k] / b2c
                        if k.startswith("W"):
                            self.p[k] *= (1.0 - lr_ep * self.wd)
                        self.p[k] -= lr_ep * m_hat / (np.sqrt(v_hat) + 1e-8)
                    if ema_p is not None:
                        d_ema = min(self.ema_decay, 1.0 - 1.0 / (self.step_t + 10.0))
                        for k in self.p:
                            ema_p[k] = d_ema * ema_p[k] + (1.0 - d_ema) * self.p[k]
                self.n_iter_ = ep + 1
                if ema_p is not None and ep >= 2:
                    raw_p = self.p; self.p = ema_p
                    vl = self._eval_ensemble_loss(Xva, yva, wva)
                    eval_p = ema_p; self.p = raw_p
                else:
                    vl = self._eval_ensemble_loss(Xva, yva, wva)
                    eval_p = self.p
                if np.isfinite(vl):
                    if len(top_ckpts) < self.topk_avg or vl < top_ckpts[-1][0]:
                        top_ckpts.append((vl, {k: v.copy() for k, v in eval_p.items()}))
                        top_ckpts.sort(key=lambda c: c[0])
                        if len(top_ckpts) > self.topk_avg:
                            top_ckpts.pop()
                    if vl < best_val - 1e-6:
                        best_val = vl; no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break
            if top_ckpts:
                if len(top_ckpts) == 1:
                    self.p = top_ckpts[0][1]
                else:
                    self.p = {k: sum(c[1][k] for c in top_ckpts) / len(top_ckpts) for k in self.p}
                    vl_avg = self._eval_ensemble_loss(Xva, yva, wva)
                    if not (np.isfinite(vl_avg) and vl_avg <= top_ckpts[0][0]):
                        self.p = top_ckpts[0][1]
        return self

    def predict(self, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        n = len(X)
        parts = []
        for s in range(0, n, batch_size):
            out, _ = self._forward(X[s:s + batch_size], train=False)
            if self.loss_kind in ("l1", "huber", "mse"):
                parts.append(out[:, :, 0].mean(axis=0).astype(np.float64))
            elif self.loss_kind == "bce":
                p1 = (1.0 / (1.0 + np.exp(-np.clip(out[:, :, 0], -20.0, 20.0)))).mean(axis=0)
                parts.append(np.column_stack([1.0 - p1, p1]).astype(np.float64))
            else:
                z = out - np.max(out, axis=2, keepdims=True)
                ez = np.exp(np.clip(z, -30.0, 0.0))
                parts.append((ez / np.sum(ez, axis=2, keepdims=True)).mean(axis=0).astype(np.float64))
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


class _NumpyDCNv2:
    """Pure-NumPy DCN-v2 (Low-Rank Cross-Network + Deep SwiGLU): 2 явных низкоранговых кросс-слоя
    x_{l+1} = x_0 * ((x_l @ U_l) @ V_l + b_l) + x_l параллельно с глубокой веткой — захватывает
    мультипликативные взаимодействия 2-3 порядка."""

    def __init__(self, d_in: int, d_out: int, loss_kind: str = "l1", rank: int = 24,
                 hidden: int = 128, h2: int = 64, dropout: float | None = None,
                 lr: float = 2.5e-3, wd: float = 1.5e-2, huber_delta: float = 0.35,
                 ema_decay: float = 0.985, topk_avg: int = 3, rank_lambda: float = 0.0, seed: int = 0):
        self.loss_kind = loss_kind
        self.d_out = int(d_out)
        self.dropout = float(dropout if dropout is not None else (0.14 if d_in >= 30 else 0.10))
        self.lr = float(lr)
        self.wd = float(wd)
        self.delta = float(huber_delta)
        self.ema_decay = float(ema_decay)
        self.topk_avg = int(topk_avg)
        self.rank_lambda = float(rank_lambda)
        self.rng = np.random.default_rng(seed)
        r = int(min(rank, max(8, d_in // 2)))

        def _lin(a, b, sc: float = 1.0):
            lim = sc / np.sqrt(max(a, 1))
            return self.rng.uniform(-lim, lim, size=(a, b)).astype(np.float32)

        self.p = {
            "s_in": np.ones(d_in, np.float32),
            "U1": _lin(d_in, r, sc=0.5), "V1": _lin(r, d_in, sc=0.5), "bc1": np.zeros(d_in, np.float32),
            "U2": _lin(d_in, r, sc=0.5), "V2": _lin(r, d_in, sc=0.5), "bc2": np.zeros(d_in, np.float32),
            "gc": np.ones(d_in, np.float32), "bec": np.zeros(d_in, np.float32),
            "W1": _lin(d_in, hidden), "b1": np.zeros(hidden, np.float32),
            "g1": np.ones(hidden, np.float32), "be1": np.zeros(hidden, np.float32),
            "W2": _lin(hidden, h2), "b2": np.zeros(h2, np.float32),
            "g2": np.ones(h2, np.float32), "be2": np.zeros(h2, np.float32),
            "W3": _lin(h2, d_out), "Wc": _lin(d_in, d_out, sc=0.25), "b3": np.zeros(d_out, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step_t = 0
        self.n_iter_ = 0

    def _forward(self, x_raw: np.ndarray, train: bool = False):
        p = self.p
        x0 = x_raw * p["s_in"]
        # Cross branch (2 low-rank layers)
        t1 = x0 @ p["U1"]
        q1 = t1 @ p["V1"] + p["bc1"]
        c1 = x0 * q1 + x0
        t2 = c1 @ p["U2"]
        q2 = t2 @ p["V2"] + p["bc2"]
        c2 = x0 * q2 + c1
        cn, c_nc = _NumpyTabularResNet._ln_fwd(c2, p["gc"], p["bec"])
        # Deep branch
        z1 = x0 @ p["W1"] + p["b1"]
        n1, c_n1 = _NumpyTabularResNet._ln_fwd(z1, p["g1"], p["be1"])
        a1, c_a1 = _NumpyTabularResNet._silu_fwd(n1)
        if train and self.dropout > 0:
            m1 = (self.rng.random(a1.shape, dtype=np.float32) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
            a1d = a1 * m1
        else:
            m1, a1d = None, a1
        z2 = a1d @ p["W2"] + p["b2"]
        n2, c_n2 = _NumpyTabularResNet._ln_fwd(z2, p["g2"], p["be2"])
        a2, c_a2 = _NumpyTabularResNet._silu_fwd(n2)
        if train and self.dropout > 0:
            m2 = (self.rng.random(a2.shape, dtype=np.float32) >= self.dropout * 0.7).astype(np.float32) / (1.0 - self.dropout * 0.7)
            a2d = a2 * m2
        else:
            m2, a2d = None, a2
        out = a2d @ p["W3"] + cn @ p["Wc"] + p["b3"]
        if not train:
            return out, None
        return out, (x_raw, x0, t1, q1, c1, t2, q2, cn, c_nc, c_n1, c_a1, m1, a1d, c_n2, c_a2, m2, a2d)

    def _loss_grad(self, out: np.ndarray, y: np.ndarray, sw: np.ndarray):
        return _NumpyTabularResNet._loss_grad(self, out, y, sw)

    def _backward(self, dout: np.ndarray, cache) -> dict:
        x_raw, x0, t1, q1, c1, t2, q2, cn, c_nc, c_n1, c_a1, m1, a1d, c_n2, c_a2, m2, a2d = cache
        p = self.p
        grads = {}
        grads["W3"] = a2d.T @ dout
        grads["Wc"] = cn.T @ dout
        grads["b3"] = dout.sum(axis=0)
        # Deep backward
        da2d = dout @ p["W3"].T
        da2 = da2d * m2 if m2 is not None else da2d
        dn2 = _NumpyTabularResNet._silu_bwd(da2, c_a2)
        dz2, grads["g2"], grads["be2"] = _NumpyTabularResNet._ln_bwd(dn2, c_n2)
        grads["W2"] = a1d.T @ dz2
        grads["b2"] = dz2.sum(axis=0)
        da1d = dz2 @ p["W2"].T
        da1 = da1d * m1 if m1 is not None else da1d
        dn1 = _NumpyTabularResNet._silu_bwd(da1, c_a1)
        dz1, grads["g1"], grads["be1"] = _NumpyTabularResNet._ln_bwd(dn1, c_n1)
        grads["W1"] = x0.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        dx0 = dz1 @ p["W1"].T
        # Cross backward
        dcn = dout @ p["Wc"].T
        dc2, grads["gc"], grads["bec"] = _NumpyTabularResNet._ln_bwd(dcn, c_nc)
        dq2 = dc2 * x0
        dx0 = dx0 + dc2 * q2
        dc1 = dc2 + (dq2 @ p["V2"].T) @ p["U2"].T
        grads["V2"] = t2.T @ dq2
        grads["bc2"] = dq2.sum(axis=0)
        grads["U2"] = c1.T @ (dq2 @ p["V2"].T)
        dq1 = dc1 * x0
        dx0 = dx0 + dc1 * (q1 + 1.0) + (dq1 @ p["V1"].T) @ p["U1"].T
        grads["V1"] = t1.T @ dq1
        grads["bc1"] = dq1.sum(axis=0)
        grads["U1"] = x0.T @ (dq1 @ p["V1"].T)
        grads["s_in"] = np.sum(dx0 * x_raw, axis=0)
        return grads

    def fit(self, X: np.ndarray, y: np.ndarray, sw: np.ndarray, max_epochs: int = 50,
            batch_size: int = 256, patience: int = 10, guard: _TimeGuard | None = None, n_jobs: int = 4):
        try:
            from threadpoolctl import threadpool_limits
            ctx = threadpool_limits(limits=min(4, max(1, n_jobs)))
        except Exception:
            from contextlib import nullcontext
            ctx = nullcontext()

        n = len(X)
        n_va = max(32, min(int(0.1 * n), 5000))
        if n < 160:
            n_va = max(16, int(0.15 * n))
        if self.loss_kind in ("bce", "ce"):
            yi = y.astype(np.int64)
            va_parts, tr_parts = [], []
            frac = n_va / max(float(n), 1.0)
            for cls in np.unique(yi):
                ci = np.flatnonzero(yi == cls)
                self.rng.shuffle(ci)
                kv = max(1, min(len(ci) - 1, int(round(len(ci) * frac)))) if len(ci) >= 2 else 0
                va_parts.append(ci[:kv]); tr_parts.append(ci[kv:])
            va_i = np.concatenate(va_parts) if va_parts else np.array([], dtype=np.int64)
            tr_i = np.concatenate(tr_parts) if tr_parts else np.arange(n, dtype=np.int64)
            if len(va_i) < 8 or len(tr_i) < 16:
                idx = self.rng.permutation(n); va_i, tr_i = idx[:n_va], idx[n_va:]
        else:
            idx = self.rng.permutation(n)
            va_i, tr_i = idx[:n_va], idx[n_va:]
        Xtr, ytr, wtr = X[tr_i], y[tr_i], sw[tr_i]
        Xva, yva, wva = X[va_i], y[va_i], sw[va_i]
        best_val = float("inf")
        top_ckpts = []
        ema_p = {k: v.copy() for k, v in self.p.items()} if self.ema_decay > 0 else None
        no_imp = 0

        with ctx:
            for ep in range(max_epochs):
                if guard is not None and guard.stop_training():
                    break
                warm = min(1.0, (ep + 1) / 3.0)
                cos_f = 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * ep / max(max_epochs, 1)))
                lr_ep = self.lr * warm * cos_f
                perm = self.rng.permutation(len(Xtr))
                for s in range(0, len(Xtr), batch_size):
                    bi = perm[s:s + batch_size]
                    out, cache = self._forward(Xtr[bi], train=True)
                    _, dout = self._loss_grad(out, ytr[bi], wtr[bi])
                    grads = self._backward(dout, cache)
                    self.step_t += 1
                    b1c = 1.0 - 0.9 ** self.step_t
                    b2c = 1.0 - 0.999 ** self.step_t
                    for k, g in grads.items():
                        g = np.clip(g, -5.0, 5.0)
                        self.m[k] = 0.9 * self.m[k] + 0.1 * g
                        self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
                        m_hat = self.m[k] / b1c
                        v_hat = self.v[k] / b2c
                        if k.startswith(("W", "U", "V")):
                            self.p[k] *= (1.0 - lr_ep * self.wd)
                        self.p[k] -= lr_ep * m_hat / (np.sqrt(v_hat) + 1e-8)
                    if ema_p is not None:
                        d_ema = min(self.ema_decay, 1.0 - 1.0 / (self.step_t + 10.0))
                        for k in self.p:
                            ema_p[k] = d_ema * ema_p[k] + (1.0 - d_ema) * self.p[k]
                self.n_iter_ = ep + 1
                if ema_p is not None and ep >= 2:
                    raw_p = self.p; self.p = ema_p
                    vo, _ = self._forward(Xva, train=False)
                    vl, _ = self._loss_grad(vo, yva, wva)
                    eval_p = ema_p; self.p = raw_p
                else:
                    vo, _ = self._forward(Xva, train=False)
                    vl, _ = self._loss_grad(vo, yva, wva)
                    eval_p = self.p
                if np.isfinite(vl):
                    if len(top_ckpts) < self.topk_avg or vl < top_ckpts[-1][0]:
                        top_ckpts.append((vl, {k: v.copy() for k, v in eval_p.items()}))
                        top_ckpts.sort(key=lambda c: c[0])
                        if len(top_ckpts) > self.topk_avg:
                            top_ckpts.pop()
                    if vl < best_val - 1e-6:
                        best_val = vl; no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break
            if top_ckpts:
                if len(top_ckpts) == 1:
                    self.p = top_ckpts[0][1]
                else:
                    self.p = {k: sum(c[1][k] for c in top_ckpts) / len(top_ckpts) for k in self.p}
                    vo_a, _ = self._forward(Xva, train=False)
                    vl_a, _ = self._loss_grad(vo_a, yva, wva)
                    if not (np.isfinite(vl_a) and vl_a <= top_ckpts[0][0]):
                        self.p = top_ckpts[0][1]
        return self

    def predict(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        return _NumpyTabularResNet.predict(self, X, batch_size=batch_size)


def _fit_deep_tabular(arch: str, X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float,
                      seed: int = 0, name: str = "tabm", top_cols: list | None = None, max_cols: int = 90,
                      prep_mode: str = "qt", use_ple: bool = True, use_hc_te: bool = True,
                      loss_override: str | None = None, k_ens: int = 4) -> FitResult | None:
    """Общий раннер для новых глубоких NumPy-архитектур (TabM BatchEnsemble и DCN-v2) с MRMR-дедупликацией,
    PLE, каузальным/OOF High-Card TE, Stochastic Cold-Start ID-Dropout и строгим контролем дедлайнов."""
    t0 = time.time()
    guard = _TimeGuard(time_limit)
    cols = [c for c in X.columns if c not in set(cfg.drop)]
    if plan.time_col is not None and spec.task_type == "regression":
        non_mono = [c for c in cols if c != plan.time_col and not str(c).endswith(("__ord", "__year"))]
        if len(non_mono) >= 5:
            cols = non_mono
    cols = _select_neural_cols(X, cols, top_cols, max_cols)
    n = len(X)
    if not cols or n < 100 or n > 800_000:
        return None
    cat_cols = [c for c in cols if isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == object or str(X[c].dtype) == "string"]
    num_cols = [c for c in cols if c not in cat_cols]
    X_in = X[cols].copy()
    Xt_in = Xt[cols].copy() if Xt is not None else None
    for c in cat_cols:
        X_in[c] = X_in[c].astype("string").fillna("__missing__").astype(str)
        if Xt_in is not None:
            Xt_in[c] = Xt_in[c].astype("string").fillna("__missing__").astype(str)
    for c in num_cols:
        X_in[c] = pd.to_numeric(X_in[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if Xt_in is not None:
            Xt_in[c] = pd.to_numeric(Xt_in[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    n_classes = len(spec.classes) if spec.task_type != "regression" else 1
    yt = transform_target(y, cfg.target_transform) if spec.task_type == "regression" else y
    tvals = X[plan.time_col].to_numpy(dtype=np.float64, copy=False) if plan.time_col and plan.time_col in X.columns else None
    use_mw = (spec.task_type == "regression" and spec.metric == "mape")
    w = sample_weights(y, spec.task_type, cfg, tvals, plan.row_weight, mape_weights=use_mw).astype(np.float32)
    y_lo = float(np.nanmin(y)) if spec.task_type == "regression" else None
    y_hi = float(np.nanmax(y)) if spec.task_type == "regression" else None
    if spec.task_type == "regression":
        loss_kind = loss_override or ("l1" if spec.metric in ("mae", "medae", "smape", "mape") else "mse")
        d_out = 1
    elif spec.task_type == "binary":
        loss_kind, d_out = "bce", 1
    else:
        loss_kind, d_out = "ce", n_classes

    max_fit_rows = 45_000 if (arch == "tabm" and n > 90_000) else (80_000 if n > 120_000 else 120_000)

    def _cap_rows(tr_idx, ep_seed: int):
        if len(tr_idx) <= max_fit_rows:
            return tr_idx
        rng_s = np.random.default_rng(ep_seed)
        if spec.task_type != "regression":
            yv = yt[tr_idx].astype(int)
            parts = []
            for cls in np.unique(yv):
                ci = tr_idx[yv == cls]
                kt = max(1, int(round(max_fit_rows * len(ci) / len(tr_idx))))
                parts.append(rng_s.choice(ci, size=min(len(ci), kt), replace=False) if len(ci) > kt else ci)
            return np.sort(np.concatenate(parts))
        if tvals is not None:
            ord_t = np.argsort(np.nan_to_num(tvals[tr_idx], nan=-1e18), kind="mergesort")
            return np.sort(tr_idx[ord_t[-max_fit_rows:]])
        return np.sort(rng_s.choice(tr_idx, size=max_fit_rows, replace=False))

    rl = 0.25 if (spec.task_type == "binary" and spec.metric in ("average_precision", "roc_auc")) else 0.0

    def fit_one(df_tr, y_tr, w_tr, t_tr, ep_seed: int):
        pre = _NeuralPreprocessor(num_cols, cat_cols, spec.task_type, n_classes=n_classes,
                                  prep_mode=prep_mode, use_ple=use_ple, use_hc_te=use_hc_te,
                                  id_dropout=0.05, seed=ep_seed)
        Z = pre.fit_transform(df_tr, y_tr, t_tr=t_tr)
        if Z.ndim != 2 or Z.shape[1] == 0:
            return None
        if spec.task_type == "regression":
            y_med = float(np.median(y_tr))
            y_sc = float(np.std(y_tr))
            if not np.isfinite(y_sc) or y_sc < 1e-6:
                y_sc = 1.0
            y_norm = ((y_tr - y_med) / y_sc).astype(np.float32)
        else:
            y_med, y_sc = 0.0, 1.0
            y_norm = y_tr.astype(np.float32) if spec.task_type == "binary" else y_tr.astype(np.int64)
        bs = (768 if arch == "tabm" else 512) if len(df_tr) > 40_000 else int(min(256, max(32, len(df_tr) // 25)))
        if arch == "tabm":
            ke = min(4, k_ens)
            max_ep = 20 if len(df_tr) > 40_000 else (30 if len(df_tr) > 15_000 else 40)
            pat = 6 if len(df_tr) > 40_000 else 8
            net = _NumpyTabM(Z.shape[1], d_out, loss_kind=loss_kind, k_ens=ke, hidden=96, h2=48, rank_lambda=rl, seed=ep_seed)
        else:
            max_ep = 22 if len(df_tr) > 50_000 else (36 if len(df_tr) > 25_000 else 48)
            pat = 7 if len(df_tr) > 50_000 else 9
            net = _NumpyDCNv2(Z.shape[1], d_out, loss_kind=loss_kind, rank_lambda=rl, seed=ep_seed)
        net.fit(Z, y_norm, w_tr, max_epochs=max_ep, batch_size=bs, patience=pat, guard=guard, n_jobs=n_jobs)
        return pre, net, y_med, y_sc

    def pred_one(bundle, df, chunk: int = 32_768):
        pre, net, y_med, y_sc = bundle
        parts = [net.predict(pre.transform(df.iloc[s:s + chunk])) for s in range(0, len(df), chunk)]
        p = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        if spec.task_type == "regression":
            return np.clip(inverse_target(p * y_sc + y_med, cfg.target_transform), y_lo, y_hi)
        return p

    shape = (n, n_classes) if spec.task_type != "regression" else (n,)
    oof = np.full(shape, np.nan)
    test, iters = [], []
    for k, (tr, va) in enumerate(plan.folds):
        if spec.task_type != "regression" and len(np.unique(yt[tr])) < 2:
            return None
        tr_use = _cap_rows(tr, seed + 17 * k)
        t_tr = tvals[tr_use] if tvals is not None else None
        bundle = fit_one(X_in.iloc[tr_use], yt[tr_use], w[tr_use], t_tr, seed + 17 * k)
        if bundle is None or bundle[1].n_iter_ < 1:
            return None
        oof[va] = pred_one(bundle, X_in.iloc[va])
        iters.append(int(bundle[1].n_iter_))
        if plan.mode == "cv" and Xt_in is not None:
            test.append(pred_one(bundle, Xt_in))
        if k == 0 and _too_slow(t0, plan, time_limit, name):
            return None
        if guard.expired() and k < len(plan.folds) - 1:
            log(f"{name}: время вышло на фолде {k + 1}/{len(plan.folds)}")
            return _finish(name, oof, None, plan, spec, y, iters, [], t0, cfg, cut=guard.cut)
    if plan.mode == "refit" and Xt_in is not None:
        all_idx = _cap_rows(np.arange(n), seed + 99)
        guard.deadline = max(guard.deadline, time.time() + max(25.0, 0.40 * time_limit))
        t_all = tvals[all_idx] if tvals is not None else None
        b1 = fit_one(X_in.iloc[all_idx], yt[all_idx], w[all_idx], t_all, seed + 99)
        min_ref_ep = max(2, int(0.3 * float(np.median(iters)))) if iters else 2
        if b1 is None or b1[1].n_iter_ < min_ref_ep:
            test = None
        else:
            test = pred_one(b1, Xt_in)
    return _finish(name, oof, test, plan, spec, y, iters, [], t0, cfg, cut=guard.cut)


def fit_tabm(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float,
             seed: int = 0, name: str = "tabm", top_cols: list | None = None, max_cols: int = 90,
             prep_mode: str = "qt", loss_override: str | None = None, k_ens: int = 4) -> FitResult | None:
    return _fit_deep_tabular("tabm", X, y, Xt, plan, spec, cfg, n_jobs, time_limit, seed=seed, name=name,
                             top_cols=top_cols, max_cols=max_cols, prep_mode=prep_mode,
                             loss_override=loss_override, k_ens=k_ens)


def fit_dcn(X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, n_jobs: int, time_limit: float,
            seed: int = 0, name: str = "dcn", top_cols: list | None = None, max_cols: int = 90,
            prep_mode: str = "qt", loss_override: str | None = None) -> FitResult | None:
    return _fit_deep_tabular("dcn", X, y, Xt, plan, spec, cfg, n_jobs, time_limit, seed=seed, name=name,
                             top_cols=top_cols, max_cols=max_cols, prep_mode=prep_mode,
                             loss_override=loss_override)


def fit_ordinal_reg(base_fn, X, y, Xt, plan: FoldPlan, spec, cfg: ModelConfig, *args, **kwargs) -> FitResult | None:
    """Гибридная ординальная регрессия для QWK: обучает базовый регрессор на индексах классов 0..K-1,
    переводит непрерывный прогноз mu(x) в калиброванную матрицу вероятностей P(y=k|mu) с OOF-подбором sigma,
    чтобы модель бесшовно блендилась и стекалась с мультиклассовыми классификаторами."""
    import dataclasses
    from ag_metrics import _fast_qwk

    n_classes = len(spec.classes)
    if spec.task_type != "multiclass" or n_classes < 3 or n_classes > 25:
        return None
    spec_reg = dataclasses.replace(spec, task_type="regression", metric="rmse")
    cfg_ord = ModelConfig(**{**cfg.to_dict(), "class_weight_power": 0.0, "target_transform": "none",
                             "objective_variant": None})
    r = base_fn(X, np.asarray(y, dtype=float), Xt, plan, spec_reg, cfg_ord, *args, **kwargs)
    if r is None or r.test is None:
        return None
    mu_oof = np.clip(np.asarray(r.oof, dtype=float), 0.0, float(n_classes - 1))
    mu_test = np.clip(np.asarray(r.test, dtype=float), 0.0, float(n_classes - 1))
    ks = np.arange(n_classes, dtype=float)[None, :]
    mids = np.arange(n_classes - 1, dtype=float) + 0.5
    mask = plan.oof_mask & np.isfinite(mu_oof)
    if not mask.any():
        return None

    def _to_proba(mu_vec, sig: float):
        d2 = -0.5 * ((ks - mu_vec[:, None]) / sig) ** 2
        d2 = d2 - np.max(d2, axis=1, keepdims=True)
        e = np.exp(np.clip(d2, -40.0, 0.0))
        return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)

    best_sig, best_q = 0.6, -2.0
    yi = np.asarray(y, dtype=np.int64)[mask]
    for sig in (0.35, 0.5, 0.7, 1.0, 1.4):
        p_try = _to_proba(mu_oof[mask], sig)
        q_try = _fast_qwk(yi, np.digitize(p_try @ np.arange(n_classes, dtype=float), mids), n_classes)
        if q_try > best_q:
            best_q, best_sig = q_try, sig

    oof_p = np.full((len(y), n_classes), np.nan, dtype=float)
    valid = np.isfinite(mu_oof)
    oof_p[valid] = _to_proba(mu_oof[valid], best_sig)
    test_p = _to_proba(mu_test, best_sig)
    s_oof = oof_score(spec.metric, spec.task_type, y, oof_p, plan=plan, mask=plan.oof_mask)
    fs = fold_scores(spec.metric, spec.task_type, y, oof_p, plan.folds)
    return FitResult(name=r.name, oof=oof_p, test=test_p, score=s_oof, fold_scores=fs,
                     iters=r.iters, importance=r.importance, seconds=r.seconds,
                     config={**r.config, "ordinal_reg": True, "sigma": best_sig})


def safe_fit(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception:
        log_exc(getattr(fn, "__name__", "fit"))
        return None


def adversarial_scores(X: pd.DataFrame, Xt: pd.DataFrame, n_jobs: int, max_rows: int = 200_000, max_cols: int = 350):
    """Adversarial validation: насколько train отличается от test.

    Возвращает OOF-вероятность «строка похожа на тест» для каждой строки train, ROC-AUC классификатора
    train/test (0.5 — неразличимы) и самые «сдвинутые» признаки.
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    n = len(X)
    cols = list(X.columns)
    if len(cols) > max_cols:
        # На сверхшироких таблицах (500–5000 колонок) берём самые вариативные/плотные признаки
        keep = [c for c in cols if str(c).startswith("row__") or str(c).endswith("__ord")]
        rest = [c for c in cols if c not in set(keep)]
        step = max(1, len(rest) // max(1, max_cols - len(keep)))
        cols = (keep + rest[::step])[:max_cols]
    A = pd.concat([X[cols], Xt[cols]], ignore_index=True)
    lab = np.r_[np.zeros(n), np.ones(len(Xt))]
    params = {"objective": "binary", "learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 50,
              "feature_fraction": 0.7 if len(cols) <= 250 else 0.4, "bagging_fraction": 0.8, "bagging_freq": 1,
              "verbose": -1, "num_threads": n_jobs, "seed": 0}
    rng = np.random.default_rng(0)
    pred = np.zeros(len(A))
    imp = pd.Series(0.0, index=A.columns)
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=0).split(np.zeros(len(A)), lab):
        if len(tr) > max_rows:
            tr = rng.choice(tr, max_rows, replace=False)
        m = lgb.train(params, lgb.Dataset(A.iloc[tr], lab[tr]), 200)
        pred[va] = m.predict(A.iloc[va])
        imp += pd.Series(m.feature_importance("gain"), index=A.columns)
    auc = float(roc_auc_score(lab, pred))
    top = list(imp.sort_values(ascending=False).index[:6])
    return pred[:n], auc, top
