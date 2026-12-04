"""P3：历史基线 / Ridge / Lasso；--demo 是手工模拟预测，不会训练模型。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, log_loss

from p5_validation_evaluation import PRED_COLUMNS

ROOT = Path(__file__).resolve().parent
PREDICTION_COLUMNS = PRED_COLUMNS.copy()
KEY = ["asset", "timestamp", "horizon"]
HORIZONS = [5, 15, 30]
MODES = ["per_asset", "pooled", "pooled_id"]
EPS = 1e-8
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000]
LASSO_ALPHAS = [0.0001, 0.001, 0.01, 0.1]
LOGISTIC_CS = [0.01, 0.1, 1, 10]
#
N_SPLITS = 3

#1.
def load_data(features_path, splits_path):

    features = pd.read_csv(features_path)
    splits = pd.read_csv(splits_path)

    for df in [features, splits]:
        df["asset"] = df["asset"].astype(str)
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], utc=True)
        df["horizon"] = df["horizon"].astype(int)

    features["target_end"] = pd.to_datetime(
        features["target_end"], utc=True)

feature_cols = [
        col for col in features.columns
        if col.startswith("x_")
        and pd.api.types.is_numeric_dtype(features[col])]

    if not feature_cols:
        raise ValueError("No numeric x_ features found.")

    features[feature_cols] = features[feature_cols].replace(
        [np.inf, -np.inf], np.nan)

    if features.duplicated(KEY).any():
        raise ValueError("Duplicate keys in features.csv.")

    fold_col = next(
        (c for c in ["fold", "fold_id", "split_id"]
         if c in splits.columns),
        None)

    split_col = next(
        (c for c in ["split", "role", "subset", "partition"]
         if c in splits.columns),
        None)

    if fold_col is None or split_col is None:
        raise ValueError(
            "Cannot identify fold or split column in P5.")

    experiment_cols = [
        c for c in [
            "experiment",
            "scheme",
            "split_type",
            "heldout_asset",
            "held_out_asset",
            "test_asset"]
        
        if c in splits.columns]

    group_cols = experiment_cols + [fold_col]

    if splits.duplicated(KEY + group_cols).any():
        raise ValueError("Duplicate keys within a P5 fold.")

    data = splits.merge(
        features,
        on=KEY,
        how="left",
        validate="many_to_one",
        indicator=True)

    if (data["_merge"] != "both").any():
        raise ValueError(
            "Some P5 split keys do not match P2 features.")

    data = data.drop(columns="_merge")
    data["_role"] = (
        data[split_col]
        .astype(str)
        .str.lower()
        .replace({
            "training": "train",
            "validation": "val",
            "valid": "val",
            "testing": "test",
            "final_test": "test",
            "holdout": "test"
        }))

    if not data["_role"].isin(["train", "val", "test"]).all():
        raise ValueError("Unknown P5 split labels.")

    label_cols = ["rv", "y_log", "baseline_pred_log"]

    for col in label_cols:
        data[col] = pd.to_numeric(
            data[col], errors="coerce")

    valid = (
        np.isfinite(data[label_cols]).all(axis=1)
        & data["target_end"].notna()
        & (data["rv"] >= 0))

    if not valid.all():
        raise ValueError(
            "Invalid targets or baselines. "
            "Run P2 with --model-ready before generating splits.")

    expected_end = (
        data["timestamp"]
        + pd.to_timedelta(data["horizon"], unit="min"))

    if not data["target_end"].eq(expected_end).all():
        raise ValueError("Unexpected target_end values.")

    data = data.sort_values(
        ["timestamp", "asset", "horizon"]
    ).reset_index(drop=True)

    print(f"Loaded rows: {len(data):,}")
    print(f"Assets: {data['asset'].nunique()}")
    print(f"Features: {len(feature_cols)}")

    return data, feature_cols, group_cols



# ============================================================
# 3. Model-Specific Preprocessing
# Training-Only Imputation, Scaling and Asset Encoding
# ============================================================

class Preprocessor:

    def __init__(self, feature_cols, mode):

        self.feature_cols = feature_cols
        self.mode = mode

    def fit(self, train):

        # Remove features entirely missing in training
        self.columns = [
            c for c in self.feature_cols
            if train[c].notna().any()
        ]

        if not self.columns:
            raise ValueError("No usable training features.")

        X = train[self.columns].copy()

        # Median imputation: training data only
        self.medians = X.median()

        X = X.fillna(self.medians)

        # Global normalization parameters
        self.means = X.mean()

        self.stds = X.std(ddof=0).replace(0, 1)

        self.asset_stats = {}

        self.assets = sorted(train["asset"].unique())

        # Asset-specific normalization
        if self.mode == "pooled_id":

            for asset, group in train.groupby("asset"):

                A = group[self.columns].copy()

                median = A.median().fillna(self.medians)

                A = A.fillna(median)

                mean = A.mean()

                std = A.std(ddof=0).replace(0, 1)

                self.asset_stats[asset] = (
                    median, mean, std
                )

        return self

    def transform(self, data):

        X = data[self.columns].copy()

        # Global median imputation and scaling
        X = X.fillna(self.medians)

        X = (X - self.means) / self.stds

        if self.mode == "pooled_id":

            # Apply asset-specific training statistics
            for asset, group in data.groupby("asset"):

                if asset not in self.asset_stats:
                    # Unseen asset: use global statistics
                    continue

                median, mean, std = self.asset_stats[asset]

                A = group[self.columns].fillna(median)

                X.loc[group.index, self.columns] = (
                    (A - mean) / std
                )

            # Asset ID one-hot encoding
            for asset in self.assets:

                X[f"id_{asset}"] = (
                    data["asset"] == asset
                ).astype(float)

        return X.to_numpy(dtype=float)


# ============================================================
# 4. Time-Series Cross-Validation
# ============================================================

def temporal_cv(train):

    # Split unique timestamps, not individual rows
    timestamps = pd.DatetimeIndex(
        train["timestamp"].unique()
    ).sort_values()

    if len(timestamps) < 4:
        raise ValueError(
            "Insufficient timestamps for time-series CV."
        )

    cv = TimeSeriesSplit(n_splits=N_SPLITS)

    for train_idx, val_idx in cv.split(timestamps):

        train_times = timestamps[train_idx]

        val_times = timestamps[val_idx]

        val_start = val_times[0]

        # Purge training labels overlapping validation
        inner_train = train[
            train["timestamp"].isin(train_times)
            & (train["target_end"] < val_start)
        ]

        inner_val = train[
            train["timestamp"].isin(val_times)
        ]

        if len(inner_train) > 0 and len(inner_val) > 0:

            yield inner_train, inner_val


# ============================================================
# 5. Ridge and Lasso Models
# ============================================================

def create_model(model_name, alpha):

    if model_name == "ridge":

        return Ridge(alpha=alpha)

    if model_name == "lasso":

        return Lasso(
            alpha=alpha,
            max_iter=20000,
            tol=1e-4
        )

    raise ValueError(f"Unknown model: {model_name}")


def tune_alpha(train, feature_cols, mode):

    grids = {
        "ridge": RIDGE_ALPHAS,
        "lasso": LASSO_ALPHAS
    }

    scores = {
        name: {alpha: [] for alpha in grid}
        for name, grid in grids.items()
    }

    # Inner chronological CV within outer training fold
    for inner_train, inner_val in temporal_cv(train):

        prep = Preprocessor(feature_cols, mode)

        prep.fit(inner_train)

        X_train = prep.transform(inner_train)

        X_val = prep.transform(inner_val)

        y_train = inner_train["y_log"]

        y_val = inner_val["y_log"]

        for name, grid in grids.items():

            for alpha in grid:

                model = create_model(name, alpha)

                model.fit(X_train, y_train)

                prediction = model.predict(X_val)

                mse = mean_squared_error(
                    y_val, prediction
                )

                scores[name][alpha].append(mse)

    if not scores["ridge"][RIDGE_ALPHAS[0]]:
        raise ValueError("No usable inner CV folds.")

    best_alphas = {}

    for name, alpha_scores in scores.items():

        best_alphas[name] = min(
            alpha_scores,
            key=lambda a: np.mean(alpha_scores[a])
        )

    return best_alphas


# ============================================================
# 6. Prediction Output
# ============================================================

def prediction_frame(test, model_name, pred_log):

    result = test.copy()

    pred_log = np.maximum(
        np.asarray(pred_log),
        np.log(EPS)
    )

    pred_rv = np.maximum(
        np.exp(pred_log) - EPS, 0
    )

    result["model"] = model_name

    # Common prediction field names
    result["pred_log"] = pred_log
    result["y_pred_log"] = pred_log
    result["prediction_log"] = pred_log
    result["y_pred"] = pred_log
    result["prediction"] = pred_log

    result["pred_rv"] = pred_rv
    result["rv_pred"] = pred_rv
    result["prediction_rv"] = pred_rv

    result["y_true"] = result["y_log"]
    result["y_true_log"] = result["y_log"]
    result["actual_log"] = result["y_log"]
    result["actual_rv"] = result["rv"]

    missing = [
        c for c in PREDICTION_COLUMNS
        if c not in result.columns
    ]

    if missing:
        raise ValueError(
            f"P5 prediction columns not recognized: {missing}"
        )

    return result[PREDICTION_COLUMNS].copy()


# ============================================================
# 7. Historical Volatility Baseline
# ============================================================

def historical_baseline(test):

    prediction = test["baseline_pred_log"].to_numpy()

    return prediction_frame(
        test,
        "historical_baseline",
        prediction
    )


# ============================================================
# 8. Train Regression Models
# ============================================================

def train_linear_models(
    train,
    test,
    feature_cols,
    mode
):

    # Select alpha using training data only
    best_alphas = tune_alpha(
        train, feature_cols, mode
    )

    # Refit preprocessing on the entire training fold
    prep = Preprocessor(feature_cols, mode)

    prep.fit(train)

    X_train = prep.transform(train)

    X_test = prep.transform(test)

    y_train = train["y_log"]

    predictions = []

    parameters = []

    for name in ["ridge", "lasso"]:

        alpha = best_alphas[name]

        model = create_model(name, alpha)

        model.fit(X_train, y_train)

        pred_log = model.predict(X_test)

        model_name = f"{name}_{mode}"

        predictions.append(
            prediction_frame(
                test, model_name, pred_log
            )
        )

        parameters.append({
            "model": model_name,
            "alpha": alpha,
            "n_train": len(train),
            "n_test": len(test),
            "n_features": X_train.shape[1]
        })

    return predictions, parameters


# ============================================================
# 9. High-Volatility Classification
# ============================================================

def high_volatility_labels(data, threshold):

    return (data["rv"] >= threshold).astype(int)


def tune_logistic(train, feature_cols, mode):

    scores = {c: [] for c in LOGISTIC_CS}

    for inner_train, inner_val in temporal_cv(train):

        # Threshold estimated using inner training only
        threshold = inner_train["rv"].quantile(0.9)

        y_train = high_volatility_labels(
            inner_train, threshold
        )

        y_val = high_volatility_labels(
            inner_val, threshold
        )

        if y_train.nunique() < 2:
            continue

        prep = Preprocessor(feature_cols, mode)

        prep.fit(inner_train)

        X_train = prep.transform(inner_train)

        X_val = prep.transform(inner_val)

        for c in LOGISTIC_CS:

            model = LogisticRegression(
                C=c,
                max_iter=2000
            )

            model.fit(X_train, y_train)

            probability = model.predict_proba(X_val)[:, 1]

            loss = log_loss(
                y_val,
                probability,
                labels=[0, 1]
            )

            scores[c].append(loss)

    usable = {
        c: np.mean(values)
        for c, values in scores.items()
        if values
    }

    return min(usable, key=usable.get) if usable else 1.0


def train_classifier(
    train,
    test,
    feature_cols,
    mode,
    threshold
):

    y_train = high_volatility_labels(train, threshold)

    y_test = high_volatility_labels(test, threshold)

    prep = Preprocessor(feature_cols, mode)

    prep.fit(train)

    X_train = prep.transform(train)

    X_test = prep.transform(test)

    if y_train.nunique() < 2:

        probability = np.full(
            len(test), y_train.mean()
        )

        best_c = np.nan

    else:

        best_c = tune_logistic(
            train, feature_cols, mode
        )

        model = LogisticRegression(
            C=best_c,
            max_iter=2000
        )

        model.fit(X_train, y_train)

        probability = model.predict_proba(X_test)[:, 1]

    result = test[KEY].copy()

    result["model"] = f"logistic_{mode}"

    result["threshold"] = threshold

    result["y_class"] = y_test.to_numpy()

    result["pred_probability"] = probability

    result["pred_class"] = (
        probability >= 0.5
    ).astype(int)

    result["C"] = best_c

    return result


# ============================================================
# 10. Validation Checks
# ============================================================

def check_split(train, test, horizon, is_loao):

    if train.empty or test.empty:
        raise ValueError("Empty training or evaluation set.")

    # Ensure no identical observation is shared
    overlap = train[KEY].merge(
        test[KEY], on=KEY
    )

    if not overlap.empty:
        raise ValueError("Training/evaluation overlap.")

    if is_loao:

        train_assets = set(train["asset"])

        test_assets = set(test["asset"])

        if train_assets & test_assets:
            raise ValueError("Invalid leave-one-asset-out split.")

        if len(test_assets) != 1:
            raise ValueError("LOAO must omit exactly one asset.")

    else:

        train_end = train["timestamp"].max()

        test_start = test["timestamp"].min()

        gap = test_start - train_end

        if gap < pd.Timedelta(minutes=horizon):

            raise ValueError(
                f"Insufficient temporal gap for H={horizon}."
            )

        if train["target_end"].max() >= test_start:

            raise ValueError(
                "Training targets overlap evaluation period."
            )


# ============================================================
# 11. Quote Feature Ablation
# ============================================================

def select_features(feature_cols, no_quotes=False):

    if not no_quotes:
        return feature_cols.copy()

    quote_keywords = [
        "spread",
        "midpoint",
        "mid_",
        "quote",
        "bid_",
        "ask_",
        "imbalance"
    ]

    return [
        col for col in feature_cols
        if not any(
            keyword in col.lower()
            for keyword in quote_keywords
        )
    ]


# ============================================================
# 12. Main Training Pipeline
# ============================================================

def run(
    features_path=None,
    splits_path=None,
    out_path=None,
    classification=False,
    no_quotes=False
):

    features_path = Path(
        features_path or ROOT / "data/features.csv"
    )

    splits_path = Path(
        splits_path or ROOT / "results/splits.csv"
    )

    out_path = Path(
        out_path or ROOT / "results/predictions_linear.csv"
    )

    data, feature_cols, group_cols = load_data(
        features_path,
        splits_path
    )

    feature_cols = select_features(
        feature_cols, no_quotes
    )

    all_predictions = []

    all_parameters = []

    all_classification = []

    # Follow the folds already generated by P5
    for fold_key, fold_data in data.groupby(
        group_cols, dropna=False, sort=False
    ):

        if not isinstance(fold_key, tuple):
            fold_key = (fold_key,)

        metadata = dict(zip(group_cols, fold_key))

        print(f"\nProcessing fold: {metadata}")

        # Train separate models for each horizon
        for horizon in HORIZONS:

            subset = fold_data[
                fold_data["horizon"] == horizon
            ]

            if subset.empty:
                continue

            train = subset[
                subset["_role"] == "train"
            ]

            evaluation = subset[
                subset["_role"].isin(["val", "test"])
            ]

            if train.empty or evaluation.empty:
                raise ValueError(
                    f"Missing train/evaluation rows: "
                    f"{metadata}, H={horizon}"
                )

            train_assets = set(train["asset"])

            test_assets = set(evaluation["asset"])

            # Detect leave-one-asset-out experiments
            is_loao = train_assets.isdisjoint(test_assets)

            experiment_name = " ".join(
                str(v).lower()
                for v in metadata.values()
            )

            if any(
                name in experiment_name
                for name in ["loao", "leave_one", "leave-one"]
            ):
                is_loao = True

            check_split(
                train, evaluation, horizon, is_loao
            )

            current_features = feature_cols.copy()

            # Strict LOAO: remove peer-dependent features
            # and held-out asset historical normalization
            if is_loao:

                current_features = [
                    c for c in current_features
                    if not c.startswith("x_other_assets_")
                    and c != "x_volume_tod_z"
                ]

            # Historical baseline: no model fitting
            all_predictions.append(
                historical_baseline(evaluation)
            )

            # Common classification threshold
            # for this outer fold and horizon
            threshold = train["rv"].quantile(0.9)

            for mode in MODES:

                # Per-asset models cannot predict unseen assets
                if is_loao and mode == "per_asset":
                    continue

                if mode == "per_asset":

                    tasks = []

                    for asset, test_asset in evaluation.groupby(
                        "asset"
                    ):

                        train_asset = train[
                            train["asset"] == asset
                        ]

                        if train_asset.empty:
                            raise ValueError(
                                f"No training rows for {asset}"
                            )

                        tasks.append(
                            (asset, train_asset, test_asset)
                        )

                else:

                    tasks = [
                        ("ALL", train, evaluation)
                    ]

                for asset, tr, te in tasks:

                    print(
                        f"H={horizon} | "
                        f"Mode={mode} | "
                        f"Asset={asset}"
                    )

                    predictions, parameters = train_linear_models(
                        tr,
                        te,
                        current_features,
                        mode
                    )

                    all_predictions.extend(predictions)

                    for row in parameters:

                        row.update(metadata)

                        row["horizon"] = horizon

                        row["asset"] = asset

                        row["feature_set"] = (
                            "no_quotes" if no_quotes else "all"
                        )

                        all_parameters.append(row)

                    # Optional classification experiment
                    if classification:

                        cls = train_classifier(
                            tr,
                            te,
                            current_features,
                            mode,
                            threshold
                        )

                        for key, value in metadata.items():
                            cls[key] = value

                        cls["role"] = te["_role"].to_numpy()

                        all_classification.append(cls)

    if not all_predictions:
        raise ValueError("No predictions generated.")

    # --------------------------------------------------------
    # Save regression predictions
    # --------------------------------------------------------

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    out_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    predictions.to_csv(
        out_path,
        index=False
    )

    # --------------------------------------------------------
    # Save selected hyperparameters
    # --------------------------------------------------------

    parameter_path = (
        out_path.parent / "linear_hyperparameters.csv"
    )

    pd.DataFrame(all_parameters).to_csv(
        parameter_path,
        index=False
    )

    # --------------------------------------------------------
    # Save classification results
    # --------------------------------------------------------

    if classification and all_classification:

        classification_path = (
            out_path.parent / "linear_classification.csv"
        )

        pd.concat(
            all_classification,
            ignore_index=True
        ).to_csv(
            classification_path,
            index=False
        )

        print(f"Classification: {classification_path}")

    print("\nP3 completed successfully.")

    print(f"Predictions: {out_path}")

    print(f"Hyperparameters: {parameter_path}")

    print(f"Prediction rows: {len(predictions):,}")


# ============================================================
# 13. Demo — Original Interface
# ============================================================

def demo():

    from placeholder_predictions import demo as run_demo

    run_demo(
        "linear",
        ROOT,
        PREDICTION_COLUMNS
    )


# ============================================================
# 14. Command-Line Interface
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--demo",
        action="store_true"
    )

    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="Output placeholder predictions without training"
    )

    parser.add_argument(
        "--features",
        type=Path,
        default=ROOT / "data/features.csv"
    )

    parser.add_argument(
        "--splits",
        type=Path,
        default=ROOT / "results/splits.csv"
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--classification",
        action="store_true",
        help="Run high-volatility classification"
    )

    parser.add_argument(
        "--no-quotes",
        action="store_true",
        help="Exclude quote features for ablation study"
    )

    args = parser.parse_args()

    if args.demo and args.placeholder:

        parser.error(
            "--demo and --placeholder cannot be used together"
        )

    if args.placeholder:

        from placeholder_predictions import run as placeholder

        output = args.out or (
            ROOT / "results/placeholder/predictions_linear.csv"
        )

        placeholder(
            "linear",
            args.features,
            args.splits,
            output
        )

    elif args.demo:

        demo()

    else:

        if args.out is not None:

            output = args.out

        elif args.no_quotes:

            output = (
                ROOT / "results/no_quotes/predictions_linear.csv"
            )

        else:

            output = (
                ROOT / "results/predictions_linear.csv"
            )

        run(
            features_path=args.features,
            splits_path=args.splits,
            out_path=output,
            classification=args.classification,
            no_quotes=args.no_quotes
        )



def run():
    # 输入 data/features.csv + results/splits.csv，按键合并；不自己重新切分。
    # TODO：实现 历史基线 / Ridge / Lasso，只选择 x_ 开头的数值列作为 X。
    # TODO：每资产 / pooled / pooled+ID及归一化；H=5/15/30 分别训练。
    # TODO：填补、缩放、归一化和调参只在训练期内；配合 P5 的留一资产划分。
    # 输出 results/predictions_linear.csv，格式与 examples/predictions.csv 一致。
    # 比较三种模式时可把模式写进 model 名，例如 ridge_pooled。
    # 拓展分类：与 P5 确定训练期高波动阈值，另交分类标签和概率。
    raise NotImplementedError("P3 在这里实现真实模型；--demo 只是演示接口。")

def demo():
    from placeholder_predictions import demo as run_demo
    run_demo("linear", ROOT, PREDICTION_COLUMNS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--placeholder", action="store_true", help="输出 P5 联调占位预测，不训练模型")
    parser.add_argument("--features", type=Path, default=ROOT / "data/features.csv")
    parser.add_argument("--splits", type=Path, default=ROOT / "results/splits.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/placeholder/predictions_linear.csv")
    args = parser.parse_args()
    if args.demo and args.placeholder:
        parser.error("--demo 与 --placeholder 不能同时使用")
    if args.placeholder:
        from placeholder_predictions import run as placeholder
        placeholder('linear', args.features, args.splits, args.out)
    else:
        demo() if args.demo else run()
