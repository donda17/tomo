from pathlib import Path
import joblib
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, f1_score


ROOT_DIR = Path(__file__).resolve().parent.parent

#FEATURES_CSV = ROOT_DIR / "output" / "report.csv"
#LABELS_CSV = ROOT_DIR / "data" / "labels.csv"
#MODEL_OUT = ROOT_DIR / "weights" / "rock_model.joblib"

FEATURES_CSV = ROOT_DIR / "output" / "report.csv"
LABELS_CSV = ROOT_DIR / "data" / "labels_lab.csv"
MODEL_OUT = ROOT_DIR / "weights" / "rock_model_lab.joblib"
REPORT_OUT = ROOT_DIR / "output" / "report_lab.csv"

# Исключаем только неклассифицированные (0) и редкий класс с линзами (7 — всего 3 шт.)
EXCLUDED_TARGETS = {0, 7}
TOP_K_FEATURES = 15


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Удаляет дублирующиеся признаки с корреляцией Спирмена выше порога строго на train-фолде."""

    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        self.keep_indices_ = None

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        corr_matrix = df.corr(method="spearman").abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = {col for col in upper.columns if any(upper[col] > self.threshold)}
        self.keep_indices_ = [i for i in range(df.shape[1]) if i not in to_drop]
        return self

    def transform(self, X):
        X_arr = np.asarray(X)
        return X_arr[:, self.keep_indices_]

def normalize_id(val: str) -> str:
    """Приводит sample_id к единому виду с латинской 'y' и без лишних пробелов."""
    return str(val).strip().replace("у", "y").replace("У", "y")


def main():
    if not FEATURES_CSV.exists() or not LABELS_CSV.exists():
        raise FileNotFoundError(f"Не найдены файлы:\n  {FEATURES_CSV}\n  {LABELS_CSV}")

    df_feat = pd.read_csv(FEATURES_CSV)
    df_lbl = pd.read_csv(LABELS_CSV)

    df_feat["sample_id"] = df_feat["sample_id"].apply(normalize_id)
    df_lbl["sample_id"] = df_lbl["sample_id"].apply(normalize_id)

    df = pd.merge(df_lbl, df_feat, on="sample_id", how="inner")
    print(f"Всего сопоставлено образцов: {len(df)}")

    df = df[~df["target"].isin(EXCLUDED_TARGETS)].reset_index(drop=True)

    print("\nРаспределение классов для обучения:")
    print(df[["target", "class_name"]].value_counts().sort_index())

    feature_cols = [c for c in df.columns if c.startswith("tex_")]
    X = df[feature_cols].copy()
    y = df["class_name"].values

    models = {
        "RandomForest (reg)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("corr_filter", CorrelationFilter(threshold=0.92)),
            ("selector", SelectFromModel(
                ExtraTreesClassifier(n_estimators=150, random_state=42, class_weight="balanced"),
                threshold=-np.inf,
                max_features=TOP_K_FEATURES,
            )),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=2,
                class_weight="balanced", random_state=42
            )),
        ]),
        "ExtraTrees (reg)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("corr_filter", CorrelationFilter(threshold=0.92)),
            ("selector", SelectFromModel(
                ExtraTreesClassifier(n_estimators=150, random_state=42, class_weight="balanced"),
                threshold=-np.inf,
                max_features=TOP_K_FEATURES,
            )),
            ("clf", ExtraTreesClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=2,
                class_weight="balanced", random_state=42
            )),
        ]),
        "LogisticRegression (L2)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("corr_filter", CorrelationFilter(threshold=0.92)),
            ("selector", SelectFromModel(
                ExtraTreesClassifier(n_estimators=150, random_state=42, class_weight="balanced"),
                threshold=-np.inf,
                max_features=TOP_K_FEATURES,
            )),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name, best_score, best_oof_preds, best_oof_probs = None, -1.0, None, None

    print("\n─── Честная 5-фолдовая кросс-валидация (без утечки данных) ───")
    for name, pipe in models.items():
        oof_preds = cross_val_predict(pipe, X, y, cv=cv)
        oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
        macro_f1 = f1_score(y, oof_preds, average="macro")
        print(f"{name:25s} | Macro F1: {macro_f1:.4f}")

        if macro_f1 > best_score:
            best_score = macro_f1
            best_name = name
            best_oof_preds = oof_preds
            best_oof_probs = oof_probs

    print(f"\nЛучшая модель: {best_name} (Macro F1 = {best_score:.4f})")
    print("\nДетальный отчет по классам:")
    print(classification_report(y, best_oof_preds, zero_division=0))

    classes = sorted(np.unique(y))
    print("Матрица ошибок (строки — истина, столбцы — прогноз):")
    cm_df = pd.DataFrame(confusion_matrix(y, best_oof_preds, labels=classes), index=classes, columns=classes)
    print(cm_df)

    max_probs = np.max(best_oof_probs, axis=1)
    mismatch_mask = (best_oof_preds != y) & (max_probs > 0.55)
    if np.any(mismatch_mask):
        print("\n─── Расхождения между лабораторной меткой и прогнозом модели ───")
        suspects = pd.DataFrame({
            "sample_id": df["sample_id"].values[mismatch_mask],
            "lab_label": y[mismatch_mask],
            "model_pred": best_oof_preds[mismatch_mask],
            "model_conf": np.round(max_probs[mismatch_mask], 3),
        }).sort_values("model_conf", ascending=False)
        print(suspects.to_string(index=False))

    final_model = models[best_name]
    final_model.fit(X, y)

    kept_idx = final_model.named_steps["corr_filter"].keep_indices_
    cols_after_corr = [feature_cols[i] for i in kept_idx]
    sel_mask = final_model.named_steps["selector"].get_support()
    selected_features = [cols_after_corr[i] for i, flag in enumerate(sel_mask) if flag]

    print(f"\nОтобранные на всем датасете топ-{len(selected_features)} признаков:")
    for feat in selected_features:
        print(f"  - {feat}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "features": feature_cols}, MODEL_OUT)
    print(f"\nГотовая модель сохранена в: {MODEL_OUT}")


if __name__ == "__main__":
    main()
