from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, f1_score


# ─── Настройки эксперимента ──────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent

FEATURES_CSV = ROOT_DIR / "output" / "report.csv"
LABELS_CSV = ROOT_DIR / "data" / "labels.csv"
MODEL_OUT = ROOT_DIR / "weights" / "rock_model.joblib"

# Исключаем миноритарные классы (по 3 образца)
EXCLUDED_CLASSES = {"Нарушенная геометрия", "Крупные уплотнения"}

# True — учим только на 5 чистых классах (смешанный 2.3 ловим через вероятности!)
EXCLUDE_MIXED_CLASS = True
TOP_K_FEATURES = 10


def drop_correlated_features(df: pd.DataFrame, threshold: float = 0.85) -> list:
    """Убирает дублирующиеся признаки с корреляцией Спирмена выше порога."""
    corr_matrix = df.corr(method="spearman").abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    kept = [col for col in df.columns if col not in to_drop]
    _, n_cols = df.shape
    print(f"Корреляционный фильтр: из {n_cols} признаков оставлено {len(kept)} (удалено дублей: {len(to_drop)})")
    return kept

def main():
    if not FEATURES_CSV.exists() or not LABELS_CSV.exists():
        raise FileNotFoundError(f"Не найдены файлы:\n  {FEATURES_CSV}\n  {LABELS_CSV}")

    df_feat = pd.read_csv(FEATURES_CSV)
    df_lbl = pd.read_csv(LABELS_CSV)

    # Объединяем по sample_id
    df = pd.merge(df_lbl, df_feat, on="sample_id", how="inner")
    print(f"Всего сопоставлено образцов: {len(df)}")

    # Фильтрация классов
    excluded = set(EXCLUDED_CLASSES)
    if EXCLUDE_MIXED_CLASS:
        excluded.add("Неявная слоистость и вкрапления")
    df = df[~df["class_name"].isin(excluded)].reset_index(drop=True)

    print("\nРаспределение классов для обучения:")
    print(df["class_name"].value_counts())

    # Выделяем расчетные признаки (geom_* и tex_*)
    feature_cols = [c for c in df.columns if c.startswith(("geom_", "tex_"))]
    X_raw = df[feature_cols].copy()
    y = df["class_name"].values

    # 1. Отбор признаков: убираем дубли -> выбираем TOP_K_FEATURES по взаимной информации
    clean_cols = drop_correlated_features(X_raw, threshold=0.85)
    X_clean = X_raw[clean_cols].fillna(X_raw[clean_cols].median())

    selector = SelectKBest(score_func=mutual_info_classif, k=min(TOP_K_FEATURES, len(clean_cols)))
    selector.fit(X_clean, y)
    selected_features = [clean_cols[i] for i in selector.get_support(indices=True)]

    print(f"\nТоп-{len(selected_features)} отобранных признаков:")
    scores = selector.scores_[selector.get_support(indices=True)]
    for name, sc in sorted(zip(selected_features, scores), key=lambda item: float(item[1]), reverse=True):
        print(f"  - {name}: {sc:.4f}")

    X_selected = df[selected_features]

    # 2. Кандидаты моделей (с жесткой регуляризацией против шума в разметке)
    models = {
        "RandomForest (reg)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=3,
                class_weight="balanced", random_state=42
            )),
        ]),
        "ExtraTrees (reg)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=3,
                class_weight="balanced", random_state=42
            )),
        ]),
        "LogisticRegression (L2)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
    }

    # 3. Кросс-валидация StratifiedKFold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name, best_score, best_oof_preds, best_oof_probs = None, -1.0, None, None

    print("\n─── Результаты 5-фолдовой кросс-валидации (StratifiedKFold) ───")
    for name, pipe in models.items():
        oof_preds = cross_val_predict(pipe, X_selected, y, cv=cv)
        oof_probs = cross_val_predict(pipe, X_selected, y, cv=cv, method="predict_proba")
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

    # 4. Поиск подозрительных меток (где модель уверенно не согласна с ручной разметкой)
    max_probs = np.max(best_oof_probs, axis=1)
    mismatch_mask = (best_oof_preds != y) & (max_probs > 0.60)
    if np.any(mismatch_mask):
        print("\n─── Подозрительные метки (возможно, ошибка ручной разметки) ───")
        suspects = pd.DataFrame({
            "sample_id": df["sample_id"].values[mismatch_mask],
            "manual_label": y[mismatch_mask],
            "model_pred": best_oof_preds[mismatch_mask],
            "model_conf": np.round(max_probs[mismatch_mask], 3),
        }).sort_values("model_conf", ascending=False)
        print(suspects.to_string(index=False))

    # 5. Обучаем лучшую модель на всем датасете и сохраняем для RockClassifier
    final_model = models[best_name]
    final_model.fit(X_selected, y)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "features": selected_features}, MODEL_OUT)
    print(f"\nГотовая модель сохранена в: {MODEL_OUT}")


if __name__ == "__main__":
    main()
