from pathlib import Path
from typing import Tuple, Dict, Optional, List
import joblib
import pandas as pd
from models.sample import CoreSample


class RockClassifier:
    """Классификация образца по вычисленным признакам (модель из каталога)."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        feature_names: Optional[List[str]] = None,
    ):
        self.model_path = Path(model_path) if model_path else None
        self.feature_names = feature_names or []
        self.model = None

        if self.model_path and self.model_path.exists():
            self._load_bundle(self.model_path)

    def _load_bundle(self, path: Path) -> None:
        """Загружает сохраненную в ноутбуке модель и список отобранных признаков."""
        bundle = joblib.load(path)
        if isinstance(bundle, dict):
            self.model = bundle.get("model")
            if not self.feature_names:
                self.feature_names = bundle.get("features", [])
        else:
            self.model = bundle

    def predict(self, sample: CoreSample) -> Tuple[str, Dict[str, float]]:
        """Возвращает метку класса и словарь вероятностей по всем классам."""
        # Пока модель не обучена и не подключена — возвращаем заглушку
        if self.model is None:
            return "NOT_CLASSIFIED_YET", {"NOT_CLASSIFIED_YET": 1.0}

        # Берем только те признаки, на которых обучалась модель, в строгом порядке
        cols = self.feature_names if self.feature_names else sorted(sample.features.keys())
        row = {col: sample.features.get(col, 0.0) for col in cols}
        X = pd.DataFrame([row])

        pred_label = str(self.model.predict(X)[0])

        # Если модель умеет выдавать вероятности (RandomForest, CatBoost, XGBoost, LogReg)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[0]
            classes = [str(c) for c in self.model.classes_]
            confidence = {cls: float(prob) for cls, prob in zip(classes, probs)}
        else:
            confidence = {pred_label: 1.0}

        return pred_label, confidence
