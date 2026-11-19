from pathlib import Path
from typing import List, Union
from models.sample import CoreSample
from loaders.image_loader import SampleLoader
from analyzers.base import BaseAnalyzer
from classifiers.rock_classifier import RockClassifier


class AnalysisPipeline:
    """Управляет последовательным прогоном образцов через все этапы."""

    def __init__(
        self,
        loader: SampleLoader,
        analyzers: List[BaseAnalyzer],
        classifier: RockClassifier,
    ):
        self.loader = loader
        self.analyzers = analyzers
        self.classifier = classifier

    def run_single(self, folder_path: Path) -> CoreSample:
        folder_path = Path(folder_path)
        print(f"Обработка образца: {folder_path.name}...")

        # 1. Загружаем 3D-объем
        sample = self.loader.load_from_folder(folder_path)

        # 2. Прогоняем через все подключенные расчетные модули
        for analyzer in self.analyzers:
            extracted = analyzer.analyze(sample)
            sample.features.update(extracted)

        # 3. Классифицируем на основе собранных признаков
        label, conf = self.classifier.predict(sample)
        sample.predicted_class = label
        sample.class_confidence = conf

        return sample

    def run_batch(self, target: Union[Path, List[Path]]) -> List[CoreSample]:
        """
        Умеет работать в трех режимах:
        - Если передана папка с картинками одного керна -> обработает его.
        - Если передана папка, внутри которой папки с кернами -> обработает все по очереди.
        - Если передан список путей -> обработает каждый путь из списка.
        """
        if isinstance(target, list):
            folders = [Path(p) for p in target]
        else:
            target_path = Path(target)
            has_images = any(
                f.is_file() and f.suffix.lower() in self.loader.extensions
                for f in target_path.iterdir()
            )
            if has_images:
                folders = [target_path]
            else:
                folders = sorted([p for p in target_path.iterdir() if p.is_dir()])

        results: List[CoreSample] = []
        for folder in folders:
            try:
                sample = self.run_single(folder)
                results.append(sample)
            except Exception as exc:
                print(f"Ошибка при обработке {folder.name}: {exc}")

        return results
