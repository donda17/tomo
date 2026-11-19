from abc import ABC, abstractmethod
from typing import Dict
from models.sample import CoreSample


class BaseAnalyzer(ABC):
    """Общий контракт (правило) для любого расчетного модуля."""

    @abstractmethod
    def analyze(self, sample: CoreSample) -> Dict[str, float]:
        """Принимает объект образца, возвращает словарь {имя_признака: значение}."""
        pass
