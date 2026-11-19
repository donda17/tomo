from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Any
import numpy as np


@dataclass
class CoreSample:
    """Хранит все данные и результаты анализа одного образца керна."""
    sample_id: str                                              # Имя папки / шифр образца
    source_path: Path                                           # Путь к папке с картинками
    volume: np.ndarray                                          # 3D-массив (Z, Y, X)
    voxel_size_mm: float = 0.05                                 # Масштаб (мм на пиксель)

    mask: Optional[np.ndarray] = None                           # 3D-маска породы (заполняется в геометрии)
    features: Dict[str, float] = field(default_factory=dict)    # Все посчитанные параметры
    artifacts: Dict[str, Any] = field(default_factory=dict)     # Промежуточные данные (срезы, таблицы слоев)

    predicted_class: Optional[str] = None                       # Итоговый класс породы
    class_confidence: Dict[str, float] = field(default_factory=dict)  # Уверенность модели
