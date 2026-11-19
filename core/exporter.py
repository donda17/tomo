from pathlib import Path
from typing import List
import pandas as pd
from models.sample import CoreSample


class ReportExporter:
    """Формирует итоговую сводную таблицу по результатам анализа."""

    @staticmethod
    def build_dataframe(samples: List[CoreSample]) -> pd.DataFrame:
        rows = []
        for s in samples:
            best_conf = max(s.class_confidence.values()) if s.class_confidence else 0.0
            row = {
                "sample_id": s.sample_id,
                "predicted_class": s.predicted_class,
                "confidence": round(float(best_conf), 4),
                "slices_count": int(s.volume.shape[0]),
            }
            row.update(s.features)
            rows.append(row)

        return pd.DataFrame(rows)

    @classmethod
    def save_to_excel(cls, samples: List[CoreSample], output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = cls.build_dataframe(samples)
        df.to_excel(output_path, index=False)
        print(f"Excel-отчет сохранен: {output_path}")
        return output_path

    @classmethod
    def save_to_csv(cls, samples: List[CoreSample], output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = cls.build_dataframe(samples)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"CSV-таблица сохранена: {output_path}")
        return output_path
