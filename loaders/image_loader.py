import re
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
from models.sample import CoreSample


class SampleLoader:
    """Отвечает за чтение папок со срезами и сборку 3D-массива."""

    def __init__(
        self,
        extensions: Tuple[str, ...] = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"),
        voxel_size_mm: float = 0.05,
    ):
        self.extensions = extensions
        self.voxel_size_mm = voxel_size_mm

    def load_from_folder(self, folder_path: Path) -> CoreSample:
        folder_path = Path(folder_path)
        if not folder_path.exists() or not folder_path.is_dir():
            raise FileNotFoundError(f"Папка не найдена: {folder_path}")

        image_files = self._get_sorted_files(folder_path)
        if not image_files:
            raise ValueError(f"В папке {folder_path} нет изображений.")

        slices = []
        for f in image_files:
            # Читаем через np.fromfile + imdecode, чтобы корректно работали русские буквы в путях
            raw_bytes = np.fromfile(str(f), dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Не удалось прочитать изображение: {f}")
            slices.append(img)

        volume = np.stack(slices, axis=0)

        return CoreSample(
            sample_id=folder_path.name,
            source_path=folder_path,
            volume=volume,
            voxel_size_mm=self.voxel_size_mm,
        )

    def _get_sorted_files(self, folder: Path) -> List[Path]:
        """Сортирует файлы по числам в имени (1, 2, ..., 10, а не 1, 10, 2)."""
        files = [
            f for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in self.extensions
        ]
        return sorted(
            files,
            key=lambda f: [
                int(text) if text.isdigit() else text.lower()
                for text in re.split(r"(\d+)", f.name)
            ],
        )
