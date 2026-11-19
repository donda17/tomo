import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

from loaders.image_loader import SampleLoader
from analyzers.geometry import GeometryAnalyzer
from analyzers.texture import TextureAnalyzer
from classifiers.rock_classifier import RockClassifier
from core.pipeline import AnalysisPipeline
from core.exporter import ReportExporter


def pick_folder_dialog() -> Path:
    """Открывает окно выбора папки, если путь не передан через аргументы."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    folder = filedialog.askdirectory(
        title="Выберите папку одного образца ИЛИ общую папку с образцами"
    )
    root.destroy()
    if not folder:
        raise SystemExit("Папка не выбрана. Выход.")
    return Path(folder)


def main():
    parser = argparse.ArgumentParser(description="Анализ и классификация кернов по КТ-стекам.")
    parser.add_argument("--input", "-i", type=Path, default=None, help="Путь к папке с образцом(ами)")
    parser.add_argument("--output", "-o", type=Path, default=Path("output/report.xlsx"), help="Путь к итоговому Excel")
    parser.add_argument("--plots", action="store_true", help="Сохранять диагностические графики геометрии")
    parser.add_argument("--model", "-m", type=Path, default=None, help="Путь к файлу обученной модели (.joblib)")
    args = parser.parse_args()

    target_dir = args.input if args.input else pick_folder_dialog()

    # 1. Инициализируем компоненты (все настройки в одном месте!)
    loader = SampleLoader(voxel_size_mm=0.05)

    analyzers = [
        GeometryAnalyzer(
            slice_width=200,
            slice_length=250,
            vol_percentile=40.0,
            save_plots=args.plots,
        ),
        TextureAnalyzer(
            max_filter_size=160,
            glcm_levels=16,
            local_window=9,
        ),
    ]

    classifier = RockClassifier(model_path=args.model)

    # 2. Собираем и запускаем конвейер
    pipeline = AnalysisPipeline(loader=loader, analyzers=analyzers, classifier=classifier)
    samples = pipeline.run_batch(target_dir)

    # 3. Сохраняем отчеты (Excel для людей и CSV для обучения моделей в ноутбуке)
    if samples:
        ReportExporter.save_to_excel(samples, args.output)
        ReportExporter.save_to_csv(samples, args.output.with_suffix(".csv"))
    else:
        print("Не удалось обработать ни одного образца.")


if __name__ == "__main__":
    main()
