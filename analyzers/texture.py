from typing import Dict, Tuple, List, Optional
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import local_binary_pattern
from skimage.filters import sato, gabor
from skimage.transform import resize

from analyzers.base import BaseAnalyzer
from models.sample import CoreSample


class TextureAnalyzer(BaseAnalyzer):
    """Быстрый экстрактор текстурных признаков по центральной зоне керна (без торцевых засветов)."""

    def __init__(
        self,
        central_slices: int = 5,
        central_zone: Tuple[float, float] = (0.35, 0.65),
        max_filter_size: int = 128,
        gabor_size: int = 96,
        glcm_levels: int = 16,
        angles: Tuple[Tuple[int, int], ...] = ((0, 1), (1, 1), (1, 0), (1, -1)),
        local_window: int = 9,
        lbp_points: int = 8,
        lbp_radius: int = 1,
        edge_erosion_px: int = 3,
        gabor_frequencies: Tuple[float, ...] = (0.08, 0.18),
    ):
        self.central_slices = max(1, central_slices)
        self.central_zone = central_zone
        self.max_filter_size = max_filter_size
        self.gabor_size = gabor_size
        self.glcm_levels = glcm_levels
        self.angles = angles
        self.local_window = local_window
        self.lbp_points = lbp_points
        self.lbp_radius = lbp_radius
        self.edge_erosion_px = edge_erosion_px
        self.gabor_frequencies = gabor_frequencies

    def analyze(self, sample: CoreSample) -> Dict[str, float]:
        n_slices = len(sample.volume)
        indices = self._select_central_indices(n_slices)

        layer_rows: List[Dict[str, float]] = []
        for z in indices:
            img_slice = sample.volume[z]
            external_mask = sample.mask[z] if sample.mask is not None else None
            try:
                feats = self._extract_slice_features(img_slice, external_mask)
                feats["layer"] = float(z)
                layer_rows.append(feats)
            except Exception:
                continue

        if not layer_rows:
            return {}

        layer_df = pd.DataFrame(layer_rows)
        sample.artifacts["texture_layers"] = layer_df

        result: Dict[str, float] = {}
        numeric_cols = [c for c in layer_df.columns if c != "layer"]
        for col in numeric_cols:
            vals = layer_df[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                result[f"tex_{col}"] = float(np.median(vals))

        return result

    def _select_central_indices(self, n_slices: int) -> List[int]:
        """Выбирает индекс строго центрального среза или N срезов из центральной зоны."""
        if self.central_slices == 1 or n_slices <= 3:
            return [n_slices // 2]

        z_min_frac, z_max_frac = self.central_zone
        start = int(n_slices * z_min_frac)
        end = max(start + 1, int(n_slices * z_max_frac))
        raw_idx = np.linspace(start, end - 1, num=min(self.central_slices, end - start))
        return sorted(set(int(round(i)) for i in raw_idx))

    def _extract_slice_features(
        self, image: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        features: Dict[str, float] = {}

        if mask is None:
            mask = self._make_core_mask(image)
        else:
            mask = mask.astype(bool)

        pixels = image[mask].astype(np.float32)
        if pixels.size < 20:
            raise ValueError("Недостаточно пикселей в маске.")

        # 1. Инвариантные статистики
        mean_val = float(pixels.mean())
        std_val = float(pixels.std())
        features["int_cv"] = float(std_val / (mean_val + 1e-6))

        hist = np.bincount(pixels.astype(np.uint8), minlength=256).astype(np.float64)
        prob = hist[hist > 0] / pixels.size
        features["int_entropy"] = float(-np.sum(prob * np.log2(prob)))

        image_f = image.astype(np.float32)
        local_mean = ndi.uniform_filter(image_f, size=self.local_window)
        local_sq_mean = ndi.uniform_filter(np.square(image_f), size=self.local_window)
        local_var = np.maximum(local_sq_mean - np.square(local_mean), 0.0)
        local_std = np.sqrt(local_var)[mask] / (mean_val + 1e-6)
        features["local_rel_std_q95"] = float(np.percentile(local_std, 95))

        # 2. Кроп и робастная нормализация контраста
        texture, texture_mask = self._prepare_normalized_texture(image, mask)
        if texture_mask.sum() < 20:
            raise ValueError("После уменьшения маска слишком мала.")

        inner_mask = ndi.binary_erosion(texture_mask, iterations=self.edge_erosion_px)
        if inner_mask.sum() < 20:
            inner_mask = texture_mask

        # 3. Целевые детекторы: вкрапления, Сато, Габор
        features.update(self._extract_blob_features(texture, inner_mask))
        features.update(self._extract_ridge_features(texture, inner_mask))
        features.update(self._extract_gabor_features(texture, inner_mask))

        # 4. GLCM
        quantized = np.minimum(
            (texture * (self.glcm_levels - 1)).astype(np.uint8),
            self.glcm_levels - 1,
        )
        glcm_values = [
            self._glcm_properties(
                self._glcm_matrix(quantized, texture_mask, dy, dx, self.glcm_levels)
            )
            for dy, dx in self.angles
        ]
        glcm = np.asarray(glcm_values, dtype=np.float64)
        for i, name in enumerate(("contrast", "homogeneity", "energy", "correlation")):
            features[f"glcm_{name}"] = float(np.mean(glcm[:, i]))

        # 5. LBP
        texture_uint8 = np.clip(np.round(texture * 255), 0, 255).astype(np.uint8)
        lbp = local_binary_pattern(
            texture_uint8, P=self.lbp_points, R=self.lbp_radius, method="uniform"
        )
        lbp_values = lbp[texture_mask]
        n_bins = self.lbp_points + 2
        lbp_hist = np.bincount(
            np.clip(lbp_values.astype(np.int32), 0, n_bins - 1), minlength=n_bins
        ).astype(np.float64)
        lbp_hist /= max(1.0, lbp_hist.sum())
        positive = lbp_hist[lbp_hist > 0]
        features["lbp_entropy"] = float(-np.sum(positive * np.log2(positive)))

        return features

    @staticmethod
    def _extract_blob_features(texture: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        vals = texture[mask]
        med = float(np.median(vals))
        mad = max(float(np.median(np.abs(vals - med))) * 1.4826, 1e-4)

        # Двусторонний поиск: ловим и светлые (пирит/кальцит), и темные (поры/органика) включения
        dev = np.abs(texture - med)
        mask_area = float(mask.sum())

        # 1. Мелкие точки (1-4 пикселя) без морфологического стирания — критично для класса "<=1-2%"
        tiny_mask = ((dev > 3.2 * mad) & mask).astype(np.uint8)
        n_tiny, _, stats_tiny, _ = cv2.connectedComponentsWithStats(tiny_mask, connectivity=8)
        tiny_areas = stats_tiny[1:, cv2.CC_STAT_AREA] if n_tiny > 1 else np.array([], dtype=float)
        tiny_areas = tiny_areas[(tiny_areas >= 1) & (tiny_areas <= 6)]

        # 2. Крупные/средние пятна (с очисткой от одиночного шума)
        thresh = 2.8 * mad
        blob_mask = ((dev > thresh) & mask).astype(np.uint8)
        blob_mask = cv2.morphologyEx(blob_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(blob_mask, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([], dtype=float)
        areas = areas[areas >= 2]

        total_blob_area = float(areas.sum()) if areas.size > 0 else 0.0
        peak_val = float(np.percentile(np.abs(vals - med), 99.5))

        return {
            "blobs_count": float(areas.size),
            "blobs_area_ratio": float(total_blob_area / mask_area),
            "blobs_mean_size": float(areas.mean()) if areas.size > 0 else 0.0,
            "blobs_max_size": float(areas.max()) if areas.size > 0 else 0.0,
            "blobs_peak_contrast": float(peak_val / mad),
            "tiny_blobs_count": float(tiny_areas.size),
            "tiny_blobs_ratio": float(tiny_areas.sum() / mask_area) if tiny_areas.size > 0 else 0.0,
        }

    @staticmethod
    def _extract_ridge_features(texture: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        smoothed = ndi.gaussian_filter(texture, sigma=0.7)
        # Ищем как светлые, так и темные прожилки/слои, берем максимум отклика
        #ridge_bright = sato(smoothed, sigmas=(0.5, 1, 2, 3), black_ridges=False)
        #ridge_dark = sato(smoothed, sigmas=(0.5, 1, 2, 3), black_ridges=True)
        ridge_map = sato(smoothed, sigmas=(0.5, 1, 2, 3), black_ridges=False)
        ridge_vals = ridge_map[mask]

        med = float(np.median(ridge_vals))
        active = ridge_vals > (med + 2.0 * np.std(ridge_vals))
        active_vals = ridge_vals[active]

        if active_vals.size >= 5:
            ridge_cv = float(np.std(active_vals) / (np.mean(active_vals) + 1e-6))
        else:
            ridge_cv = 0.0

        # Извилистость / неравномерность слоев: дисперсия направления градиента на активных линиях
        gy, gx = np.gradient(smoothed)
        active_2d = (ridge_map > (med + 2.0 * np.std(ridge_vals))) & mask
        if np.sum(active_2d) >= 10:
            # Удваиваем угол (2*theta), чтобы противоположные стороны линии (0 и pi) не гасили друг друга
            angles2 = 2.0 * np.arctan2(gy[active_2d], gx[active_2d])
            # Круговая дисперсия (0 = идеально параллельные прямые линии, 1 = хаотично изогнутые)
            r_mean = float(np.hypot(np.mean(np.cos(angles2)), np.mean(np.sin(angles2))))
            ridge_angle_disp = 1.0 - r_mean
        else:
            ridge_angle_disp = 1.0

        return {
            "sato_q95": float(np.percentile(ridge_vals, 95)),
            "sato_area_ratio": float(active.mean()),
            "sato_ridge_cv": ridge_cv,
            "sato_angle_disp": ridge_angle_disp,
        }

    def _extract_gabor_features(self, texture: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        h, w = texture.shape
        if max(h, w) > self.gabor_size:
            scale = self.gabor_size / max(h, w)
            new_shape = (max(16, round(h * scale)), max(16, round(w * scale)))
            tex_small = resize(texture, new_shape, order=1, preserve_range=True, anti_aliasing=True)
            mask_small = resize(mask.astype(np.uint8), new_shape, order=0, preserve_range=True) > 0
        else:
            tex_small, mask_small = texture, mask

        thetas = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
        dir_energies = []

        for freq in self.gabor_frequencies:
            freq_energies = []
            for theta in thetas:
                real, imag = gabor(tex_small, frequency=freq, theta=theta)
                mag = np.hypot(real, imag)
                freq_energies.append(float(np.mean(mag[mask_small])))
            dir_energies.append(freq_energies)

        angle_profile = np.mean(np.asarray(dir_energies, dtype=float), axis=0)
        max_e = float(np.max(angle_profile))
        mean_e = float(np.mean(angle_profile))

        return {
            "gabor_max_energy": max_e,
            "gabor_anisotropy": float(max_e / (mean_e + 1e-8)),
        }

    @staticmethod
    def _make_core_mask(image: np.ndarray) -> np.ndarray:
        threshold = max(2, int(np.percentile(image, 1)) + 1)
        initial = image > threshold
        labels, count = ndi.label(initial)
        if count == 0:
            raise ValueError("Не удалось обнаружить область керна.")

        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        largest = int(np.argmax(sizes))
        if sizes[largest] < 20:
            raise ValueError("Обнаруженная область керна слишком мала.")

        mask = ndi.binary_fill_holes(labels == largest)
        if mask.mean() > 0.99 and np.mean(image == 0) > 0.01:
            mask = initial
        if mask.sum() < 20:
            raise ValueError("Маска керна содержит слишком мало пикселей.")
        return mask

    def _prepare_normalized_texture(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise ValueError("Пустая маска.")

        crop = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
        crop_mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

        vals = crop[crop_mask]
        p1, p99 = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
        if p99 - p1 > 1e-5:
            crop = np.clip((crop - p1) / (p99 - p1), 0.0, 1.0)
        else:
            crop = np.clip(crop / 255.0, 0.0, 1.0)

        h, w = crop.shape
        scale = min(1.0, self.max_filter_size / max(h, w))
        if scale < 1.0:
            shape = (max(16, round(h * scale)), max(16, round(w * scale)))
            crop = resize(crop, shape, order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
            crop_mask = (
                resize(crop_mask.astype(np.uint8), shape, order=0, preserve_range=True, anti_aliasing=False) > 0
            )

        return crop, crop_mask

    @staticmethod
    def _glcm_matrix(
        image_q: np.ndarray, mask: np.ndarray, dy: int, dx: int, levels: int
    ) -> Optional[np.ndarray]:
        h, w = image_q.shape
        y0, y1 = max(0, -dy), min(h, h - dy)
        x0, x1 = max(0, -dx), min(w, w - dx)
        if y1 <= y0 or x1 <= x0:
            return None

        a = image_q[y0:y1, x0:x1]
        b = image_q[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        valid = mask[y0:y1, x0:x1] & mask[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        if not np.any(valid):
            return None

        av = a[valid].astype(np.int32)
        bv = b[valid].astype(np.int32)
        codes = np.concatenate((av * levels + bv, bv * levels + av))
        matrix = np.bincount(codes, minlength=levels * levels).reshape(levels, levels)
        total = matrix.sum()
        return matrix.astype(np.float64) / total if total else None

    @staticmethod
    def _glcm_properties(matrix: Optional[np.ndarray]) -> Tuple[float, float, float, float]:
        if matrix is None:
            return (0.0, 0.0, 0.0, 0.0)

        levels, _ = matrix.shape
        idx = np.arange(levels, dtype=np.float64)
        diff = idx[:, None] - idx[None, :]
        diff_sq = np.square(diff)

        contrast = np.sum(matrix * diff_sq)
        homogeneity = np.sum(matrix / (1.0 + diff_sq))
        energy = np.sum(np.square(matrix))

        px = matrix.sum(axis=1)
        py = matrix.sum(axis=0)
        mx, my = np.sum(idx * px), np.sum(idx * py)
        sx = np.sqrt(np.sum(np.square(idx - mx) * px))
        sy = np.sqrt(np.sum(np.square(idx - my) * py))
        corr = (
            (np.sum(matrix * (idx[:, None] - mx) * (idx[None, :] - my)) / (sx * sy))
            if sx > 1e-12 and sy > 1e-12
            else 0.0
        )

        return float(contrast), float(homogeneity), float(energy), float(corr)
