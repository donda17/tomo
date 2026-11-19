from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import local_binary_pattern
from skimage.transform import resize

from analyzers.base import BaseAnalyzer
from models.sample import CoreSample


class TextureAnalyzer(BaseAnalyzer):
    """Расчет послойных и агрегированных текстурных признаков неоднородности керна."""

    PROFILE_FEATURES = (
        "int_mean",
        "int_std",
        "local_std_mean",
        "glcm_contrast",
        "anomaly_residual_q95",
    )

    def __init__(
        self,
        max_filter_size: int = 160,
        glcm_levels: int = 16,
        angles: Tuple[Tuple[int, int], ...] = ((0, 1), (1, 1), (1, 0), (1, -1)),
        local_window: int = 9,
        lbp_points: int = 8,
        lbp_radius: int = 1,
    ):
        self.max_filter_size = max_filter_size
        self.glcm_levels = glcm_levels
        self.angles = angles
        self.local_window = local_window
        self.lbp_points = lbp_points
        self.lbp_radius = lbp_radius

    def analyze(self, sample: CoreSample) -> Dict[str, float]:
        n_slices = sample.volume.shape[0]
        layer_rows: List[Dict[str, float]] = []

        for z in range(n_slices):
            img_slice = sample.volume[z]
            external_mask = sample.mask[z] if sample.mask is not None else None

            try:
                feats = self._extract_slice_features(img_slice, external_mask)
                feats["layer"] = float(z)
                layer_rows.append(feats)
            except ValueError:
                continue

        if not layer_rows:
            return {}

        layer_df = pd.DataFrame(layer_rows)
        sample.artifacts["texture_layers"] = layer_df

        return self._aggregate_sample(layer_df, total_layers=n_slices)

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

        # 1. Интенсивность и распределение плотности
        features["core_area_fraction"] = float(mask.mean())
        features["int_mean"] = float(pixels.mean())
        features["int_std"] = float(pixels.std())
        features["int_median"] = float(np.median(pixels))
        features["int_q10"] = float(np.percentile(pixels, 10))
        features["int_q90"] = float(np.percentile(pixels, 90))

        hist = np.bincount(pixels.astype(np.uint8), minlength=256).astype(np.float64)
        prob = hist[hist > 0] / pixels.size
        features["int_entropy"] = float(-np.sum(prob * np.log2(prob)))

        # 2. Локальная неоднородность
        image_f = image.astype(np.float32)
        local_mean = ndi.uniform_filter(image_f, size=self.local_window)
        local_sq_mean = ndi.uniform_filter(image_f * image_f, size=self.local_window)
        local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)
        local_std = np.sqrt(local_var)[mask]

        features["local_std_mean"] = float(local_std.mean())
        features["local_std_q95"] = float(np.percentile(local_std, 95))

        # 3. Уменьшение размера для текстурных фильтров
        texture, texture_mask = self._prepare_texture(image, mask)
        if texture_mask.sum() < 20:
            raise ValueError("После уменьшения маска слишком мала.")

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

        # 6. Локальные аномалии
        local_mean_tex = ndi.uniform_filter(texture, size=self.local_window)
        residual = np.abs(texture - local_mean_tex)
        residual_values = residual[texture_mask]
        q95 = float(np.percentile(residual_values, 95))

        features["anomaly_residual_mean"] = float(residual_values.mean())
        features["anomaly_residual_q95"] = q95
        anomaly_mask = (residual >= q95) & texture_mask
        features["anomaly_pixel_fraction"] = float(anomaly_mask.sum() / texture_mask.sum())

        return features

    def _aggregate_sample(self, layer_df: pd.DataFrame, total_layers: int) -> Dict[str, float]:
        result: Dict[str, float] = {
            "tex_valid_layers": float(len(layer_df)),
            "tex_total_layers": float(total_layers),
        }

        numeric_cols = [c for c in layer_df.columns if c != "layer"]

        for col in numeric_cols:
            values = layer_df[col].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            result[f"tex_{col}__mean"] = float(np.mean(values))
            result[f"tex_{col}__std"] = float(np.std(values))
            result[f"tex_{col}__median"] = float(np.median(values))
            result[f"tex_{col}__q95"] = float(np.percentile(values, 95))
            result[f"tex_{col}__max"] = float(np.max(values))

        for col in self.PROFILE_FEATURES:
            if col not in layer_df.columns:
                continue
            vals = layer_df[col].to_numpy(dtype=float)
            finite = np.isfinite(vals)
            if finite.sum() >= 2:
                result[f"tex_{col}__profile_std"] = float(np.std(vals[finite]))
                adjacent = finite[:-1] & finite[1:]
                if adjacent.any():
                    result[f"tex_{col}__adjacent_diff_mean"] = float(
                        np.mean(np.abs(vals[1:][adjacent] - vals[:-1][adjacent]))
                    )

        return result

    @staticmethod
    def _make_core_mask(image: np.ndarray) -> np.ndarray:
        threshold = max(2, int(np.percentile(image, 1)) + 1)
        initial = image > threshold
        labels, count = ndi.label(initial)
        if count == 0:
            raise ValueError("Не удалось обнаружить область керна.")

        sizes = np.bincount(labels.ravel())
        sizes = 0
        largest = int(np.argmax(sizes))
        if sizes[largest] < 20:
            raise ValueError("Обнаруженная область керна слишком мала.")

        mask = ndi.binary_fill_holes(labels == largest)
        if mask.mean() > 0.99 and np.mean(image == 0) > 0.01:
            mask = initial
        if mask.sum() < 20:
            raise ValueError("Маска керна содержит слишком мало пикселей.")
        return mask

    def _prepare_texture(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise ValueError("Пустая маска.")

        crop = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        crop_mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

        scale = min(1.0, self.max_filter_size / max(crop.shape))
        if scale < 1.0:
            shape = (
                max(16, round(crop.shape[0] * scale)), max(16, round(crop.shape[1] * scale))
            )
            crop = resize(
                crop, shape, order=1, preserve_range=True, anti_aliasing=True
            ).astype(np.float32)
            crop_mask = (
                resize(
                    crop_mask.astype(np.uint8),
                    shape,
                    order=0,
                    preserve_range=True,
                    anti_aliasing=False,
                )
                > 0
            )
        else:
            crop = crop.astype(np.float32)

        return np.clip(crop, 0, 255) / 255.0, crop_mask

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

        levels = matrix.shape[0]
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
