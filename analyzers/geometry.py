from pathlib import Path
from typing import Dict, Tuple, Any
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from analyzers.base import BaseAnalyzer
from models.sample import CoreSample


class GeometryAnalyzer(BaseAnalyzer):
    """Анализ геометрических характеристик цилиндрического керна по 3D-объему."""

    def __init__(
        self,
        slice_width: int = 200,
        slice_length: int = 250,
        vol_percentile: float = 40.0,
        slice_percentile: float = 30.0,
        trim_frac: float = 0.15,
        save_plots: bool = False,
        plots_dir: Path = Path("output/geometry_plots"),
    ):
        self.slice_width = slice_width
        self.slice_length = slice_length
        self.vol_percentile = vol_percentile
        self.slice_percentile = slice_percentile
        self.trim_frac = trim_frac
        self.save_plots = save_plots
        self.plots_dir = Path(plots_dir)

    def analyze(self, sample: CoreSample) -> Dict[str, float]:
        # 1. Сегментация (сохраняем маску в sample — пригодится для текстуры!)
        mask3d = self._segment_volume(sample.volume)
        sample.mask = mask3d

        # 2. PCA -> главная ось и ортонормированный базис
        c0, v, u, w = self._compute_pca_axis(mask3d)

        # 3. Косые срезы и субпиксельные углы торцов
        sl1 = self._slice_along_axis(sample.volume, c0, v, u)
        sl2 = self._slice_along_axis(sample.volume, c0, v, w)

        (ang_t1, b_t1), (ang_b1, b_b1) = self._get_end_angles(sl1)
        (ang_t2, b_t2), (ang_b2, b_b2) = self._get_end_angles(sl2)

        non_par_1 = abs(ang_t1 - ang_b1)
        non_par_2 = abs(ang_t2 - ang_b2)

        # Полные пространственные углы наклона торцов
        top_total_angle = self._calc_total_angle(ang_t1, ang_t2)
        bot_total_angle = self._calc_total_angle(ang_b1, ang_b2)

        # 4. Послойная статистика и поиск аномалий
        stats, outliers = self._compute_layer_stats(mask3d)

        # Сохраняем артефакты для графиков
        diag_data = {
            "sl1": sl1,
            "sl2": sl2,
            "angles1": ((ang_t1, b_t1), (ang_b1, b_b1)),
            "angles2": ((ang_t2, b_t2), (ang_b2, b_b2)),
            "stats": stats,
            "outliers": outliers,
        }
        sample.artifacts["geometry"] = diag_data

        if self.save_plots:
            self.save_diagnostics(sample, diag_data)

        # 5. Итоговые признаки для таблицы и классификатора
        return {
            "geom_mean_circularity": float(np.nanmean(stats["circ"])),
            "geom_mean_fill_ratio": float(np.nanmean(stats["fill"])),
            "geom_mean_area_px": float(np.nanmean(stats["area"])),
            "geom_top_angle_s1_deg": float(ang_t1),
            "geom_bot_angle_s1_deg": float(ang_b1),
            "geom_non_par_s1_deg": float(non_par_1),
            "geom_top_angle_s2_deg": float(ang_t2),
            "geom_bot_angle_s2_deg": float(ang_b2),
            "geom_non_par_s2_deg": float(non_par_2),
            "geom_top_angle_total_deg": float(top_total_angle),
            "geom_bot_angle_total_deg": float(bot_total_angle),
            "geom_anomaly_layers_count": float(len(outliers)),
            "geom_anomaly_layers_ratio": float(len(outliers) / mask3d.shape[0]),
        }

    def _segment_volume(self, volume: np.ndarray) -> np.ndarray:
        thr = np.percentile(volume, self.vol_percentile)
        mask3d = volume > thr
        mask3d = ndimage.binary_closing(mask3d)
        mask3d = ndimage.binary_fill_holes(mask3d)
        labeled, num = ndimage.label(mask3d)
        if num == 0:
            return mask3d
        sizes = ndimage.sum(mask3d, labeled, range(1, num + 1))
        return labeled == (np.argmax(sizes) + 1)

    def _compute_pca_axis(
        self, mask3d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z_idx, y_idx, x_idx = np.where(mask3d > 0)
        c0 = np.array([np.mean(z_idx), np.mean(y_idx), np.mean(x_idx)])

        coords_centered = np.vstack([z_idx - c0[0], y_idx - c0[1], x_idx - c0[2]])
        cov = np.cov(coords_centered)
        vals, vecs = np.linalg.eigh(cov)
        v = vecs[:, np.argmax(vals)]

        idx = np.argmin(np.abs(v))
        helper = np.zeros(3)
        helper[idx] = 1.0
        u = np.cross(v, helper)
        u /= np.linalg.norm(u)
        w = np.cross(v, u)
        w /= np.linalg.norm(w)

        return c0, v, u, w

    def _slice_along_axis(
        self,
        data: np.ndarray,
        center: np.ndarray,
        axis_v: np.ndarray,
        side_v: np.ndarray,
    ) -> np.ndarray:
        i = np.linspace(
            -self.slice_length // 2, self.slice_length // 2, int(self.slice_length)
        )
        j = np.linspace(
            -self.slice_width // 2, self.slice_width // 2, int(self.slice_width)
        )
        Jg, Ig = np.meshgrid(j, i)

        map_z = center[0] + Ig * axis_v[0] + Jg * side_v[0]
        map_y = center[1] + Ig * axis_v[1] + Jg * side_v[1]
        map_x = center[2] + Ig * axis_v[2] + Jg * side_v[2]

        return ndimage.map_coordinates(
            data.astype(float),
            [map_z, map_y, map_x],
            order=3,
            prefilter=True,
            mode="constant",
            cval=0.0,
        )

    @staticmethod
    def _subpixel_peak(arr: np.ndarray, idx: int) -> float:
        if idx <= 0 or idx >= len(arr) - 1:
            return float(idx)
        y0, y1, y2 = arr[idx - 1], arr[idx], arr[idx + 1]
        denom = 2 * (2 * y1 - y0 - y2)
        if abs(denom) < 1e-6:
            return float(idx)
        return idx + (y0 - y2) / denom

    def _get_end_angles(
        self, sl: np.ndarray
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        h, w = sl.shape
        thr = (
            np.percentile(sl[sl > 0], self.slice_percentile)
            if sl.max() > 0
            else np.percentile(sl, 50)
        )
        mask = sl > thr

        col_trim = int(w * self.trim_frac)
        top_pts, bot_pts = [], []

        def refine_edge(col_data: np.ndarray, idx: int) -> float:
            lo = max(0, idx - 3)
            hi = min(len(col_data), idx + 4)
            window = col_data[lo:hi].astype(float)
            grad = np.abs(np.gradient(window))
            peak = int(np.argmax(grad))
            return self._subpixel_peak(grad, peak) + lo

        for col in range(col_trim, w - col_trim):
            rows = np.where(mask[:, col])[0]
            if len(rows) < 5:
                continue
            col_data = sl[:, col].astype(float)
            top_pts.append([col, refine_edge(col_data, rows[0])])
            bot_pts.append([col, refine_edge(col_data, rows[-1])])

        if len(top_pts) < 10:
            return (0.0, 0.0), (0.0, 0.0)

        t = np.array(top_pts)
        b = np.array(bot_pts)

        def iqr_mask(arr: np.ndarray, k: float = 1.5) -> np.ndarray:
            q1, q3 = np.percentile(arr[:, 1], [25, 75])
            iqr = q3 - q1
            return (arr[:, 1] >= q1 - k * iqr) & (arr[:, 1] <= q3 + k * iqr)

        t = t[iqr_mask(t)]
        b = b[iqr_mask(b)]

        a_t, b_t = np.polyfit(t[:, 0], t[:, 1], 1)
        a_b, b_b = np.polyfit(b[:, 0], b[:, 1], 1)

        return (
            float(np.degrees(np.arctan(a_t))),
            float(b_t),
        ), (
            float(np.degrees(np.arctan(a_b))),
            float(b_b),
        )

    @staticmethod
    def _calc_total_angle(ang1_deg: float, ang2_deg: float) -> float:
        tan1 = np.tan(np.radians(ang1_deg))
        tan2 = np.tan(np.radians(ang2_deg))
        return float(np.degrees(np.arctan(np.hypot(tan1, tan2))))

    def _compute_layer_stats(
        self, mask3d: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        stats = {k: [] for k in ("area", "perim", "circ", "fill", "cx", "cy")}

        for z in range(mask3d.shape[0]):
            m = mask3d[z].astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                cnt = max(cnts, key=cv2.contourArea)
                area = cv2.contourArea(cnt)
                perim = cv2.arcLength(cnt, True)
                (xc, yc), r = cv2.minEnclosingCircle(cnt)
                stats["area"].append(area)
                stats["perim"].append(perim)
                stats["circ"].append(4 * np.pi * area / (perim**2 + 1e-8))
                stats["fill"].append(area / (np.pi * r**2 + 1e-8))
                stats["cx"].append(xc)
                stats["cy"].append(yc)
            else:
                for k in stats:
                    stats[k].append(np.nan)

        for k in stats:
            stats[k] = np.array(stats[k])

        outliers = np.unique(
            np.concatenate(
                [
                    self._get_outlier_indices(stats["circ"]),
                    self._get_outlier_indices(stats["fill"]),
                ]
            )
        )
        return stats, outliers

    @staticmethod
    def _get_outlier_indices(data: np.ndarray) -> np.ndarray:
        q1, q3 = np.nanpercentile(data, [25, 75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        return np.where((data < low) | (data > high))[0]

    def save_diagnostics(self, sample: CoreSample, diag_data: Dict[str, Any]) -> None:
        """Сохраняет диагностический лист _slices.png."""
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        sl1, sl2 = diag_data["sl1"], diag_data["sl2"]
        (ang_t1, b_t1), (ang_b1, b_b1) = diag_data["angles1"]
        (ang_t2, b_t2), (ang_b2, b_b2) = diag_data["angles2"]
        stats, outliers = diag_data["stats"], diag_data["outliers"]

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f"Анализ керна — {sample.sample_id}", fontsize=14, fontweight="bold")

        x_vals = np.array([0, sl1.shape[1]])
        for idx, (sl, at, bt, ab, bb, title) in enumerate(
                [
                    (sl1, ang_t1, b_t1, ang_b1, b_b1, "Срез 1 & торцы"),
                    (sl2, ang_t2, b_t2, ang_b2, b_b2, "Срез 2 & торцы"),
                ]
        ):
            ax = axes[0, idx]
            ax.imshow(sl, cmap="gray", aspect="auto")
            ax.plot(x_vals, np.tan(np.radians(at)) * x_vals + bt, "r", lw=2, label=f"Top: {at:.1f}°")
            ax.plot(x_vals, np.tan(np.radians(ab)) * x_vals + bb, "g", lw=2, label=f"Bot: {ab:.1f}°")
            ax.set_title(title)
            ax.legend(loc="lower center")

        ax = axes[0, 2]
        sc = ax.scatter(stats["cx"], stats["cy"], c=range(len(stats["cx"])), cmap="viridis", s=7)
        ax.set_title("Дрейф центра (X-Y)")
        fig.colorbar(sc, ax=ax, label="Слой Z")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)

        axes[1, 0].plot(stats["area"], color="steelblue")
        axes[1, 0].set_title("Профиль площади сечения")
        axes[1, 0].grid(True, alpha=0.3)

        for idx, (key, color, title) in enumerate(
                [("circ", "purple", "Круговость"), ("fill", "darkorange", "Заполненность")],
                start=1,
        ):
            ax = axes[1, idx]
            ax.plot(stats[key], color=color, label=title)
            if len(outliers):
                ax.scatter(outliers, stats[key][outliers], color="red", s=30, zorder=5, label="Аномалии")
            ax.axhline(np.nanmedian(stats[key]), color="black", ls="--")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(self.plots_dir / f"{sample.sample_id}_slices.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
