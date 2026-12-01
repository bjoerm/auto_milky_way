import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter

from src.config import AppConfig


class DarktableProcessor:
    def __init__(self, config: AppConfig):
        self.config = config

    def _find_lightcraft_cli(self) -> str:
        """Resolves the lightcraft-cli executable whether given a directory, stem, or full path."""
        raw_path = self.config.paths.lightcraft_cli_path
        p = Path(raw_path)
        
        candidates = []
        if p.is_dir():
            candidates.extend([p / "lightcraft-cli.exe", p / "lightcraft-cli"])
        else:
            candidates.extend([p, p.with_suffix(".exe"), p.parent / "lightcraft-cli.exe"])

        for cand in candidates:
            if cand.is_file():
                return str(cand.resolve())

        # Check in system PATH
        which = shutil.which(raw_path)
        if which:
            return which
        which_exe = shutil.which(f"{raw_path}.exe")
        if which_exe:
            return which_exe

        # Default fallback to original string
        return raw_path

    def convert_to_tiff(self, raw_path: Path, tiff_path: Path) -> bool:
        """Uses darktable-cli or lightcraft-cli to convert RAW to 16-bit TIFF"""
        if tiff_path.exists():
            try:
                tiff_path.unlink()
            except OSError:
                pass

        engine = self.config.paths.raw_engine.lower()
        if engine == "lightcraft":
            return self._convert_with_lightcraft(raw_path, tiff_path)
        else:
            return self._convert_with_darktable(raw_path, tiff_path)

    def _convert_with_darktable(self, raw_path: Path, tiff_path: Path) -> bool:
        """Uses darktable-cli to convert RAW to 16-bit TIFF"""
        cli_path = self.config.paths.darktable_cli_path

        command = [
            cli_path,
            str(raw_path.resolve()).replace('\\', '/'),
            str(tiff_path.resolve()).replace('\\', '/'),
            "--core",
            "--conf", "plugins/imageio/format/tiff/bpp=16"
        ]

        print(f"Converting to TIFF (darktable): {raw_path.name}")
        try:
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"Error processing {raw_path.name}: {result.stderr}")
                return False
            return True
        except FileNotFoundError:
            print(f"Error: Could not find darktable-cli at '{cli_path}'. Is it installed and in PATH?")
            return False
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            return False

    def _convert_with_lightcraft(self, raw_path: Path, tiff_path: Path) -> bool:
        """Uses lightcraft-cli render to develop RAW directly to 16-bit TIFF"""
        cli_path = self._find_lightcraft_cli()
        print(f"Converting to TIFF (lightcraft): {raw_path.name}")

        command = [
            cli_path,
            "render",
            str(raw_path.resolve()),
            "-o", str(tiff_path.resolve()),
            "--opt", "bitDepth=16",
        ]

        if self.config.processing.color_temperature:
            command.extend(["--set", f"wb.temp={self.config.processing.color_temperature}"])

        try:
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"LightCraft render failed: {result.stderr or result.stdout}")
                print("Falling back to darktable...")
                return self._convert_with_darktable(raw_path, tiff_path)

            if tiff_path.exists():
                return True
            else:
                print(f"LightCraft render did not produce expected file {tiff_path}")
                print("Falling back to darktable...")
                return self._convert_with_darktable(raw_path, tiff_path)
        except FileNotFoundError:
            print(f"Error: Could not find lightcraft-cli at '{cli_path}'. Falling back to darktable.")
            return self._convert_with_darktable(raw_path, tiff_path)
        except Exception as e:
            print(f"LightCraft error: {e}. Falling back to darktable.")
            return self._convert_with_darktable(raw_path, tiff_path)

    # -------------------------------------------------------------------------
    # Sky / foreground mask
    # -------------------------------------------------------------------------
    def create_sky_mask(self, img_rgb_16: np.ndarray) -> np.ndarray:
        """Create a robust adaptive sky mask separating sky from ground/trees.
        
        Uses texture energy analysis after point-star removal, adaptive ground
        luminance estimation, and vertical morphological flood-filling from the
        bottom edge.
        """
        base_8bit = (img_rgb_16 / 256).astype(np.uint8) if img_rgb_16.dtype == np.uint16 else img_rgb_16.copy()
        gray = cv2.cvtColor(base_8bit, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape

        scale = 1200.0 / max(h, w) if max(h, w) > 1200 else 1.0
        if scale < 1.0:
            sw, sh = int(w * scale), int(h * scale)
            sgray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = w, h
            sgray = gray

        # Star removal to estimate terrestrial texture without star interference
        star_free = cv2.medianBlur(sgray, 5)
        mean_tex = cv2.blur(star_free.astype(np.float32), (15, 15))
        sq_mean = cv2.blur(star_free.astype(np.float32)**2, (15, 15))
        std_tex = np.sqrt(np.maximum(0.0, sq_mean - mean_tex**2))

        # Reference brightnesses
        top_sky_strip = sgray[:int(sh * 0.2), :]
        sky_ref_p20 = np.percentile(top_sky_strip, 20)

        bottom_strip = sgray[int(sh * 0.85):, :]
        bg_dark = np.percentile(bottom_strip, 65)

        # Adaptive ground threshold
        dark_thresh = min(40, max(5, int(bg_dark * 1.4)))
        if dark_thresh >= sky_ref_p20:
            dark_thresh = max(3, int(sky_ref_p20 * 0.8))

        dark_pixels = (sgray <= dark_thresh).astype(np.uint8)

        # High texture in lower half (trees, foliage silhouetted against light pollution)
        lower_half = np.zeros_like(sgray, dtype=bool)
        lower_half[int(sh * 0.45):, :] = True
        high_texture_ground = lower_half & (std_tex > 8.0) & (sgray < 65)
        dark_pixels = np.bitwise_or(dark_pixels, high_texture_ground.astype(np.uint8))

        # Vertical morphological closing to connect foliage branches to ground
        k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 17))
        dark_closed = cv2.morphologyEx(dark_pixels, cv2.MORPH_CLOSE, k_vert)

        # Flood-fill ground from bottom edge
        flood_mask = np.zeros((sh + 2, sw + 2), np.uint8)
        for x in range(0, sw, 5):
            if dark_closed[-1, x] > 0 and flood_mask[-2, x+1] == 0:
                cv2.floodFill(dark_closed.copy(), flood_mask, (x, sh - 1), 255)
        ground_final = flood_mask[1:-1, 1:-1]

        # Ground can never reach top 20%
        ground_final[:int(sh * 0.2), :] = 0
        k_seal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        ground_final = cv2.morphologyEx(ground_final, cv2.MORPH_CLOSE, k_seal)

        # Keep only sky components connected to the top edge (eliminates holes trapped between tree trunks)
        raw_sky = (ground_final == 0).astype(np.uint8)
        num_sky, sky_labels, _, _ = cv2.connectedComponentsWithStats(raw_sky, connectivity=8)
        top_labels = set(sky_labels[0, :]) | set(sky_labels[:int(sh * 0.1), :].flatten())
        top_labels.discard(0)
        clean_sky = np.zeros_like(raw_sky, dtype=np.float32)
        for lbl in top_labels:
            clean_sky[sky_labels == lbl] = 1.0

        sky_mask_small = clean_sky
        smooth_rad = max(9, int(25 * scale))
        if smooth_rad % 2 == 0:
            smooth_rad += 1
        sky_smooth_small = cv2.GaussianBlur(sky_mask_small, (smooth_rad, smooth_rad), 0)

        if scale < 1.0:
            mask_full = cv2.resize(sky_smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            mask_full = sky_smooth_small

        return np.clip(mask_full, 0.0, 1.0)

    # -------------------------------------------------------------------------
    # Multi-signal Milky Way detection
    # -------------------------------------------------------------------------
    def detect_milky_way(self, img_rgb_16: np.ndarray, sky_mask_1ch: np.ndarray) -> tuple[np.ndarray, float, dict]:
        """Multi-signal Milky Way detection combining:
        1. Difference-of-Gaussians (DoG) star point detector (isolating point sources, rejecting noise & twigs)
        2. Star density map (primary discriminator - LP and clouds have low star density)
        3. Diffuse nebulosity (cool-channel bandpass)
        4. Light pollution model (warm excess model + quadratic horizon falloff)
        5. Structural connected component ridge validation and sigmoid confidence gating
        
        Returns: (mw_mask, mw_confidence, signals_dict)
        """
        h, w = img_rgb_16.shape[:2]
        base_8bit = (img_rgb_16 / 256).astype(np.uint8) if img_rgb_16.dtype == np.uint16 else img_rgb_16.copy()
        gray = cv2.cvtColor(base_8bit, cv2.COLOR_RGB2GRAY)

        scale = 1400.0 / max(h, w) if max(h, w) > 1400 else 1.0
        if scale < 1.0:
            sw, sh = int(w * scale), int(h * scale)
            sgray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
            ssky = cv2.resize(sky_mask_1ch, (sw, sh), interpolation=cv2.INTER_AREA)
            srgb = cv2.resize(base_8bit, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = w, h
            sgray = gray
            ssky = sky_mask_1ch
            srgb = base_8bit

        srgb_f = srgb.astype(np.float32)

        # --- 1. Point Source Stars via Difference of Gaussians (DoG) ---
        g1 = cv2.GaussianBlur(sgray.astype(np.float32), (5, 5), 1.0)
        g2 = cv2.GaussianBlur(sgray.astype(np.float32), (11, 11), 2.5)
        dog = np.maximum(0.0, g1 - g2) * ssky
        sky_dog = dog[ssky > 0.5]
        if len(sky_dog) > 100:
            dog_thresh = max(2.0, np.percentile(sky_dog, 95) * 0.4)
        else:
            dog_thresh = 3.0
        stars = (dog > dog_thresh).astype(np.float32)

        sky_area = (ssky > 0.5).sum()
        star_rate = stars.sum() / (sky_area + 1e-5)

        # --- 2. Star Density Map ---
        dk = max(sh, sw) // 10 * 2 + 1
        star_density = cv2.GaussianBlur(stars, (dk, dk), dk // 4) * ssky
        sd_sky = star_density[ssky > 0.5]

        # --- 3. Localized Nebulosity & Cloud Texture (rejects smooth light pollution & edge steps) ---
        # Erode sky mask slightly when computing gradients/texture so tree & roof silhouettes never trigger false edges
        ssky_inner = cv2.erode((ssky > 0.85).astype(np.float32), np.ones((25, 25), np.uint8))
        if ssky_inner.sum() < 1000:
            ssky_inner = ssky

        srgb_clean = cv2.medianBlur(srgb, 5).astype(np.float32)
        lum = 0.25 * srgb_clean[:, :, 0] + 0.45 * srgb_clean[:, :, 1] + 0.30 * srgb_clean[:, :, 2]

        # Tighter bandpass: k_mid ~ 4% of image, k_bg ~ 18% of image
        # Broad light pollution domes (wider than 18%) are absorbed into flat_bg
        k_mid = max(15, (max(sh, sw) // 35) * 2 + 1)
        k_bg = max(51, (max(sh, sw) // 8) * 2 + 1)
        den_mid = cv2.GaussianBlur(ssky_inner, (k_mid, k_mid), 0) + 1e-5
        den_bg = cv2.GaussianBlur(ssky_inner, (k_bg, k_bg), 0) + 1e-5
        diffuse = cv2.GaussianBlur(lum * ssky_inner, (k_mid, k_mid), 0) / den_mid
        flat_bg = cv2.GaussianBlur(lum * ssky_inner, (k_bg, k_bg), 0) / den_bg
        neb = np.maximum(0.0, diffuse - flat_bg * 0.99) * ssky_inner
        neb_sky = neb[ssky_inner > 0.5]

        # Mid-scale cloud/dust-lane texture (high in Milky Way, near-zero in smooth light pollution)
        k_tex = max(11, (max(sh, sw) // 60) * 2 + 1)
        den_tex = cv2.GaussianBlur(ssky_inner, (k_tex, k_tex), 0) + 1e-5
        tex_local = np.abs(diffuse - cv2.GaussianBlur(lum * ssky_inner, (k_tex, k_tex), 0) / den_tex)
        tex_smooth = (cv2.GaussianBlur(tex_local * ssky_inner, (k_mid, k_mid), 0) / den_mid) * ssky_inner
        tex_sky = tex_smooth[ssky_inner > 0.5]
        tex_norm = np.clip(
            (tex_smooth - np.percentile(tex_sky, 25)) / (np.percentile(tex_sky, 95) - np.percentile(tex_sky, 25) + 1e-5),
            0.0, 1.0
        ) if len(tex_sky) > 0 else np.zeros_like(tex_smooth)

        # --- 4. Light Pollution Model (suppresses smooth warm horizon domes) ---
        warm_excess = np.maximum(0.0, srgb_clean[:, :, 0] - srgb_clean[:, :, 2]) / (
            srgb_clean[:, :, 1] + srgb_clean[:, :, 2] + 10.0
        ) * ssky_inner
        lp_model = (cv2.GaussianBlur(warm_excess, (k_bg, k_bg), 0) / den_bg) * ssky_inner
        lp_sky = lp_model[ssky_inner > 0.5]
        lp_max = np.percentile(lp_sky, 98) if len(lp_sky) > 0 and np.max(lp_sky) > 0 else 1.0
        lp_norm = np.clip(lp_model / (lp_max + 1e-5), 0.0, 1.0)
        lp_penalty = np.clip(1.0 - (0.85 * self.config.processing.mw_lp_suppression_strength) * lp_norm, 0.0, 1.0)

        # Signal normalization
        sd_min = np.percentile(sd_sky, 15) if len(sd_sky) > 0 else 0.0
        sd_max = np.percentile(sd_sky, 98) if len(sd_sky) > 0 else 1.0
        sd_norm = np.clip((star_density - sd_min) / (sd_max - sd_min + 1e-5), 0.0, 1.0)

        neb_min_v = np.percentile(neb_sky, 35) if len(neb_sky) > 0 else 0.0
        neb_max_v = np.percentile(neb_sky, 98) if len(neb_sky) > 0 else 1.0
        neb_norm = np.clip((neb - neb_min_v) / (neb_max_v - neb_min_v + 1e-5), 0.0, 1.0)

        cfg = self.config.processing
        # Require localized nebulosity ridge AND cloud texture, penalized by warm LP
        candidate = neb_norm * (0.35 + 0.65 * tex_norm) * lp_penalty * ssky_inner
        cand_sky = candidate[ssky_inner > 0.5]

        c_p50 = np.percentile(cand_sky, 50) if len(cand_sky) > 0 else 0.0
        c_p65 = np.percentile(cand_sky, 65) if len(cand_sky) > 0 else 0.0
        c_p97 = np.percentile(cand_sky, 97) if len(cand_sky) > 0 else 1.0
        core_thresh = c_p50 + 0.45 * (c_p97 - c_p50)
        binary_core = (candidate > core_thresh).astype(np.uint8)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        binary_closed = cv2.morphologyEx(binary_core, cv2.MORPH_CLOSE, k_close)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_closed, connectivity=8)
        best_span = 0.0
        best_area = 0
        for i in range(1, num_labels):
            w_box = stats[i, cv2.CC_STAT_WIDTH]
            h_box = stats[i, cv2.CC_STAT_HEIGHT]
            span = np.sqrt(w_box**2 + h_box**2) / max(sh, sw)
            if span > best_span:
                best_span = span
                best_area = stats[i, cv2.CC_STAT_AREA]

        best_area_ratio = best_area / (sky_area + 1e-5)

        # --- 5. Sigmoid Confidence Gate ---
        if star_rate < 0.048 or (best_span < 0.28 and best_area_ratio < 0.06):
            mw_confidence = 0.0
        else:
            s_factor = 1.0 / (1.0 + np.exp(- (star_rate - 0.053) / 0.005))
            geom_factor = max(
                1.0 / (1.0 + np.exp(- (best_span - 0.32) / 0.04)),
                1.0 / (1.0 + np.exp(- (best_area_ratio - 0.08) / 0.02))
            )
            conf = float(s_factor * geom_factor)
            mw_confidence = conf if conf >= cfg.mw_confidence_threshold else 0.0

        # Generate Milky Way mask (tight 65th-percentile cutoff + drop tiny isolated star dots)
        if mw_confidence < cfg.mw_confidence_threshold:
            mw_small = np.zeros((sh, sw), dtype=np.float32)
            print(f"[Milky Way Detection] No prominent Milky Way band detected (Confidence: {mw_confidence:.2f}, stars={star_rate:.4f}, span={best_span:.1%}). Original sky preserved.")
        else:
            raw_mask = np.clip((candidate - c_p65) / (c_p97 - c_p65 + 1e-5), 0.0, 1.0)
            # Filter out tiny isolated bright-star dots (< 0.8% of sky area)
            bin_m = (raw_mask > 0.1).astype(np.uint8)
            n_m, lbl_m, st_m, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
            keep_m = np.zeros_like(raw_mask)
            for idx in range(1, n_m):
                if st_m[idx, cv2.CC_STAT_AREA] >= sky_area * 0.008:
                    keep_m[lbl_m == idx] = 1.0
            raw_mask = raw_mask * keep_m
            mw_small = cv2.GaussianBlur(raw_mask ** cfg.milky_way_mask_exponent, (25, 25), 0) * (ssky ** 2) * mw_confidence
            print(f"[Milky Way Detection] Prominent Milky Way detected (Confidence: {mw_confidence:.2f}, Span: {best_span:.1%}, Area: {best_area_ratio:.1%}).")

        if scale < 1.0:
            mw_mask = cv2.resize(mw_small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            mw_mask = mw_small

        mw_mask = np.clip(mw_mask, 0.0, 1.0) * (sky_mask_1ch ** 2)

        signals_dict = {
            "star_density": cv2.resize(sd_norm, (w, h), interpolation=cv2.INTER_LINEAR),
            "nebulosity": cv2.resize(neb_norm, (w, h), interpolation=cv2.INTER_LINEAR),
            "lp_model": cv2.resize(lp_norm, (w, h), interpolation=cv2.INTER_LINEAR),
            "mw_mask": mw_mask,
            "confidence": mw_confidence
        }

        return mw_mask, mw_confidence, signals_dict

    # -------------------------------------------------------------------------
    # Astrophotography "Popping" Enhancement pipeline
    # -------------------------------------------------------------------------
    def enhance_milky_way(self, img_rgb: np.ndarray, sky_mask: np.ndarray, 
                           mw_mask: np.ndarray, mw_confidence: float = 1.0) -> np.ndarray:
        """Applies astrophotography popping enhancements to the isolated Milky Way region:
        1. Background sky dehaze / pedestal subtraction (clearing murky airglow & LP haze)
        2. Multi-scale clarity (unsharp masking for dust lanes & star clouds)
        3. Adaptive CLAHE for local micro-contrast
        4. Targeted luminance lift on the core
        5. Color vibrance and galactic core warmth
        """
        base_8bit = (img_rgb / 256).astype(np.uint8) if img_rgb.dtype == np.uint16 else img_rgb.copy()

        # If confidence is zero or no mask, keep original image completely untouched
        if mw_confidence < self.config.processing.mw_confidence_threshold or mw_mask.max() == 0:
            return base_8bit

        cfg = self.config.processing

        # Work in Lab color space
        lab = cv2.cvtColor(base_8bit, cv2.COLOR_RGB2LAB).astype(np.float32)
        L, A, B = cv2.split(lab)

        # 1. Frequency Separation & Edge-Preserving Sky Denoising
        # Separates smooth celestial clouds from high-ISO sensor grain while preserving point stars
        if cfg.sky_denoise_strength > 0:
            L_u8 = np.clip(L, 0, 255).astype(np.uint8)
            L_denoised = cv2.bilateralFilter(
                L_u8, d=9, sigmaColor=float(cfg.sky_denoise_strength), sigmaSpace=9
            ).astype(np.float32)
            star_layer = np.maximum(np.float32(0.0), L - L_denoised)
            # Only re-add true star peaks (> 4.0) to avoid re-introducing pixel grain
            star_layer_clean = np.where(star_layer > np.float32(4.0), star_layer, np.float32(0.0)).astype(np.float32)
        else:
            L_denoised = L
            star_layer_clean = np.zeros_like(L, dtype=np.float32)

        # 2. Adaptive Sky Background Dehaze / Black Point Calibration
        sky_l_vals = L_denoised[sky_mask > 0.5]
        sky_pedestal = np.percentile(sky_l_vals, 15) if len(sky_l_vals) > 0 else 20.0
        sky_med_l = float(np.median(sky_l_vals)) if len(sky_l_vals) > 0 else 30.0
        adaptive_dehaze = cfg.sky_dehaze_strength * float(np.clip(sky_med_l / 35.0, 0.8, 1.5))
        L_dehazed = np.maximum(np.float32(0.0), L_denoised - np.float32(sky_pedestal * adaptive_dehaze) * sky_mask)

        # 3. Broad-Scale Volume Clarity using normalized convolution (prevents bright halos along trees/roofs)
        blur_mid = cv2.GaussianBlur(L_dehazed * sky_mask, (45, 45), 15.0) / (
            cv2.GaussianBlur(sky_mask, (45, 45), 15.0) + np.float32(1e-5)
        )
        blur_broad = cv2.GaussianBlur(L_dehazed * sky_mask, (91, 91), 35.0) / (
            cv2.GaussianBlur(sky_mask, (91, 91), 35.0) + np.float32(1e-5)
        )
        clarity_broad = (blur_mid - blur_broad) * sky_mask

        clarity_boost = clarity_broad * np.float32(cfg.mw_clarity_broad_strength)
        if cfg.mw_clarity_fine_strength > 0:
            blur_fine = cv2.GaussianBlur(L_dehazed * sky_mask, (15, 15), 5.0) / (
                cv2.GaussianBlur(sky_mask, (15, 15), 5.0) + np.float32(1e-5)
            )
            clarity_boost = clarity_boost + (L_dehazed - blur_fine) * sky_mask * np.float32(cfg.mw_clarity_fine_strength)

        L_clarity = L_dehazed + clarity_boost * (mw_mask * mw_confidence)

        # 4. Smooth CLAHE local contrast on larger grid to prevent noise amplification
        # Fill foreground with local sky luminance (blur_mid) before CLAHE so horizon tiles don't halo
        L_for_clahe = L_clarity * sky_mask + blur_mid * (np.float32(1.0) - sky_mask)
        clahe = cv2.createCLAHE(
            clipLimit=cfg.clahe_clip_limit,
            tileGridSize=(cfg.clahe_tile_grid_size, cfg.clahe_tile_grid_size)
        )
        L_u8 = np.clip(L_for_clahe, 0, 255).astype(np.uint8)
        L_clahe = clahe.apply(L_u8).astype(np.float32)

        blend_factor = np.float32(0.65) * mw_mask * np.float32(mw_confidence)
        L_mw = L_clarity * (np.float32(1.0) - blend_factor) + L_clahe * blend_factor

        # 5. Adaptive Core Luminance Lift (prevents blowing out already-bright skies like DSC04446v0) + Star Reintegration
        adaptive_lift = cfg.mw_core_luminance_boost * float(np.clip((55.0 - sky_med_l) / 30.0, 0.10, 1.0))
        lift = np.float32(1.0) + np.float32(adaptive_lift * mw_confidence * cfg.milky_way_brightness_multiplier) * mw_mask
        L_mw = np.clip(L_mw * lift + star_layer_clean * np.float32(0.85), 0, 255).astype(np.float32)

        # Sky blend: Foreground remains untouched
        L_final = (L * (np.float32(1.0) - sky_mask) + L_mw * sky_mask).astype(np.float32)

        # 6. Color Grading (cool navy background sky + warm golden/magenta core)
        vibrance = np.float32(cfg.mw_vibrance_boost * mw_confidence) * mw_mask
        B_sky = B - np.float32(3.5) * sky_mask * (np.float32(1.0) - np.float32(0.7) * mw_mask)
        A_boost = A + (A - np.float32(128.0)) * (vibrance * np.float32(1.1)) + np.float32(1.2) * mw_mask
        B_boost = B_sky + (B_sky - np.float32(128.0)) * (vibrance * np.float32(0.9)) + np.float32(3.0) * mw_mask

        # Color temperature adjustment
        b_scale = 5000 / cfg.color_temperature
        r_scale = cfg.color_temperature / 5000
        A_boost = A_boost * (np.float32(1.0) + np.float32((r_scale - 1.0) * 0.3) * mw_mask)
        B_boost = B_boost * (np.float32(1.0) + np.float32((b_scale - 1.0) * 0.3) * mw_mask)

        A_final = (A * (np.float32(1.0) - sky_mask) + A_boost * sky_mask).astype(np.float32)
        B_final = (B * (np.float32(1.0) - sky_mask) + B_boost * sky_mask).astype(np.float32)

        # Smooth chrominance in sky to eliminate colored blotches
        if cfg.sky_denoise_strength > 0:
            A_denoised = cv2.bilateralFilter(np.clip(A_final, 0, 255).astype(np.uint8), 7, 10, 7).astype(np.float32)
            B_denoised = cv2.bilateralFilter(np.clip(B_final, 0, 255).astype(np.uint8), 7, 10, 7).astype(np.float32)
            A_final = (A * (np.float32(1.0) - sky_mask) + A_denoised * sky_mask).astype(np.float32)
            B_final = (B * (np.float32(1.0) - sky_mask) + B_denoised * sky_mask).astype(np.float32)

        enhanced_lab = cv2.merge([L_final, A_final, B_final])
        enhanced_rgb = cv2.cvtColor(np.clip(enhanced_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

        return enhanced_rgb

    # -------------------------------------------------------------------------
    # Main processing pipeline
    # -------------------------------------------------------------------------
    def process_image(self, raw_path: Path, output_path: Path) -> bool:
        print(f"Processing {raw_path.name}...")
        tiff_path = output_path.with_suffix('.tif')

        # 1. Convert to TIFF
        if not self.convert_to_tiff(raw_path, tiff_path):
            return False

        print("Detecting Milky Way and applying enhancements...")
        # 2. Read TIFF
        img_rgb_16 = tifffile.imread(str(tiff_path))

        # 3. Create Sky Mask
        sky_mask_1ch = self.create_sky_mask(img_rgb_16)
        mask_float = np.stack([sky_mask_1ch] * 3, axis=2)

        # 4. Detect Milky Way
        mw_mask, mw_confidence, signals_dict = self.detect_milky_way(img_rgb_16, sky_mask_1ch)

        # 5. Enhance Sky with MW mask
        enhanced_sky = self.enhance_milky_way(img_rgb_16, sky_mask_1ch, mw_mask, mw_confidence)

        # 6. Foreground (original converted to 8-bit)
        foreground = (img_rgb_16 / 256).astype(np.uint8)

        # 7. Save debug detection visualizations
        try:
            debug_dir = output_path.parent / "debug"
            debug_dir.mkdir(exist_ok=True)

            combined_mask = mw_mask * sky_mask_1ch
            debug_img = foreground.copy()

            if mw_confidence >= self.config.processing.mw_confidence_threshold:
                # Semi-transparent red overlay on detected Milky Way structures
                red_overlay = np.zeros_like(debug_img)
                red_overlay[:] = [255, 0, 0]

                debug_img = (debug_img.astype(np.float32) * (1.0 - 0.45 * combined_mask[:, :, np.newaxis]) +
                             red_overlay.astype(np.float32) * (0.45 * combined_mask[:, :, np.newaxis])).astype(np.uint8)

                # Bounding boxes around detected regions
                binary_mw = (combined_mask > 0.1).astype(np.uint8) * 255
                contours, _ = cv2.findContours(binary_mw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for contour in contours:
                    if cv2.contourArea(contour) > 5000:
                        x, y, w, h = cv2.boundingRect(contour)
                        cv2.rectangle(debug_img, (x, y), (x + w, y + h), (255, 0, 0), 5)

                status_txt = f"MW CONFIDENCE: {mw_confidence:.2f}"
                col = (0, 255, 0)
            else:
                status_txt = "NO MILKY WAY DETECTED (Original Preserved)"
                col = (0, 165, 255)

            debug_bgr = cv2.cvtColor(debug_img, cv2.COLOR_RGB2BGR)
            cv2.putText(debug_bgr, status_txt, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3)
            debug_path = debug_dir / f"{raw_path.stem}_debug.jpg"
            cv2.imwrite(str(debug_path), debug_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            # Save individual signal visualizations
            self._save_signal_debug(raw_path, debug_dir, signals_dict)
        except Exception as e:
            print(f"Warning: Failed to generate/save debug image: {e}")

        # 8. Blend sky and foreground
        final_img = (enhanced_sky * mask_float + foreground * (1.0 - mask_float)).astype(np.uint8)

        # 9. Save final output image
        final_bgr = cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), final_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        # 10. Save comparison image
        comparison_dir = output_path.parent / "comparison"
        comparison_dir.mkdir(exist_ok=True)

        orig_bgr = cv2.cvtColor(foreground, cv2.COLOR_RGB2BGR)
        comparison_img = cv2.hconcat([orig_bgr, final_bgr])

        comparison_path = comparison_dir / f"{raw_path.stem}_comparison.jpg"
        cv2.imwrite(str(comparison_path), comparison_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        # Cleanup temp TIFF
        try:
            tiff_path.unlink()
        except OSError:
            pass

        print(f"Successfully processed {raw_path.name} -> {output_path.name}")
        return True

        # 10. Save comparison image
        comparison_dir = output_path.parent / "comparison"
        comparison_dir.mkdir(exist_ok=True)

        orig_bgr = cv2.cvtColor(foreground, cv2.COLOR_RGB2BGR)
        comparison_img = cv2.hconcat([orig_bgr, final_bgr])

        comparison_path = comparison_dir / f"{raw_path.stem}_comparison.jpg"
        cv2.imwrite(str(comparison_path), comparison_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        # Cleanup temp TIFF
        try:
            tiff_path.unlink()
        except OSError:
            pass

        print(f"Successfully processed {raw_path.name} -> {output_path.name}")
        return True

    def _save_signal_debug(self, raw_path: Path, debug_dir: Path, signals: dict):
        """Save individual detection signal visualizations directly from precomputed signals."""
        try:
            # Star density
            sd_vis = (np.clip(signals["star_density"], 0, 1) * 255).astype(np.uint8)
            sd_colored = cv2.applyColorMap(sd_vis, cv2.COLORMAP_HOT)
            cv2.imwrite(str(debug_dir / f"{raw_path.stem}_stars.jpg"), sd_colored,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85])

            # Light pollution model
            lp_vis = (np.clip(signals["lp_model"], 0, 1) * 255).astype(np.uint8)
            lp_colored = cv2.applyColorMap(lp_vis, cv2.COLORMAP_INFERNO)
            cv2.imwrite(str(debug_dir / f"{raw_path.stem}_lightpollution.jpg"), lp_colored,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85])

            # Nebulosity
            nb_vis = (np.clip(signals["nebulosity"], 0, 1) * 255).astype(np.uint8)
            nb_colored = cv2.applyColorMap(nb_vis, cv2.COLORMAP_VIRIDIS)
            cv2.imwrite(str(debug_dir / f"{raw_path.stem}_nebulosity.jpg"), nb_colored,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85])

            # Combined MW mask
            mw_vis = (np.clip(signals["mw_mask"], 0, 1) * 255).astype(np.uint8)
            mw_colored = cv2.applyColorMap(mw_vis, cv2.COLORMAP_MAGMA)
            cv2.imwrite(str(debug_dir / f"{raw_path.stem}_mwmask.jpg"), mw_colored,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        except Exception as e:
            print(f"Warning: Failed to save signal debug images: {e}")

    def run_batch(self):
        input_dir = Path(self.config.paths.input_dir)
        output_dir = Path(self.config.paths.output_dir)

        if not input_dir.exists():
            input_dir.mkdir(parents=True, exist_ok=True)

        # Clean output folder on start
        if output_dir.exists():
            print(f"Cleaning existing files in output directory: {output_dir}")
            for item in output_dir.iterdir():
                try:
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)
                except Exception as e:
                    print(f"Warning: could not delete {item}: {e}")
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

        raw_files = list(set(list(input_dir.glob("*.arw")) + list(input_dir.glob("*.ARW"))))

        if not raw_files:
            print(f"No .arw files found in '{input_dir}'. Please add some test files.")
            return

        print(f"Found {len(raw_files)} raw files to process.")

        for raw_file in raw_files:
            output_file = output_dir / f"{raw_file.stem}_processed.jpg"
            self.process_image(raw_file, output_file)
