"""
# api/image_processor.py
# Image processing utilities
"""

import io
import base64
import numpy as np
from PIL import Image


class ImageProcessor:
    """Utility class for image processing operations"""

    @staticmethod
    def create_overlay(original_image, mask, color=(255, 0, 0), alpha=0.3, threshold=0.5):
        """Create overlay of mask on original image"""
        arr = np.array(original_image)
        if arr.ndim == 2:  # grayscale
            arr = np.stack([arr]*3, axis=-1)
        
        if arr.ndim == 3 and arr.shape[2] == 4:  # RGBA
            arr = arr[..., :3]

        if arr.dtype == np.uint16:
            arr = (arr / 257).astype(np.uint8)   # 65535->255
        elif np.issubdtype(arr.dtype, np.floating):
            if arr.max() <= 1.0 + 1e-6:
                arr = (arr * 255).clip(0,255).astype(np.uint8)
            else:
                arr = arr.clip(0,255).astype(np.uint8)

        # Mask -> boolean
        m = np.array(mask)
        if m.ndim == 3:
            m = m[...,0]
        if np.issubdtype(m.dtype, np.floating):
            mb = m > threshold
        else:
            mb = m > 127

        # Apply overlay
        overlay = arr.copy()
        c = np.array(color, dtype=np.float32)
        overlay[mb] = (
            overlay[mb].astype(np.float32) * (1 - alpha) + c * alpha
        ).astype(np.uint8)

        return Image.fromarray(overlay, mode="RGB")

    @staticmethod
    def create_comparison_overlay(original_image, prediction_mask, ground_truth_mask, 
                                 pred_color=(255, 0, 0), gt_color=(0, 255, 0),  both_color=(255, 255, 0), alpha=0.3,
                                 pred_threshold=0.5, gt_threshold=0.5):
        """Create comparison overlay showing both prediction and ground truth masks"""
         # --- Convert base image to RGB uint8 safely ---
        base = np.array(original_image)

        # If grayscale
        if base.ndim == 2:
            base = np.stack([base]*3, axis=-1)

        # If RGBA (4 channels), drop alpha
        if base.ndim == 3 and base.shape[2] == 4:
            base = base[..., :3]

        # dtype handling
        if base.dtype == np.uint16:
            base = (base / 257.0).astype(np.uint8)
        elif np.issubdtype(base.dtype, np.floating):
            mx = float(base.max()) if base.size else 1.0
            if mx <= 1.0 + 1e-6:
                base = np.clip(base, 0, 1) * 255.0
            base = np.clip(base, 0, 255).astype(np.uint8)
        else:
            base = np.clip(base, 0, 255).astype(np.uint8)

        H, W = base.shape[:2]

        # --- Helper: to boolean mask with sensible thresholds ---
        def to_bool_mask(m, thr):
            m = np.array(m)
            # resize to match base if needed
            if m.shape[:2] != (H, W):
                pil_mode = "L"
                if m.ndim == 3 and m.shape[2] > 1:
                    m = m[..., 0]
                m = Image.fromarray(m.astype(np.uint16) if m.dtype == np.uint16 else m.astype(np.uint8), mode=pil_mode)
                m = m.resize((W, H), resample=Image.Resampling.NEAREST)
                m = np.array(m)

            if m.ndim == 3:  # take one channel if mask is RGB
                m = m[..., 0]

            if np.issubdtype(m.dtype, np.floating):
                return m > float(thr)
            else:
                # binary 0/1 case
                if m.max() <= 1:
                    return m.astype(bool)
                # 8/16-bit intensity mask
                return m > 127

        pred_b = to_bool_mask(prediction_mask, pred_threshold)
        gt_b   = to_bool_mask(ground_truth_mask, gt_threshold)

        pred_only = pred_b & ~gt_b
        gt_only   = gt_b & ~pred_b
        both      = pred_b & gt_b

        out = base.astype(np.float32)

        pc = np.array(pred_color, dtype=np.float32)
        gc = np.array(gt_color,   dtype=np.float32)
        bc = np.array(both_color, dtype=np.float32)

        if pred_only.any():
            out[pred_only] = out[pred_only] * (1 - alpha) + pc * alpha
        if gt_only.any():
            out[gt_only]   = out[gt_only]   * (1 - alpha) + gc * alpha
        if both.any():
            out[both]      = out[both]      * (1 - alpha) + bc * alpha

        return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB")
    @staticmethod
    def image_to_base64(image: Image.Image):
        """Convert PIL Image to base64 string"""
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"
