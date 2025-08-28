"""
# api/segmentation.py
# Core segmentation service
"""

import torch
import numpy as np
from PIL import Image
from models.unet import UNet


class SegmentationService:
    """Service class for handling image segmentation operations"""

    def __init__(self):
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_model(self):
        """Load the pre-trained U-Net model"""
        if self.model is None:
            self.model = UNet(n_class=1, firstLayerFilterCount=8, dropoutRate=0.125)
            model_path = "models/attention_unet.pth"
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
        return self.model

    def preprocess_image(self, image: Image.Image, target_size=(512, 512), use_minmax: bool = True):
        """
        Preprocessing inference gray scale image: Return tensor [1,1,H,W] float32 in range [0,1].
        - Do not convert 16-bit to 8-bit.
        - Resize safely for 16-bit.
        - Choose one of two normalization methods:
            * use_minmax=False (default): fixed rescale (/255 or /65535).
            * use_minmax=True: min–max for each image to [0,1].
        """
        arr = np.array(image)

        if arr.ndim == 3:
            arr = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(arr.dtype)
        elif arr.ndim != 2:
            raise ValueError(f"Unsupported image shape: {arr.shape}")

        if arr.dtype == np.uint16:
            pil_gray = Image.fromarray(arr, mode="I;16")
            pil_gray = pil_gray.resize(target_size, resample=Image.Resampling.BILINEAR)
            arr = np.array(pil_gray, dtype=np.uint16)
        else:
            pil_gray = Image.fromarray(arr.astype(np.uint8), mode="L")
            pil_gray = pil_gray.resize(target_size, resample=Image.Resampling.BILINEAR)
            arr = np.array(pil_gray, dtype=np.uint8)

        if use_minmax:
            arr = arr.astype(np.float32)
            mn, mx = float(arr.min()), float(arr.max())
            if mx > mn:
                arr = (arr - mn) / (mx - mn)
            else:
                arr = np.zeros_like(arr, dtype=np.float32)
        else:
            # rescale fixed according to bit-depth
            if arr.dtype == np.uint16:
                arr = arr.astype(np.float32) / 65535.0
            else:  # uint8
                arr = arr.astype(np.float32) / 255.0

        img_tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(torch.float32)
        return img_tensor


    def postprocess_prediction(self, prediction, original_size):
        """Postprocess model prediction to binary mask"""

        probs = torch.sigmoid(prediction)

        # Convert to numpy and squeeze all dimensions properly
        prediction_np = probs.cpu().detach().numpy()

        # Ensure we have a 2D array by squeezing all singleton dimensions
        while prediction_np.ndim > 2:
            prediction_np = np.squeeze(prediction_np)

        # If still not 2D, something is wrong
        if prediction_np.ndim != 2:
            raise ValueError(
                f"Expected 2D prediction array, got shape: {prediction_np.shape}"
            )

        # Calculate optimal threshold like in reference
        optimal_threshold = prediction_np.mean() + 0.5 * prediction_np.std()
        optimal_threshold = np.clip(optimal_threshold, 0.1, 0.9)

        # Apply threshold to get binary mask
        binary_mask = (prediction_np > optimal_threshold).astype(np.float32)

        mask_uint8 = (binary_mask * 255.0).astype(np.uint8)

        if mask_uint8.ndim != 2:
            raise ValueError(
                f"Expected 2D mask array for PIL, got shape: {mask_uint8.shape}"
            )

        mask_image = Image.fromarray(mask_uint8, mode="L")
        mask_image = mask_image.resize(original_size, Image.Resampling.NEAREST)

        return mask_image

    def segment_image(self, image: Image.Image):
        """Perform segmentation on a single image"""
        model = self.load_model()
        original_size = image.size

        preprocessed = self.preprocess_image(image)
        preprocessed = preprocessed.to(self.device)

        with torch.no_grad():
            logits = model(preprocessed)

        pred_mask = self.postprocess_prediction(logits, original_size)

        return pred_mask

    def is_model_loaded(self):
        """Check if model is loaded"""
        return self.model is not None


segmentation_service = SegmentationService()
