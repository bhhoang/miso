"""
# routers/upload.py
# API router for image upload and segmentation
"""

import io
import numpy as np
from PIL import Image
from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from api.segmentation import segmentation_service
from api.metrics import MetricsCalculator
from api.image_processor import ImageProcessor

router = APIRouter()


@router.post("/segment")
async def segment_image(
    image: UploadFile = File(...), ground_truth: UploadFile = File(None)
):
    """
    Segment an uploaded image using the U-Net model

    Args:
        image: Input image file
        ground_truth: Optional ground truth mask for metric calculation

    Returns:
        JSON response with segmentation results, metrics, and overlay images
    """
    try:
        if not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")

        image_data = await image.read()
        original_image = Image.open(io.BytesIO(image_data))
        original_size = original_image.size

        pred_mask = segmentation_service.segment_image(original_image)

        response_data = {
            "success": True,
            "original_image": ImageProcessor.image_to_base64(original_image),
            "prediction_mask": ImageProcessor.image_to_base64(pred_mask),
            "overlay_prediction": ImageProcessor.image_to_base64(
                ImageProcessor.create_overlay(original_image, pred_mask)
            ),
        }

        if ground_truth is not None:
            if not ground_truth.content_type.startswith("image/"):
                raise HTTPException(
                    status_code=400, detail="Ground truth must be an image"
                )

            gt_data = await ground_truth.read()
            gt_image = Image.open(io.BytesIO(gt_data))
            gt_image = gt_image.resize(original_size, Image.Resampling.NEAREST)

            if gt_image.mode != "L":
                gt_image = gt_image.convert("L")

            pred_array = np.array(pred_mask)
            gt_array = np.array(gt_image)

            iou_score = MetricsCalculator.calculate_iou(pred_array, gt_array)
            dice_score = MetricsCalculator.calculate_dice(pred_array, gt_array)

            response_data.update(
                {
                    "ground_truth_mask": ImageProcessor.image_to_base64(gt_image),
                    "overlay_ground_truth": ImageProcessor.image_to_base64(
                        ImageProcessor.create_overlay(
                            original_image, gt_image, color=(0, 255, 0)
                        )
                    ),
                    "comparison_overlay": ImageProcessor.image_to_base64(
                        ImageProcessor.create_comparison_overlay(
                            original_image, pred_mask, gt_image
                        )
                    ),
                    "metrics": {"iou": float(iou_score), "dice": float(dice_score)},
                }
            )

        return JSONResponse(content=response_data)

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": "An error occurred while processing the image.",   
        }

@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": segmentation_service.is_model_loaded()}
