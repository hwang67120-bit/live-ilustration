from pathlib import Path

import torch
import numpy as np

from modules.semanticsam import SemanticSam
from utils.torch_utils import init_model_from_pretrained
from live.live_pipeline.load_rgb_image import load_and_validate_image

def load_see_through_sam(
    model_path: Path,
    device: str | None = None,
) -> SemanticSam:

    if not model_path.is_file():

        raise FileNotFoundError(
            model_path
        )

    if device is None:

        if torch.cuda.is_available():
            device = "cuda"

        else:

            device = "cpu"

    model_args = {
        "class_num": 19
    }

    model = init_model_from_pretrained(
        pretrained_model_name_or_path=str(model_path),
        module_cls=SemanticSam,
        model_args=model_args,
        download_from_hf=False,
    )

    model = model.to(device)

    model.eval()

    return model

def preprocess_see_through_image(
    image_path: Path,
) -> np.ndarray:

    rgb_image = load_and_validate_image(
        image_path
    )

    image = np.array(
        rgb_image,
        dtype=np.uint8
    )

    return image

def predict_see_through_masks(
    model: SemanticSam,
    image: np.ndarray,
) -> np.ndarray:

    with torch.inference_mode():

        preds = model.inference(image)[0]


    part_masks = (
        preds > 0

    ).cpu().numpy()


    return part_masks

