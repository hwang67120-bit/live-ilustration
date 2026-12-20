import json
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

from live import stage_image_request
from live.live_pipeline import pipeline, prepare
from live.live_pipeline.person_validator import clamp_and_validate_person_box
from live.live_pipeline.place_person import place_person_mask, place_person_part_mask
from live.live_pipeline.types import PersonLocationRequest


def test_box_to_mask():
    frame = (60, 80)
    clipped = clamp_and_validate_person_box((-5, 10, 30, 70), PersonLocationRequest(frame), score=0.9)
    assert clipped.clipped
    assert clipped.box == (0, 10, 30, 60)
    local = np.ones((50, 30), dtype=bool)
    for place in (place_person_mask, place_person_part_mask):
        placed = place(local, clipped.box, frame)
        assert placed["pixel_count"] == 1500
        result = clamp_and_validate_person_box(
            clipped.box, PersonLocationRequest(frame), person_mask=placed["mask"]
        )
        assert result.person_mask.shape == frame
        assert result.person_mask[10:, :30].all()
        assert place(local, (-1, 10, 29, 60), frame) is None


def test_render_worker_with_synthetic_weights(tmp_path):
    rgb = np.zeros((64, 96, 3), np.uint8)
    rgb[20:44, 30:66] = (255, 120, 50)
    crop = tmp_path / "crop.png"
    Image.fromarray(rgb).save(crop)
    stage_image_request(crop, tmp_path, {"seconds": 5})
    plan = prepare.full_frame_layout((96, 64))
    plan.update(face_width=36, face_cx=48)
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    alpha = (rgb[:, :, 0] > 0).astype(np.float32)
    np.save(tmp_path / "alpha.npy", alpha)
    zero = np.zeros_like(alpha)
    np.savez(tmp_path / "weights.npz", hair=zero, head=zero, breath=alpha,
             cloth=zero, bangs=zero, ear=zero, ear_pivots=[], neck=[48, 44])
    subprocess.run([sys.executable, "-P", "-X", "utf8", str(pipeline.WORKER),
                    "render", str(tmp_path)], check=True, timeout=60)
    info = json.loads((tmp_path / "render.json").read_text(encoding="utf-8"))
    video = cv2.VideoCapture(str(tmp_path / info["mp4"]))
    try:
        assert video.read()[0]
        assert video.get(cv2.CAP_PROP_FRAME_COUNT) == info["frames"] == 120
    finally:
        video.release()
    with Image.open(tmp_path / info["gif"]) as gif:
        assert gif.is_animated
