import numpy as np

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from live.live_pipeline.person_validator import clamp_and_validate_person_box
from live.live_pipeline.types import Box, PersonLocationRequest

def run_cpu_tests() -> None:
    req = PersonLocationRequest(
        frame_shape=(1080, 1920),
        min_area_ratio=0.02,
    )

    normal_box: Box = (400, 120, 1400, 980)
    normal_mask = np.zeros(req.frame_shape, dtype=bool)
    normal_mask[120:980, 400:1400] = True
    res_normal = clamp_and_validate_person_box(
        raw_box=normal_box,
        request=req,
        person_mask=normal_mask,
    )

    print("[정상 케이스]", res_normal.box if res_normal else None)

    overflow_box: Box = (-50, 100, 950, 1200)
    res_overflow = clamp_and_validate_person_box(
        raw_box=overflow_box,
        request=req,
        score=0.88,
    )

    print("[경계 클램핑 케이스]", res_overflow.box if res_overflow else None)

    invalid_box: Box = (900, 500, 880, 490)
    res_invalid = clamp_and_validate_person_box(
        raw_box=invalid_box,
        request=req,
        score=0.20,
    )
    print("[불량/과소 케이스]", res_invalid)


if __name__ == "__main__":
    run_cpu_tests()
