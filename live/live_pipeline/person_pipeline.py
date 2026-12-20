from live.live_pipeline.body_region import build_body_region
from live.live_pipeline.person_selector import rep_person_selector
from live.live_pipeline.person_validator import validate_person_detections

from live.live_pipeline.types import (
    PersonDetection,
    PersonLocationRequest,
    BodyRegionRequest,
)

def run_person_pipeline(
    detections: list[PersonDetection],
    request:PersonLocationRequest
) -> BodyRegionRequest:

    valid_persons = validate_person_detections(
        detections=detections,
        request=request,
    )

    rep_person = rep_person_selector(
        persons=valid_persons,
        frame_shape=request.frame_shape,
        select_mode=request.select_mode,
    )

    if rep_person is None:

        return build_body_region(
            primary_box=None,
            frame_shape=request.frame_shape,
            mask=None,
        )

    region = build_body_region(
        primary_box=rep_person.box,
        frame_shape=request.frame_shape,
        mask=rep_person.person_mask,
    )

    return region