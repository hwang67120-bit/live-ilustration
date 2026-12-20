from dataclasses import replace

import numpy as np
import pytest

from live.live_pipeline.body_region import build_body_region
from live.live_pipeline.load_rgb_image import compute_image_bounds
from live.live_pipeline.person_pipeline import run_person_pipeline
from live.live_pipeline.person_selector import (
    center_distance,
    rep_person_selector,
    select_primary_box,
)

from live.live_pipeline.person_validator import (
    clamp_and_validate_person_box,
    clamp_box_to_part_frame,
    validate_person_detections,
)

from live.live_pipeline.types import (
    BodyRegionRequest,
    PersonLocationRequest,
    PersonDetection,
)

def test_largest_uses_area_and_keeps_all_boxes():
    boxes = [(0, 0, 90, 2), (10, 10, 50, 50)]
    result = select_primary_box(boxes, (100, 100))
    assert result.primary_box == boxes[1]
    assert result.boxes == tuple(boxes)
    assert result.person_count == 2


def test_center_uses_height_then_width():
    boxes = ((0, 0, 60, 50), (90, 20, 110, 40))
    frame = (60, 200)
    assert center_distance(boxes[1], frame) == 0.0
    result = select_primary_box(boxes, frame, "center_primary")
    assert result.primary_box == boxes[1]
    assert result.boxes == boxes


@pytest.mark.parametrize("mode", ["largest", "center_primary"])
def test_empty_selection(mode):
    result = select_primary_box([], (60, 200), mode)
    assert (result.person_count, result.boxes, result.primary_box) == (0, (), None)


def test_unknown_mode():
    with pytest.raises(ValueError):
        select_primary_box([], (60, 200), "typo")


def test_person_thresholds_after_clipping():
    rep = PersonLocationRequest((100, 100))
    assert clamp_and_validate_person_box((10, 10, 50, 50), rep, 0.2) is None
    assert clamp_and_validate_person_box((0, 0, 5, 5), rep, 0.9) is None
    assert clamp_and_validate_person_box((-90, 0, 19, 10), rep) is None
    result = clamp_and_validate_person_box((-90, 0, 20, 10), rep, 0.5)
    assert result.clipped and result.box == (0, 0, 20, 10)
    strict = PersonLocationRequest((100, 100), min_box_size=11)
    assert clamp_and_validate_person_box((0, 0, 20, 10), strict) is None


def test_invalid_box_and_frame():
    req = PersonLocationRequest((60, 100))
    assert clamp_and_validate_person_box((20, 5, 10, 50), req) is None
    assert clamp_and_validate_person_box((0, 0, float("nan"), 50), req) is None
    assert clamp_and_validate_person_box((0, 0, 20, 50), PersonLocationRequest((0, 100))) is None


def test_part_keeps_fractional_coordinates():
    result = clamp_box_to_part_frame((75.5, 10, 120, 65), (60, 100))
    assert result["box"] == (75.5, 10, 100, 60)
    assert result["center"] == (87.75, 35)
    assert result["clipped"]


def test_mask_must_match_frame():
    req = PersonLocationRequest((60, 100))
    for shape in ((100, 60), (60, 100, 1)):
        mask = np.zeros(shape, dtype=bool)
        assert clamp_and_validate_person_box((0, 0, 20, 50), req, person_mask=mask) is None


def test_image_dimensions():
    assert compute_image_bounds(np.zeros((60, 100, 3)))["exclusive"] == (100, 60)
    with pytest.raises(ValueError):
        compute_image_bounds(np.zeros((1, 60, 100, 3)))


# 1. 테스트용 인물 데이터 생성
@pytest.fixture
def two_people():
    frame = (100, 200)
    request = PersonLocationRequest(frame)

    # 인물 A 마스크
    mask_a = np.zeros(frame, dtype=bool)
    mask_a[5:50, 10:40] = True

    # 인물 B 마스크
    mask_b = np.zeros(frame, dtype=bool)
    mask_b[42:58, 95:105] = True

    # 인물 A 검증
    a = clamp_and_validate_person_box(
        (-10, 0, 60, 60),
        request,
        score=0.91,
        person_mask=mask_a,
    )

    # 인물 B 검증
    b = clamp_and_validate_person_box(
        (90, 40, 110, 60),
        request,
        score=0.95,
        person_mask=mask_b,
    )

    # 테스트 데이터 자체의 유효성 검사
    assert a is not None and b is not None

    assert a.box == (0, 0, 60, 60) and a.clipped

    assert a.person_mask is mask_a
    assert b.person_mask is mask_b

    return a, b


# 2. 대표 인물 선택 및 마스크 연결 검사
@pytest.mark.parametrize("mode", ["largest", "center_primary"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("container", [list, tuple])
def test_selected_person_keeps_mask(
    two_people,
    mode,
    reverse,
    container,
):
    a, b = two_people

    # 인물 목록 생성 및 순서 변경
    persons = container([b, a] if reverse else [a, b])

    # 예상되는 대표 인물
    expected = a if mode == "largest" else b

    # 원본 마스크 보관
    original_mask = expected.person_mask
    original_pixels = original_mask.copy()

    # 대표 인물 선택
    selected = rep_person_selector(
        persons,
        (100, 200),
        mode,
    )

    # 대표 인물 객체 및 마스크 일치 검사
    assert selected is expected
    assert selected.person_mask is original_mask

    # 신체 영역 생성
    region = build_body_region(
        selected.box,
        selected.frame_shape,
        selected.person_mask,
    )

    # 신체 영역 생성 결과 검사
    assert region.has_mask
    assert region.primary_box == expected.box
    assert region.mask.dtype == np.uint8

    # 마스크 픽셀 일치 검사
    np.testing.assert_array_equal(
        region.mask,
        original_pixels,
    )

    # 원본 마스크 변경 여부 검사
    np.testing.assert_array_equal(
        original_mask,
        original_pixels,
    )


# 3. 다른 인물의 마스크가 연결된 경우 검사
def test_body_region_rejects_swapped_masks(two_people):
    a, b = two_people

    for person, other in [(a, b), (b, a)]:

        region = build_body_region(
            person.box,
            person.frame_shape,
            other.person_mask,
        )

        assert not region.has_mask
        assert region.mask is None
        assert region.primary_box == person.box


# 4. 인물 목록이 비어 있는 경우 검사
@pytest.mark.parametrize("mode", ["largest", "center_primary"])
def test_empty_person_list(mode):

    assert rep_person_selector(
        [],
        (100, 200),
        mode,
    ) is None


# 5. 지원하지 않는 선택 방식 검사
def test_invalid_person_mode(two_people):

    with pytest.raises(ValueError):
        rep_person_selector(
            two_people,
            (100, 200),
            "typo",
        )

def two_person_readiness():

    width = 200
    height = 100

    frame = (height, width)

    request = PersonLocationRequest(frame)

    maskA = np.zeros(frame, dtype=bool)
    maskA [5:50, 10:40] = True

    personA = clamp_and_validate_person_box(
        (-10,0,60,60),
        request,
        score=0.91,
        person_mask=maskA,
    )

    maskB = np.zeros(frame, dtype=bool)
    maskB[42:58, 95:105] = True

    personB = clamp_and_validate_person_box(
        (90, 40, 110, 60),
        request,
        score=0.95,
        person_mask=maskB,
    )

    if personA is None or personB is None:
        raise ValueError("테스트용 인물 검증 실패했습니다")

    return personA, personB

A,B = two_person_readiness()

print("A",A.box, A.score, np.count_nonzero(A.person_mask))
print("B",B.box, B.score, np.count_nonzero(B.person_mask))

@pytest.fixture()
def person_detections():

    frame_shape = (100, 200)

    request = PersonLocationRequest(frame_shape)

    mask_a = np.zeros(frame_shape, dtype=bool)
    mask_a[5:50, 10:40] = True

    mask_b = np.zeros(frame_shape, dtype=bool)
    mask_b[42:58, 95:105] = True

    person_a = PersonDetection(
        raw_box=(-10,0,60,60),
        reliability=0.91,
        person_mask=mask_a,
    )

    person_b = PersonDetection(
        raw_box=(90, 40, 110, 60),
        reliability=0.95,
        person_mask=mask_b,
    )

    person_c = PersonDetection(
        raw_box=(20,20,80,80),
        reliability=0.30,

    )

    person_d = PersonDetection(
        raw_box=(10,10,15,15),
        reliability=0.90,

    )

    person_e = PersonDetection(
        raw_box=(80,80,20,20),
        reliability=0.99,

    )

    return request, person_a, person_b, person_c, person_d, person_e

def test_empty_person_detections():

    frame_shape = (100, 200)

    request = PersonLocationRequest(frame_shape)

    detections = []

    valid_persons = validate_person_detections(
        detections = detections,
        request = request,
    )

    assert valid_persons == []

def test_valid_person_detections(person_detections):

    request, person_a, person_b, person_c, person_d, person_e = person_detections

    detections = [person_a, person_b]

    valid_persons = validate_person_detections(
        detections = detections,
        request = request,
    )

    assert len(valid_persons) == 2
    assert valid_persons[0].score == person_a.reliability
    assert valid_persons[1].score == person_b.reliability


def test_mixed_person_detections(person_detections):
    request, person_a, person_b, person_c, person_d, person_e = person_detections
    detections = [person_c, person_a, person_d, person_b, person_e]

    valid_persons = validate_person_detections(detections=detections, request=request)

    assert [result.box for result in valid_persons] == [
        (0, 0, 60, 60),
        (90, 40, 110, 60),
    ]


def test_all_invalid_person_detections(person_detections):
    request, _, _, person_c, person_d, person_e = person_detections
    detections = [person_c, person_d, person_e]

    valid_persons = validate_person_detections(detections=detections, request=request)

    assert valid_persons == []


def test_person_detection_clipping(person_detections):
    request, person_a, *_ = person_detections
    detections = [person_a]

    valid_persons = validate_person_detections(detections=detections, request=request)

    assert len(valid_persons) == 1
    assert valid_persons[0].box == (0, 0, 60, 60)
    assert valid_persons[0].clipped is True
    assert person_a.raw_box == (-10, 0, 60, 60)


def test_person_detection_keeps_mask(person_detections):
    request, person_a, person_b, *_ = person_detections
    detections = [person_a, person_b]
    mask_a = person_a.person_mask
    mask_b = person_b.person_mask
    assert mask_a is not None and mask_b is not None
    assert mask_a is not mask_b

    valid_persons = validate_person_detections(detections=detections, request=request)

    assert len(valid_persons) == 2
    assert valid_persons[0].person_mask is mask_a
    assert valid_persons[1].person_mask is mask_b


@pytest.mark.parametrize("mode", ["largest", "center_primary"])
def test_validated_primary_person(person_detections, mode):
    request, person_a, person_b, person_c, person_d, person_e = person_detections
    detections = [person_c, person_a, person_d, person_b, person_e]
    if mode == "largest":
        expected_box = (0, 0, 60, 60)
        expected_mask = person_a.person_mask
    else:
        expected_box = (90, 40, 110, 60)
        expected_mask = person_b.person_mask

    valid_persons = validate_person_detections(detections=detections, request=request)
    primary_person = rep_person_selector(valid_persons, request.frame_shape, mode)

    assert primary_person is not None
    assert primary_person.box == expected_box
    assert primary_person.person_mask is expected_mask

    region = build_body_region(
        primary_person.box,
        primary_person.frame_shape,
        primary_person.person_mask,
    )
    assert region.has_mask
    assert region.primary_box == expected_box
    np.testing.assert_array_equal(region.mask, expected_mask)


# CPU 인물 검증 파이프라인 통합 테스트
@pytest.mark.parametrize(
    "select_mode, min_score, expected_box, expected_pixels",
    [
        pytest.param("largest", 0.5, (0, 0, 60, 60), 1350, id="largest"),
        pytest.param("center_primary", 0.5, (90, 40, 110, 60), 160, id="center"),
        pytest.param("largest", 0.94, (90, 40, 110, 60), 160, id="strict-score"),
    ],
)
def test_person_pipeline_selection(
    person_detections, select_mode, min_score, expected_box, expected_pixels
):
    request, person_a, person_b, person_c, person_d, person_e = person_detections
    request = replace(request, select_mode=select_mode, min_score=min_score)
    detections = [person_c, person_a, person_d, person_b, person_e]
    expected_mask = (
        person_b.person_mask if expected_box == person_b.raw_box else person_a.person_mask
    ).copy()

    region = run_person_pipeline(detections=detections, request=request)

    assert isinstance(region, BodyRegionRequest)
    assert region.has_mask
    assert region.primary_box == expected_box
    assert region.mask.dtype == np.uint8
    assert np.count_nonzero(region.mask) == expected_pixels
    np.testing.assert_array_equal(region.mask, expected_mask)


def test_person_pipeline_empty():
    request = PersonLocationRequest(frame_shape=(100, 200))

    region = run_person_pipeline(detections=[], request=request)

    assert region == BodyRegionRequest(has_mask=False, mask=None, primary_box=None)


def test_person_pipeline_all_invalid(person_detections):
    request, _, _, person_c, person_d, person_e = person_detections
    detections = [person_c, person_d, person_e]

    region = run_person_pipeline(detections=detections, request=request)

    assert region == BodyRegionRequest(has_mask=False, mask=None, primary_box=None)


def test_person_pipeline_fallback_mask(person_detections):
    request, person_a, *_ = person_detections
    detections = [replace(person_a, person_mask=None)]
    expected_mask = np.zeros(request.frame_shape, dtype=np.uint8)
    expected_mask[:60, :60] = 1

    region = run_person_pipeline(detections=detections, request=request)

    assert region.has_mask
    assert region.primary_box == (0, 0, 60, 60)
    assert region.mask.dtype == np.uint8
    np.testing.assert_array_equal(region.mask, expected_mask)


def test_person_pipeline_rejects_swapped_mask(person_detections):
    request, person_a, person_b, *_ = person_detections
    detections = [replace(person_a, person_mask=person_b.person_mask)]

    region = run_person_pipeline(detections=detections, request=request)

    assert region.primary_box == (0, 0, 60, 60)
    assert not region.has_mask
    assert region.mask is None


def test_person_pipeline_invalid_mode(person_detections):
    request, person_a, *_ = person_detections
    request = replace(request, select_mode="typo")

    with pytest.raises(ValueError, match="typo"):
        run_person_pipeline(detections=[person_a], request=request)






