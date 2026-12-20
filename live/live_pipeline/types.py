from dataclasses import dataclass
import numpy as np

Box = tuple[int, int, int, int]  # (x1, y1, x2, y2), 끝 좌표 제외
FloatBox = tuple[float, float, float, float]
FrameShape = tuple[int, int]  # (height, width)

DEFAULT_PERSON_PROMPT = (
    "Locate the main character (person) in the image and return the tight "
    "bounding box covering the entire body from the top of the hair/head to "
    "the bottom of the feet. Exclude background objects, effects, text, and shadows."
)


@dataclass(frozen=True)
class PersonLocationRequest:
    frame_shape: FrameShape
    prompt: str = DEFAULT_PERSON_PROMPT
    min_area_ratio: float = 0.02
    select_mode: str = "largest"
    min_score: float = 0.5
    min_box_size: int = 1


@dataclass(frozen=True)
class PersonLocationResult:
    box: Box
    frame_shape: FrameShape
    score: float = 1.0
    person_mask: np.ndarray | None = None
    clipped: bool = False


@dataclass(frozen=True)
class PersonCountAndLocation:
    person_count: int
    boxes: tuple[Box, ...]
    primary_box: Box | None = None
    select_mode: str = "largest"


@dataclass(frozen=True)
class BodyRegionRequest:
    has_mask: bool
    mask: np.ndarray | None = None
    primary_box: Box | None = None

@dataclass(frozen=True)
class PersonDetection:
    raw_box: FloatBox
    reliability: float
    person_mask: np.ndarray | None = None



