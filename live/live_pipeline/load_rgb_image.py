import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any
import numpy as np

from PIL import Image, ImageOps


class ExternalImageError(ValueError):
    """외부 이미지 입력을 읽거나 검증할 수 없을 때 발생한다."""


def _reopenable_source(source: Any) -> Path | bytes:
    if isinstance(source, (str, Path)):
        if not str(source).strip():
            raise ExternalImageError("이미지 경로가 비어 있습니다.")
        path = Path(source)
        if not path.is_file():
            raise ExternalImageError(f"이미지 파일을 찾을 수 없습니다: {path}")
        return path

    if hasattr(source, "read"):
        source = source.read()
    if not isinstance(source, (bytes, bytearray)):
        raise ExternalImageError(f"지원하지 않는 이미지 입력입니다: {type(source).__name__}")
    if not source:
        raise ExternalImageError("이미지 데이터가 비어 있습니다.")
    return bytes(source)


def _open_image(source: Path | bytes) -> Image.Image:
    return Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)


def load_and_validate_image(
    source: Any, min_side: int = 2, max_pixels: int | None = 16_000_000
) -> Image.Image:
    if min_side < 1:
        raise ValueError("최소 크기는 1 이상이어야 합니다.")

    try:
        target = _reopenable_source(source)
        with _open_image(target) as probe:
            width, height = probe.size
            if min(width, height) < min_side:
                raise ExternalImageError(f"이미지가 너무 작습니다 ({width}×{height}, 최소 {min_side}px).")
            if max_pixels is not None and width * height > max_pixels:
                raise ExternalImageError(f"이미지 해상도가 너무 큽니다 ({width}×{height}, 최대 {max_pixels}px).")
            probe.verify()

        # Pillow는 verify() 뒤에 파일을 다시 열어야 픽셀을 읽을 수 있다.
        with _open_image(target) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ExternalImageError(f"이미지를 읽을 수 없습니다: {exc}") from exc


def write_json_atomic(target_path: Path, raw_bytes: dict[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp", suffix=".json", dir=target_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(raw_bytes, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target_path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def stage_image_request(
    source: Any,
    work_dir: str | Path,
    options: dict[str, Any] | None = None,
    min_side: int = 2,
    max_pixels: int | None = 16_000_000,
) -> dict[str, Any]:
    work_path = Path(work_dir).resolve()
    if work_path.exists() and not work_path.is_dir():
        raise ExternalImageError(f"작업 폴더 경로에 파일이 이미 있습니다: {work_path}")

    staged_image = work_path / "input.png"
    with load_and_validate_image(source, min_side=min_side, max_pixels=max_pixels) as image:
        work_path.mkdir(parents=True, exist_ok=True)
        width, height = image.size
        image.save(staged_image, format="PNG")

    request_data = dict(options or {})
    request_data["image"] = str(staged_image)
    request_path = work_path / "request.json"
    write_json_atomic(request_path, request_data)
    return {
        "work_dir": str(work_path),
        "image_path": str(staged_image),
        "request_path": str(request_path),
        "width": width,
        "height": height,
    }

def compute_image_bounds(image: np.ndarray) -> dict[str, int | tuple[int, int]]:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("이미지는 2차원(2D) 또는 3차원(3D) NumPy 배열이어야 합니다.")

    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"잘못된 이미지 크기: width{width}, height{height}")

    origin = (0, 0)
    end_exclusive = (width, height)
    end_inclusive = (width - 1, height - 1)

    return {
        "origin": origin,
        "width": width,
        "height": height,
        "exclusive": end_exclusive,
        "inclusive": end_inclusive,
    }
