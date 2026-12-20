import io
import json
from pathlib import Path
from PIL import Image
import pytest

from live import ExternalImageError, load_and_validate_image, stage_image_request

def _make_png_bytes(size=(64,64), color= (200,120,80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_valid_bytes_and_staging(tmp_path: Path):
    raw = _make_png_bytes((120, 160))
    img = load_and_validate_image(raw)
    assert img.mode == "RGB"
    assert img.size == (120, 160)

    work = tmp_path / "job_01"
    staged = stage_image_request(raw, work, options = {"seconds": 5, "model_cache": "/tmp/nideks"})
    assert Path (staged["image_path"]).is_file()
    req = json.loads(Path(staged["request_path"]).read_text(encoding="utf-8"))
    assert req["image"] == staged ["image_path"]
    assert req["seconds"] == 5

def test_too_small_image_rejected():
    tiny = _make_png_bytes((1,1))
    with pytest.raises(ExternalImageError):
        load_and_validate_image(tiny, min_side=2)

def test_file_path_collision_rejected(tmp_path: Path):
    file_as_dir = tmp_path / "not_a_dir"
    file_as_dir.write_text("x", encoding= "utf-8")
    with pytest.raises(ExternalImageError):
        stage_image_request(_make_png_bytes(), file_as_dir)