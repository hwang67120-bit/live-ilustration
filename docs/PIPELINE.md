# 데이터 처리 순서

[문서 목록](../README.md) · [자료형](DATA_TYPES.md) · [검증 결과](BENCHMARKS.md)

## 1. CPU에서 인물 한 명 선택

루트에서 `.\live\.venv\Scripts\python.exe -B -m live.test.run_cpu_check`를 실행하면 박스 3건의 결과를 볼 수 있다. 전체 인물 선택은 [통합 테스트](../live/test/test_person_cpu.py)의 test_person_pipeline_selection부터 읽는다.

1. run_person_pipeline이 detections와 request를 받는다.
2. validate_person_detections가 신뢰도, 좌표, 크기, 면적, 마스크 모양을 확인한다. 잘못된 후보만 건너뛴다.
3. rep_person_selector가 valid_persons에서 rep_person 하나를 고른다. 후보가 없으면 빈 영역을 반환한다.
4. build_body_region이 rep_person.box와 같은 객체의 person_mask로 마스크 포함률을 검사한다. 선택한 뒤 검사에 실패해도 다른 사람을 자동 선택하지 않는다.

## 2. 별도 환경에서 파츠 추론

검증한 환경은 Python 3.12, PyTorch 2.8.0+cu128과 [See-through 소스](https://github.com/shitagaki-lab/see-through/tree/fc4440db7c076518e313f378e28b1504e9886a95)다. 외부 소스는 external/see-through에 두고 .venv_sam에서 해당 버전의 requirements.txt 상단 설치 안내를 따른다. 상대 경로로 common과 annotators를 설치하므로 외부 저장소 루트에서 pip를 실행한다. 체크포인트는 별도 준비한다.

아래 예제는 프로젝트 루트에서 .venv_sam 인터프리터로 실행한다. input.png는 직접 준비한 이미지로 교체한다.

~~~python
from pathlib import Path
from live.live_pipeline.see_through_sam import (
    load_see_through_sam, preprocess_see_through_image, predict_see_through_masks,
)

model = load_see_through_sam(Path("live/model/see_through_sam/checkpoint-18000.pt"))
image = preprocess_see_through_image(Path("input.png"))
part_masks = predict_see_through_masks(model, image)
assert part_masks.shape == (19, *image.shape[:2])
print(part_masks.dtype, part_masks.sum(axis=(1, 2)))
~~~

모델은 한 번 로딩해 여러 이미지에 재사용한다. device를 생략하면 CUDA가 가능할 때 CUDA를 선택한다. 모델 내부에서 크기 조정과 정규화를 처리한다. inference(image)[0]은 첫 이미지의 전체 채널이다. 양수인 위치를 참으로 바꾸고 CPU의 NumPy 배열로 반환한다.

### 파츠 추론 결과를 직접 확인하는 순서

위 예제에 이어서 SAM 환경에서 한 사람의 이미지로 실행한다. 아래는 개별 함수를 조합하는 수동 검증 예제다.

~~~python
import numpy as np
from live.live_pipeline.mask_builder import build_person_mask, build_hair_weights
from live.live_pipeline.part_validator import get_part_box

person_mask = build_person_mask(part_masks)
hair_mask = part_masks[0]
face_box = get_part_box(part_masks[2])
if face_box is None:
    raise ValueError("얼굴 마스크가 비어 있습니다")
hair_weights = build_hair_weights(hair_mask=hair_mask, face_box=face_box)
assert person_mask.shape == hair_weights.shape == image.shape[:2]
assert hair_weights.dtype == np.float32
assert not np.any(hair_weights[~hair_mask])
~~~

파츠별 확인에는 [V2 순서](DATA_TYPES.md)의 이름을 사용한다. 두 사람이 있는 입력에서는 이 합집합만으로 각 파츠의 주인을 구별할 수 없다. [개발 이력](DEVELOPMENT_LOG.md)에서 실제 시험 범위를 확인한다.

## 3. 기존 영상 작업

[진입점](../live/live_pipeline/pipeline.py)은 genai_lab에서 모델 경로와 실행 환경을 받아 request.json을 만든다. 순서대로 워커를 실행한다.

| 단계 | 입력과 동작 | 확인 파일 |
|---|---|---|
| prepare | 원본과 외부 모델로 포즈, 전경, 파츠, 움직임 가중치 계산 | crop.png, alpha.npy, plan.json, weights.npz, masks-check.png |
| eyes, paste | CLOSED_EYES가 켜진 경우 FLUX로 후보 생성 후 합성 | eyes.json, closed-full.png, closed.png |
| render | 계획과 가중치로 5초 단위 루프를 24 FPS로 제작 | render.json, live.mp4, live.gif |

기본 설정은 prepare → render다. 인코딩은 ffmpeg를 우선하며 없으면 OpenCV와 Pillow를 사용한다. 실패하면 outcome.json의 state와 stage를 보고 단계 로그와 해당 단계의 오류 JSON을 확인한다. needs_review는 영상 생성 후 눈 결과 확인이 필요한 상태다. 요청 준비부터 실패하면 단계 파일이 없을 수 있다.

## 4. 아직 연결할 부분

part_masks는 3차원이고 person_mask는 2차원이다. 인물별 소유 관계, 배경으로 제외할 채널, 신뢰도의 출처를 정해야 한다. 전체 채널을 한꺼번에 합치면 다른 사람의 픽셀도 섞일 수 있다. [개발 계획](ROADMAP.md)에서 검증 조건을 관리한다.
