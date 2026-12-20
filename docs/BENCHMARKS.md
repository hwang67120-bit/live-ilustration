# 검증과 성능 기록

[문서 목록](../README.md) · [실행 순서](PIPELINE.md)

## 2026-12-20 · Windows 로컬 검증

### CPU와 합성 렌더링

Python 3.14.11, NumPy 2.5.5, OpenCV 5.1.0, Pillow 13.0.0, pytest 9.2.0 환경에서 실행했다.

~~~powershell
.\live\.venv\Scripts\python.exe -B -m pytest live/test -q -p no:cacheprovider
~~~

**67개 통과, 5.83초.** 전체 테스트 소요 시간이다. 합성 가중치 워커 테스트는 MP4를 열고 120프레임인지 확인하며 GIF 애니메이션 여부도 검사한다. 원본 이미지로 준비 단계부터 영상을 만드는 시간이나 실시간 FPS는 측정하지 않았다.

### 실제 모델과 원본 추론 비교

- NVIDIA RTX 4060, Python 3.12.10, PyTorch 2.8.0+cu128, NumPy 2.2.6
- 체크포인트 checkpoint-18000.pt, 모델 클래스 SemanticSam, 19채널
- [기준 구현](https://github.com/shitagaki-lab/see-through/blob/fc4440db7c076518e313f378e28b1504e9886a95/inference/scripts/infer_sam.py#L69-L72)과 [프로젝트 함수](../live/live_pipeline/see_through_sam.py)를 각각 호출했다. 로컬 입력 두 장과 비교용 임시 명령은 pytest에 포함되지 않는다.

| 입력 (너비 × 높이) | 비교한 값 | 불일치 | 비어 있지 않은 채널 | 현재 최대 할당 |
|---|---:|---:|---:|---:|
| 정자세 1180 × 2216 | 49,682,720 | 0 | 10/19 | 2,359.55 MiB |
| 검을 든 자세 1310 × 980 | 24,392,200 | 0 | 10/19 | 2,359.55 MiB |

두 이미지에서 합계 74,074,920개 값이 일치했다. 입력 배열도 유지됐다. 두 사례 모두 코와 입의 양성 픽셀이 0개였다. 검을 든 자세의 objects 채널도 비었다. 일치 검사는 구현 차이를 확인하며 실제 부위별 정답률은 별도 평가가 필요하다.

### 재검증 방법

[모델 실행 예제](PIPELINE.md)의 model, image를 준비하고 아래 절차로 비교한다. 프로젝트 함수는 외부 추론 모드로 감싸지 않고 직접 호출해 함수 내부의 메모리 관리까지 측정한다.

~~~python
import numpy as np
import torch

with torch.inference_mode():
    preds = model.inference(image)[0]
    reference = (preds > 0).to(device="cpu", dtype=torch.bool).numpy()
    del preds

torch.cuda.reset_peak_memory_stats()
part_masks = predict_see_through_masks(model, image)
torch.cuda.synchronize()
print(torch.cuda.max_memory_allocated() / 2**20)
assert part_masks.shape == reference.shape == (19, *image.shape[:2])
assert part_masks.dtype == np.bool_
print(np.count_nonzero(part_masks != reference, axis=(1, 2)))
assert np.array_equal(part_masks, reference)
~~~

CUDA 환경 전용 측정이다. 이전 추론 모드 누락 버전의 기록은 각각 10,376.76 MiB와 10,375.15 MiB였다. 현재 최대 할당량은 약 77.3% 감소했다. 이 수치는 모델이 올라간 상태에서 PyTorch가 기록한 최대 텐서 할당량이며 물리 VRAM 전체 점유량이나 추가 할당량과 다르다.

다음 측정에는 입력 해상도, 후보 수, 장치, 준비 반복 수, 측정 반복 수, 중앙값과 95백분위 시간, 최대 메모리, 제외한 작업을 남긴다. 모델 로딩과 프레임 처리 시간은 분리한다.
