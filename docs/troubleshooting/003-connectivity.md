# TS-003. 크기가 0인 마스크가 OpenCV까지 전달됨

**입력 검증 수정 확인** · [part_validator.py](../../live/live_pipeline/part_validator.py)

## 재현과 진단

`get_part_component_areas`에 불리언 배열을 넣는다. 픽셀이 하나도 켜져 있지 않은 경우와 배열 자체에 행 또는 열이 없는 경우를 구분한다.

| 입력 | 기대 | 최초 관찰 | 수정 뒤 확인 |
|---|---|---|---|
| (10, 10) 전체 False | 빈 목록 | 빈 목록 | 연결성 검사에서 False |
| (0, 10) 또는 (10, 0) | ValueError | cv2.error | 두 경우 모두 ValueError |

NumPy 배열의 축 길이는 음수가 될 수 없다. `min(part_mask.shape) < 0`이 0을 놓쳐 OpenCV의 connectedComponentsWithStats가 호출됐다. 비교를 `<= 0`으로 변경했다.

## 연결 영역 검사

8방향으로 이웃한 픽셀을 묶고 0번 배경을 제외한다. 대각선 픽셀 3개는 면적 3인 덩어리 하나여야 한다. 실제 이미지 38개 마스크의 영역별 면적은 SciPy의 3×3 이웃 기준과 정렬 후 비교했다.

최소 10픽셀을 시험값으로 적용했을 때 두 이미지의 눈은 각각 2개, 머리카락은 11개와 24개였다. 허용 범위를 바꾼 228회 판정이 독립 계산과 일치했다. 눈 2개나 10픽셀을 모든 캐릭터의 품질 기준으로 고정하지 않는다.

## 남은 호환성 문제

판정 시험 당시 함수명은 `is_valid_part_connected`였다. 현재는 `is_valid_part_connectivity`이며 `min_overlap_ratio`와 `max_overlap_ratio`가 정수 개수를 받는다. 설계 예시의 `min_component_count` 키워드를 사용하면 호출이 실패한다. 현재 선언을 기준으로 호출하고 이름을 통일할 때 키워드 호출도 재검증한다.

[문제 목록](README.md) · [개발 기록](../DEVELOPMENT_LOG.md)
