# 작성 규칙

[문서 목록](../README.md) · [협업 방식](../AGENTS.md)

## 이름으로 흐름 읽기

함수는 동작으로 시작하고 값에는 역할을 나타내는 이름을 쓴다. 작성 전 [파일 지도](FILE_MAP.md)에서 같은 동작이 있는지 찾는다.

| 단계 | 동작 | 값 |
|---|---|---|
| 원본 읽기 | load_and_validate_image | image_path → rgb_image |
| 모델 입력 준비 | preprocess_see_through_image | image_path → image |
| 파츠 추출 | predict_see_through_masks | model, image → preds → part_masks |
| 후보 검증 | validate_person_detections | detections, request → valid_persons |
| 대표 인물 선택 | rep_person_selector | valid_persons → rep_person |
| 영역 구성 | build_body_region | primary_box, frame_shape, mask → region |

- 함수와 변수는 snake_case, 데이터 클래스는 PascalCase, 상수는 대문자를 쓴다. 같은 값은 같은 이름을 유지한다.
- 원본 좌표 raw_box, 보정된 box, 선택된 primary_box를 구분한다. 인물 전체 person_mask와 여러 채널 part_masks를 혼용하지 않는다.
- 프레임은 높이와 너비 순서로 풀고 좌표는 x와 y 순서로 읽는다. 새 배열을 만들기 전에 크기, 자료형, 원본 공유 가능성을 확인한다.
- 함수에는 입력과 반환 타입을 표시한다. 설명이 필요한 경우 좌표 끝점, 단위, 실패 시 반환값, 입력 변경 여부를 주석에 남긴다.

## 테스트 작성 순서

1. 시나리오 한 가지에 필요한 최소 입력과 기대 결과를 정한다. 긴 준비 코드는 재사용할 때 fixture로 분리한다.
2. 정상, 빈 입력, 기준 바로 아래와 같은 값, 잘못된 연결을 나눠 확인한다. 예를 들어 마스크의 79%, 80%, 81%가 박스 안에 있는 상황을 비교한다.
3. 배열은 모양과 dtype을 먼저 확인하고 픽셀을 비교한다. 픽셀 수가 같아도 위치가 다를 수 있다.
4. 오류를 고치기 전 실패 조건을 기록하고 수정 후 같은 검사를 반복한다. 모델이 필요한 검사는 CPU 기본 테스트와 분리한다.

## 변경할 때 함께 볼 문서

파일 책임은 FILE_MAP, 호출 순서는 PIPELINE, 필드와 기본값은 DATA_TYPES에 기록한다. 새 방식을 채택한 이유와 비용은 DECISIONS에 남기고, 실제 검증 후 BENCHMARKS와 ROADMAP을 갱신한다.
