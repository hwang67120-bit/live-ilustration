# 파일 지도

[문서 목록](../README.md) · [구조](ARCHITECTURE.md) · [자료형](DATA_TYPES.md)

먼저 증상을 기준으로 찾는다. 대표 인물이 바뀌면 person_selector, 박스는 맞는데 마스크가 사라지면 body_region, 원래부터 눈 채널이 비었다면 see_through_sam을 연다.

## 실행 코드

[live/__init__.py](../live/__init__.py)는 이미지 입력 함수와 ExternalImageError를 공개한다. 아래 파일의 위치는 live/live_pipeline이다.

| 파일 | 먼저 볼 이름 | 역할과 확인할 곳 |
|---|---|---|
| [__init__.py](../live/live_pipeline/__init__.py) | 기존 영상 모듈 안내 | 실제 활성 단계는 pipeline.stages에서 확인 |
| [load_rgb_image.py](../live/live_pipeline/load_rgb_image.py) | load_and_validate_image, stage_image_request | 이미지 크기·EXIF·RGB, 작업 요청 저장 → test_ingest |
| [types.py](../live/live_pipeline/types.py) | Box, PersonDetection, BodyRegionRequest 등 | 인물 입력과 결과의 공통 형식 |
| [person_validator.py](../live/live_pipeline/person_validator.py) | validate_person_detections | 후보별 박스와 점수 검사 → body_region의 형태 검사 |
| [person_selector.py](../live/live_pipeline/person_selector.py) | rep_person_selector, select_primary_box | 객체 선택과 박스 전용 선택 → person_validator.box_area |
| [person_pipeline.py](../live/live_pipeline/person_pipeline.py) | run_person_pipeline | 검증 → 대표 인물 → 신체 영역 → test_person_cpu |
| [body_region.py](../live/live_pipeline/body_region.py) | build_body_region | 마스크 포함률과 대체 마스크 → test_body_region |
| [place_person.py](../live/live_pipeline/place_person.py) | place_person_mask, place_person_part_mask | 부분 마스크를 전체 프레임에 배치 → test_connections |
| [see_through_sam.py](../live/live_pipeline/see_through_sam.py) | load_see_through_sam, preprocess_see_through_image, predict_see_through_masks | 이미지 검증과 외부 SemanticSam → 19개 마스크 |
| [visualize_parts.py](../live/live_pipeline/visualize_parts.py) | visualize_part_mask, visualize_part_masks | 원본에 색상 합성, 채널별 PNG 저장 |
| [part_validator.py](../live/live_pipeline/part_validator.py) | count_part_pixels, find_missing_parts, find_small_parts, get_part_box, is_valid_part_position, get_part_component_areas, is_valid_part_connectivity | 픽셀 수·누락·면적·위치·연결성 판정 |
| [mask_builder.py](../live/live_pipeline/mask_builder.py) | build_person_mask, build_hair_weights, build_breath_weights | 단일 인물 마스크와 머리카락 가중치 생성. 호흡 함수는 작성 중 |
| [constants.py](../live/live_pipeline/constants.py) | CLOSED_EYES, FPS, BASE_SECONDS | 기존 영상 단계 선택과 움직임 설정 |
| [pipeline.py](../live/live_pipeline/pipeline.py) | run_live_illustration, build_request | genai_lab에서 환경을 받아 worker 실행 |
| [worker.py](../live/live_pipeline/worker.py) | main | 단계 이름으로 prepare, eyes, render 모듈 호출 |
| [prepare.py](../live/live_pipeline/prepare.py) | prepare, parts_cpu | 포즈·전경·파츠에서 가중치와 계획 생성 |
| [eyes.py](../live/live_pipeline/eyes.py) | draw_closed, compose_closed | 선택 단계에서 감은 눈 생성·검사·합성 |
| [render.py](../live/live_pipeline/render.py) | render, encode | 가중치로 프레임 계산 후 MP4·GIF 인코딩 |

## 검증 코드

[pytest.ini](../pytest.ini)가 루트를 Python 경로에 추가한다. [테스트 패키지](../live/test/__init__.py)는 빈 초기화 파일이다.

| 파일 | 검증 범위 |
|---|---|
| [test_ingest.py](../live/test/test_ingest.py) | 이미지 바이트, 크기 제한, 작업 폴더 충돌 |
| [test_person_cpu.py](../live/test/test_person_cpu.py) | 후보 필터링, 선택 모드, 인물과 마스크 연결, CPU 통합 |
| [test_body_region.py](../live/test/test_body_region.py) | 프레임과 마스크 유효성, 포함률, 대체 영역 |
| [test_connections.py](../live/test/test_connections.py) | 박스와 부분 마스크 배치, 합성 가중치로 렌더 워커 실행 |
| [run_cpu_check.py](../live/test/run_cpu_check.py) | 정상·경계 초과·불량 후보를 출력하는 수동 점검 도구 |

## 호출 관계 찾기

개발 순서는 [개발 기록](DEVELOPMENT_LOG.md), 증상별 진단과 재검증은 [문제 목록](troubleshooting/README.md)에서 찾는다.

IDE에서 함수 이름의 정의로 이동한 뒤 사용처를 검색한다. PowerShell에서는 다음 명령으로 호출부와 테스트를 함께 찾는다.

~~~powershell
Get-ChildItem live/live_pipeline/*.py, live/test/*.py | Select-String 'run_person_pipeline|predict_see_through_masks|parts_cpu'
~~~

worker는 단계 이름으로 분기하므로 문자열로 저장된 단계와 작업 폴더의 파일도 함께 추적한다.
