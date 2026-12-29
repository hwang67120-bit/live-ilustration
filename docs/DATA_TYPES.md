# 데이터 구조와 좌표

[문서 목록](../README.md) · [실제 선언](../live/live_pipeline/types.py)

## 이미지와 좌표

- Pillow의 size는 (너비, 높이), FrameShape는 (높이, 너비)다. RGB 배열은 (H, W, 3) uint8이다. 전체 프레임 크기는 image.shape[:2]로 얻는다.
- 입력 검증의 기본값은 한 변 최소 2픽셀, 최대 16,000,000픽셀이다. EXIF 방향을 적용하고 RGB로 바꾸므로 투명도는 유지되지 않는다.
- FloatBox와 Box는 각각 실수와 정수 (x1, y1, x2, y2)다. 오른쪽과 아래 끝은 제외한다. (10, 20, 40, 60)은 폭 30, 높이 40이며 배열에서는 mask[20:60, 10:40]이다.
- 인물 박스는 경계 보정 후 네 좌표를 내림한다. clipped는 경계 보정 여부다. 부분 박스용 clamp_box_to_part_frame은 소수 좌표를 유지한다.

## 인물 데이터

| 형식 | 주요 필드와 기본값 |
|---|---|
| PersonDetection | raw_box, reliability, 선택 항목 person_mask |
| PersonLocationRequest | frame_shape, prompt, min_score=0.5, min_area_ratio=0.02, min_box_size=1, select_mode="largest" |
| PersonLocationResult | box, frame_shape, score, person_mask, clipped |
| PersonCountAndLocation | person_count, boxes, primary_box, select_mode. 박스 전용 선택 결과 |
| BodyRegionRequest | has_mask, mask, primary_box. CPU 통합 함수의 반환값 |

reliability는 검증 시 score로 전달된다. prompt는 현재 검증 함수에서 사용하지 않는다. largest는 면적 최대, center_primary는 프레임 중심과 박스 중심 간 거리 제곱 최소를 선택한다. 동점이면 먼저 들어온 후보가 남는다.

## 마스크 판정표

| 조건 | CPU 통합 결과 |
|---|---|
| 유효한 후보 없음 | has_mask=False, mask와 primary_box 모두 None |
| 제공한 마스크가 2차원이 아니거나 프레임 크기와 다름 | 검증 단계에서 해당 후보 제외 |
| 선택된 후보의 마스크가 None | 박스 내부를 1로 채운 대체 마스크 |
| 마스크가 비었거나 포함률이 기본 80% 미만 | 박스 유지, has_mask=False, mask=None |
| 포함률 통과 | 박스 유지, 전체 이진 마스크 반환. 박스 바깥 픽셀도 유지 |

포함률은 박스 안의 양성 픽셀 수를 전체 양성 픽셀 수로 나눈다. 전체 100개 중 80개가 박스 안에 있으면 통과한다. build_body_region을 직접 호출할 때 형태가 잘못된 마스크는 대체 마스크로 처리되므로 통합 경로와 구분한다. 최종 mask는 (H, W) uint8이고 값은 0 또는 1이다.

## See-through V2 파츠 순서

part_masks는 (19, H, W) bool이다. 아래는 [외부 소스의 VALID_BODY_PARTS_V2](https://github.com/shitagaki-lab/see-through/blob/fc4440db7c076518e313f378e28b1504e9886a95/common/live2d/scrap_model.py#L32-L36) 순서다. 각 채널은 독립적으로 판정하므로 동시에 참일 수 있다.

| 번호 | 이름 | 번호 | 이름 | 번호 | 이름 |
|---|---|---|---|---|---|
| 0 | hair 머리카락 | 7 | nose 코 | 14 | legwear 다리 착용물 |
| 1 | headwear 머리 장식 | 8 | mouth 입 | 15 | footwear 신발 |
| 2 | face 얼굴 | 9 | neck 목 | 16 | tail 꼬리 |
| 3 | eyes 눈 | 10 | neckwear 목 장식 | 17 | wings 날개 |
| 4 | eyewear 안경류 | 11 | topwear 상의 | 18 | objects 소품 |
| 5 | ears 귀 | 12 | handwear 손 착용물 | | |
| 6 | earwear 귀 장식 | 13 | bottomwear 하의 | | |

## 파츠 검사와 가중치

| 함수 | 입력 | 반환과 경계 조건 |
|---|---|---|
| visualize_part_masks | RGB 이미지, 19채널, 같은 순서의 이름 19개, 출력 폴더 | 저장된 PNG 경로 목록 |
| get_part_box | 2차원 bool | 오른쪽·아래 끝을 제외한 Box. 빈 마스크는 None |
| get_part_component_areas | 2차원 bool | 8방향 연결 영역의 픽셀 수 목록. 배경 제외. 전체 False는 빈 목록 |
| is_valid_part_connectivity | 마스크, 최소·최대 개수, 최소 픽셀 수 | bool. 현재 min_overlap_ratio, max_overlap_ratio는 이름과 달리 정수 개수 |
| build_person_mask | V2 순서 (19, H, W) bool | (H, W) bool. 채널 0~17의 합집합 |
| build_hair_weights | (H, W) bool 머리카락 마스크, 유효한 얼굴 Box | (H, W) float32 가중치. 0~1, 영역 밖은 0 |

CPU의 BodyRegionRequest.mask는 uint8이고 build_person_mask의 결과는 bool이다. 마스크를 넘기기 전에 호출 대상의 자료형과 좌표계를 확인한다.
