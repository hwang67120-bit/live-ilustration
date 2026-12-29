# TS-006. 합성 렌더링이 통과해도 실제 입력 경로는 미연결

**통합 대기** · [실행 흐름](../PIPELINE.md) · [개발 계획](../ROADMAP.md)

## 확인한 범위

[합성 렌더링 테스트](../../live/test/test_connections.py)는 준비된 가중치로 렌더 워커를 실행한다. 120프레임 MP4와 GIF가 만들어졌다. 이 검사는 실제 인물 선택, 포즈 추정, 전경 분리와 파츠 추론을 건너뛴다.

## 연결을 막는 조건

기존 [진입점](../../live/live_pipeline/pipeline.py)과 [준비 단계](../../live/live_pipeline/prepare.py)가 genai_lab의 실행 환경, 포즈와 전경 기능을 참조한다. 이전 점검에서 CPU와 SAM 환경 모두 다음 조회 결과가 None이었다. 각 환경의 인터프리터에서 다시 확인할 수 있다.

~~~python
from importlib.util import find_spec
print(find_spec("genai_lab"))
~~~

새 마스크는 원본 좌표를 사용한다. 기존 준비 단계가 사용하는 캔버스와 원본 좌표를 섞으면 움직임 위치가 어긋날 수 있다.

## 완료 판정

정자세 한 명의 이미지에서 시작한다. 호흡의 어깨·발 기준을 확인하고 같은 좌표계로 원본, 알파, 얼굴 위치와 움직임 가중치를 준비한다. [렌더러](../../live/live_pipeline/render.py)가 읽는 모든 파일과 필드를 확인한다. 5초 24 FPS 영상을 열어 프레임 수, 루프 경계, 발 고정, 얼굴·의상 보존을 각각 확인하고 실제 결과를 남긴다.

[문제 목록](README.md) · [개발 기록](../DEVELOPMENT_LOG.md)
