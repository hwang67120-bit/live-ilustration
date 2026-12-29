# Live Illustration

일러스트 한 장에서 원래 캐릭터의 얼굴과 의상을 유지하면서 눈 깜빡임, 호흡, 머리카락 움직임을 만드는 프로젝트입니다. 두 일러스트에서 신체 파츠를 추출해 인물 마스크와 머리카락 가중치를 검증했습니다. 이 결과를 기존 렌더러에 연결하는 작업이 남아 있습니다.

[개발 과정과 검증 이력](docs/DEVELOPMENT_LOG.md) · [문제 해결 사례와 남은 한계](docs/troubleshooting/README.md) · [성능 측정 근거](docs/BENCHMARKS.md)

| 지금 확인할 수 있는 것 | 범위 |
|---|---|
| CPU 검증 | 인물 후보를 입력하면 박스를 보정하고 대표 인물과 마스크를 선택합니다. |
| See-through SAM | 별도 모델을 준비하면 이미지 한 장에서 19개 파츠 마스크를 얻습니다. |
| 렌더링 | 합성 입력으로 MP4와 GIF 출력을 시험합니다. 실사진이나 일러스트에서 시작하는 전체 경로에는 외부 모듈과 모델이 더 필요합니다. |

## CPU 테스트부터 시작하기

Windows PowerShell에서 저장소 루트를 기준으로 실행합니다. 아래는 Python 3.14 환경을 새로 만드는 예입니다. 기존 환경이 있으면 마지막 명령만 실행합니다.

~~~powershell
py -3.14 -m venv live/.venv
.\live\.venv\Scripts\python.exe -m pip install numpy Pillow opencv-python pytest
.\live\.venv\Scripts\python.exe -B -m pytest live/test -q -p no:cacheprovider
~~~

렌더링을 제외하려면 마지막 명령에 `-k "not render"`를 붙입니다. [모델 준비와 실행 순서](docs/PIPELINE.md)는 별도 환경을 사용합니다. 모델 가중치, 외부 저장소, 테스트 원본 이미지는 배포하지 않습니다.

## 필요한 문서 찾기

| 질문 | 문서 |
|---|---|
| 어느 기능까지 연결됐나? | [전체 구조](docs/ARCHITECTURE.md) |
| 실행 중 어떤 값이 오가나? | [처리 순서](docs/PIPELINE.md) |
| 어느 파일을 열어야 하나? | [파일 지도](docs/FILE_MAP.md) |
| 박스와 마스크의 형태는? | [데이터 구조](docs/DATA_TYPES.md) |
| 새 기능의 이름과 테스트는? | [작성 규칙](docs/CONVENTIONS.md) |
| 왜 이 방법을 택했나? | [설계 결정](docs/DECISIONS.md) |
| 실제로 무엇을 측정했나? | [검증 기록](docs/BENCHMARKS.md) |
| 다음에 무엇을 구현하나? | [개발 계획](docs/ROADMAP.md) |

AI 도구와 작업할 때는 [협업 규칙](AGENTS.md)을 참고합니다.
