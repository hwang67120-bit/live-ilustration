# TS-001. PowerShell에서 가상환경을 실행할 수 없음

**우회 경로 확인** · Windows에서 CPU와 SAM 환경을 구성하던 중 발생했다.

## 증상과 원인

- 현재 폴더가 이미 `live`일 때 `.\live\.venv\Scripts\python.exe`를 실행해 CommandNotFoundException이 발생했다. 상대 경로에 live가 두 번 들어간다.
- 저장소 루트에서 SAM의 Activate.ps1을 실행하면 PowerShell 실행 정책에 의해 UnauthorizedAccess가 발생했다. 위의 경로 오류와 원인이 다르다.

## 확인한 실행 경로

저장소 루트에서 다음처럼 인터프리터를 직접 지정한다. 실행 정책 변경 없이 어느 환경을 사용하는지 확인할 수 있다.

~~~powershell
.\live\.venv\Scripts\python.exe -B -c "import sys; print(sys.executable)"
.\.venv_sam\Scripts\python.exe -B -c "import sys, torch; print(sys.executable, torch.cuda.is_available())"
~~~

이미 live 폴더 안이라면 CPU 경로는 `.\.venv\Scripts\python.exe`다. 테스트 경로도 `test`로 시작한다.

## 결과와 한계

이후 CPU에서 pytest를 실행했고 SAM 환경에서는 RTX 4060으로 두 이미지를 추론했다. 활성화 스크립트 자체의 정책 변경은 필요하지 않았다. 초기 torchaudio DLL 오류와 Visual C++ 재배포 패키지 설치 이력은 있으나 단독 원인을 확정할 전후 로그는 남아 있지 않다.

[문제 목록](README.md) · [개발 기록](../DEVELOPMENT_LOG.md)
