# 3D 화면 (Unity 6000.7.1f1, Windows)

왼쪽은 일반 방식, 오른쪽은 우리 방식이다. 시뮬레이션 결과 파일을 재생만 하고 계산하지 않는다.
한글 경로에서 빌드가 실패할 수 있어 작업은 `C:\groot-unity`에서 하고, 이 폴더는 그 소스의 사본이다. 고친 뒤 다시 복사한다.

- 자료: `python -m netzero.replay_export jeju 2` → `netzero/results/replay/jeju_02_21d.json`을 `Assets/StreamingAssets/`에 넣는다. 여러 개면 N 키로 넘긴다.
- 빌드: `Unity.exe -batchmode -quit -projectPath C:\groot-unity -executeMethod Setup.Build` → `Build/GROOT.exe`
- 시간: 시작일부터 끝까지 재생하고, 마지막 숫자를 5초 보여 준 뒤 처음부터 되풀이한다. 기본은 하루 = 12초(21일 약 4분)다. ↑를 두 번 누르면 하루 = 3초(약 1분)다. 기온 같은 연속값은 잇고, 장치는 15분 구간마다 실제 바뀐 때에 바뀐다.
- 키: Space 재생·멈춤, Home 처음으로, ←→ 하루, ↑↓ 속도, 1 절약, 2 보호, N 다음 자료, L 한국어·영어, 마우스 끌기 회전, 휠 확대, Esc 종료
