# codex 변경 기록

## 2026-12-27 정지 관측의 분리 단서와 모의 대기 위치

기준 커밋은 `66870c1`이다. 손목에서 벗어난 첫 표본을 활용해 접촉점 확정을 앞당기고 남은 시간에 맞는 대기 위치 범위를 계산한다. 브랜치를 만들기 전부터 있던 연속 추종과 홈 복귀 관련 미커밋 변경은 이번 변경과 분리한다.

| 경로 | 변경 전 | 변경 후 및 이유 |
|---|---|---|
| `tools/rgb_flight.py` | 분리 판정 이후 표본부터 적합 | 정지 관측용 `PreviewPredictor`가 같은 ID의 직전 `held` 중 손목을 벗어난 실측 한 장을 분리 확인 후 사용한다. 실기용 `FlightPredictor`의 판정 조건은 유지한다. |
| `tools/rgb_observe.py` | 첫 단서 사용 여부를 기록하지 않음 | 정지 관측 CSV 마지막 열 `release_cue_used`에 0 또는 1, 요약 `release_cues`에 사용 횟수를 쓴다. 실기 추종용 공통 열은 그대로 둔다. |
| `tools/rgb_replay.py` | 일괄 기존 예측, 첫 확정 한 건만 상세 출력 | 새 열이 있으면 새 예측을 쓴다. `--release-cue`와 `--no-release-cue`로 비교한다. 분리 구간별 첫 확정의 시간 여유, 필요한 거리 감소량, 대기 가능한 X·Z 반경과 `--ready-xz-mm X Z` 가정을 출력한다. 기존 출력 CSV 열은 유지한다. |

세 파일과 `test/test_rgb_flight.py`, `test/test_rgb_observe.py`, `test/test_rgb_replay.py`를 함께 옮긴다. ROS 인터페이스, 로봇 구동 옵션, 관절 및 TCP 제한값은 바꾸지 않았다.

보관 RGB 18건에서 구형 기본 재생 CSV가 변경 전과 일치했다. `step123-qlhud9zz` ID 5는 모의 판정이 25.2 ms 빨라졌으나 가상 추종 위치에서 347.0 ms가 부족했다. [설계, FL-01~06 검증과 남은 일](../parts/flight/flight.md)을 참고한다.
