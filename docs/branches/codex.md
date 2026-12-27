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

## 2026-12-27 스윙 없는 가상 패드 차단

기준 커밋은 `cb9a930`이다. 예측 확정 시점의 시간 부족을 줄이기 위해 패드 면을 활용하고 투구 전 대기 위치의 효과를 비교한다.

| 경로 | 이전 | 변경 사항과 이유 |
|---|---|---|
| `tools/rgb_flight.py`, `tools/block_estimate.py` | 6점부터 궤적 계산 | 같은 투영 계산을 분리해 4점부터 조기 후보를 표시한다. 실기 확정 조건과 예측 결과는 유지한다. |
| `tools/rgb_motion.py`, `tools/block_preview.py` | 손 추종 후 중심 맞춤 | 패드 반경에서 불확실도를 뺀 면의 최단점으로 가상 이동한다. 대기점을 지정하면 HELD 중 기존 한도로 접근한다. |
| `tools/start_y.py`, `tools/rgb_observe.py`, `tools/rgb_view.py` | 정지 RGB에 패드 옵션 없음 | `--preview-pad-mm R`와 선택적 `--standby-xz-mm X Z`를 추가한다. 단위는 mm이며 R은 반경이다. 모의 전용으로 실기 추종과 혼용을 거부하고, 선택 시에만 기록 열을 추가한다. |
| `tools/rgb_replay.py` | 중심 도달 예산만 비교 | 위 설정을 복원하거나 지정해 재생하고 조기 후보, 여유 시간과 도착 후 취소를 표시한다. `--no-preview-pad`로 중심 도달을 재생한다. |

위 파일과 `test/test_block_{cli,estimate,preview}.py`, `test/test_rgb_{observe,replay,view}.py`를 함께 옮긴다. 기존 미커밋 홈 복귀와 연속 추종 변경을 제외했다. ROS 인터페이스와 실기 제어 한도는 그대로다.

기존 RGB 18건에서 확정 행은 유지됐다. ID 5에서 반경 60 mm 적용 시 부족 시간은 347.0 ms에서 222.7 ms가 됐다. 사후 대기점에서는 67.3 ms가 남았지만 가상 도착 뒤 취소됐다. [BL-01~05 설계, 검증과 실측 과제](../parts/flight/flight.md)를 참고한다.
