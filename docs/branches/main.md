# main 변경 기록

## 2026-12-30 · 손목 카메라 추종과 투구 후 예상점 이동

기존 첫 화면에는 HTML 재생 링크만 있었다. `docs/follow.html`의 STEP 7 느린 투구 합성 프레임을 사용해 손에 든 모형 사과 추종과 분리 후 이동을 좌표 그래프와 함께 표시했다. 분리 후 구간은 0.25배속이다. 실제 로봇 제어를 실행하지 않았다. HTML 재생 링크를 유지했다.

`README.md` 상단과 새 파일 `docs/images/apple-follow.gif`을 함께 반영한다. 910×440, 96프레임, 6.27초 반복. 이미지 전체 디코딩과 추가한 상대 경로를 확인했다.

## 2026-12-27 중앙 추종 첫 구간

기준 커밋은 `d268e0c`다. 손목과 사과가 유효한 상태에서도 제어기 점검을 시작할 여유가 부족하면 첫 이동 전에 추종이 해제되던 문제를 다뤘다.

| 경로 | 이전 | 변경 |
|---|---|---|
| `tools/center_follow.py`, `tools/live_follow.py` | 경로 검사 중에도 최신 관절의 순기구학을 매번 다시 요청 | 정지 중 경로 준비 및 점검 여유 30 ms, 25 ms 확인. 대기 중 관절 변화를 감시하고 전송 전 모든 조건을 다시 검사 |
| `tools/live_observe.py` | 제어 전 영상 나이와 발송한 명령의 지연만 기록 | 판정 단계와 판정 시점 영상 나이를 추가하고 중앙 추종 요약에 발송·시간 초과 횟수 기록 |

위 세 파일과 `test/test_center_follow.py`, `test/test_live_observe.py`를 함께 적용한다. 기존 100 ms 영상 한도와 250 ms 계획 한도, 이동 중 정지 동작은 유지한다. [재현 조건과 남은 실기 검증](../parts/centering/centering.md)을 참고한다.

## 2026-12-27 첫 명령 전 재시도와 구간별 시간

기준 커밋은 `66870c1`이다. 계획 직후 102 ms 프레임 한 장으로 첫 이동 전에 추종이 해제되던 문제를 다뤘다.

| 경로·파라미터 | 이전 | 변경 |
|---|---|---|
| `tools/center_follow.py` | 시간 초과 시 항상 해제 | 첫 명령 전 같은 사과가 유효하면 정지 상태로 재시도 |
| `RETRY_S` | 없음 | 0.3초. 제때 처리한 마지막 영상의 촬영 시각부터 계산 |
| `tools/live_follow.py` | 시간 초과 지점에서 `disarm("stale")` 직접 호출 | `late()`를 거친다. `--follow-held`의 동작은 같다 |
| `tools/live_observe.py` | 전체 처리 시간만 기록 | CSV 끝에 `late_retry`, `camera_ms`, `vision_ms`, `control_ms` 추가. 중앙 추종 요약에 `retry_by_stage`, `stage_ms` 추가 |

위 세 파일과 `test/test_center_follow.py`, `test/test_live_observe.py`를 함께 적용한다. 전체 단위시험 241개와 C++ 시험이 통과했다. 실기는 구동하지 않았다. [시험 조건과 남은 일](../parts/centering/centering.md#2026-12-27-첫-명령-전-재시도)을 참고한다.

## 2026-12-27 연속 속도 추종

| 경로 | 변경 |
|---|---|
| `tools/smooth_follow.py` | 새 파일. 속도 발행과 연속 중앙 추종 |
| `tools/follow_driver.py` | 상태 확인 `streaming()`, 정지 확인 `settled()` 추가 |
| `tools/live_observe.py` | `smooth_speed` 인자, CSV 끝에 `rate_x_dps`, `rate_y_dps`, `rate_z_dps` 추가 |
| `tools/start_y.py` | `--smooth [DEG_S]` 추가. 기본 2, 범위 0.5~5°/s |

`test/test_smooth_follow.py`와 관련 시험을 함께 적용한다. [설계와 에뮬레이터 검증](../parts/centering/centering.md#2026-12-27-연속-속도-추종---smooth)을 참고한다. 실기 검증은 남아 있다.

## 2026-12-27 위로 올린 뒤 홈 복귀

| 경로 | 변경 |
|---|---|
| `tools/lift_home.py`, `test/test_lift_home.py` | 새 파일. 수직 상승, 수평 직선, 홈 순서의 복귀 |
| `tools/start_y.py` | `--check-lift-home`, `--lift-home` 추가. 기존 모드의 직선 이동 금지는 유지 |

[검증 결과](../checks.md#2026-12-27-위로-올린-뒤-홈-복귀---lift-home)를 참고한다. 실기 이동은 남아 있다.

## 2026-12-27 놓친 뒤 자동 재개

`tools/live_observe.py`: `--smooth`에서 사과를 놓쳐도 자동 대기를 유지한다. 이전에는 R이 필요했다. Space 이후에는 계속 R이 필요하다. `test/test_live_observe.py`, `test/test_smooth_follow.py`를 함께 적용한다. [검증](../parts/centering/centering.md#첫-실기와-놓친-뒤-자동-재개)

## 2026-12-27 `--smooth` 한계 확대

각도 15 → 25°, 속도 상한 5 → 10°/s. `tools/smooth_follow.py`의 상수와 `tools/rgb_input.py`의 `max_excursion`, `max_rate` 인자, `tools/live_observe.py`, `tools/start_y.py`를 함께 적용한다. 다른 모드의 기본값은 같다. [값과 검증](../parts/centering/centering.md#각도-25-최고-10s로-확대)

## 2026-12-27 명령 하나로 홈, +Y, 추종

`tools/start_y.py`: `--move-from-home`에 홈 이동 포함, `--return-home`의 파일 비교 제거, 오류를 한 줄로 표시. `tools/lift_home.py`: 공구 방향에 따라 복귀 방식을 고르는 `go_home` 추가. [검증](../checks.md#2026-12-27-명령-하나로-홈-y-추종)
