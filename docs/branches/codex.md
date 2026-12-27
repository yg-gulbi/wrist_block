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

## 2026-12-27 포물선 영상 추적과 TCP 고정 Y 차단 모의

기준은 `0ca9869`이다. 사용자는 손목과 Y를 고정하고 공이 올 X·Z에 TCP를 먼저 정지시키는 방식을 선택했다. 포물선 하강 중에도 영상 검색은 계속한다.

| 함께 옮길 경로 | 기존 기본값 | 추가 기능과 이유 |
|---|---|---|
| `tools/start_y.py`, `tools/rgb_observe.py`, `tools/rgb_view.py` | 기존 RGB 관측과 패드 옵션 | 정지 RGB `--observe --preview-tcp`로만 선택한다. 실기·패드 옵션은 혼용하지 않는다. 가상 TCP 위치와 예측 오차 및 3D 검색을 구분한다. |
| `tools/rgb_track.py`, `tools/tcp_search.py` | 직전 픽셀 속도로 검색 | 새 모드에서 같은 ID의 60 ms 이내 유효한 포물선 추정이 있을 때 다음 노출의 3D 위치를 투영한다. 이동을 보류한 뒤에도 공을 찾는다. |
| `tools/tcp_preview.py` | 기존 모의는 손을 따라가고 첫 차단 목표를 고정 | 손에 들고 있을 때 TCP 대기, 공 반경만 적용, TCP 기준 Y 고정, 확정 후 X·Z 경로를 제약 내에서 갱신한다. 기존 이동 한도와 정착 시간을 적용한다. |
| `tools/rgb_replay.py` | 기존 설정 복원 | `--preview-tcp`로 기존 기록을 비교할 수 있다. 새 기록의 `tcp_only` 열로 자동 복원하고 `--no-preview-tcp`로 해제한다. |

`test/test_tcp_{cli,preview,replay,search}.py`, `test/test_rgb_{observe,view}.py`도 함께 옮긴다. 기존 미커밋 홈 복귀와 연속 추종 수정은 포함하지 않는다. ROS 인터페이스와 실기 동작을 유지했다. 기본 재생 25건이 동일했고 새 방식의 한 투구에서 다음 검출 중심까지 평균 오차는 10.85 px에서 3.77 px로 줄었다. 시간 부족과 실제 검출 지속 여부는 남은 과제다. [TCP-01~06 시험과 한계](../parts/flight/flight.md#2026-12-27-tcp만으로-막는-모의)를 참고한다.

## 2026-12-27 D435i 전면 개방형 보호 케이스

작업 시작 기준은 `0ca9869`이며 병행 작업 `cb42334` 이후 이 항목을 추가했다. 모형 사과의 몸통이 유리에 닿을 가능성을 줄이고 RGB·IR 광로에 구조물이 들어오지 않게 하는 가조립용 설계다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/camera_guard.py` | 케이스 설계 없음 | 후면 M3 간격 45 mm, 벽 2.8 mm, 턱 간격 29 mm, 돌출 8 mm로 앞과 양옆을 개방한 STL·STEP 생성 |
| `test/test_camera_guard.py` | 기구 시험 없음 | 선택 설치한 CadQuery에서 솔리드·메시, 장착부, 광로 4개, 구 접촉을 차례로 검사 |
| `docs/parts/camera_guard/` | 장착 도면 없음 | 설계 기록, 가조립용 제작 묶음과 1:1 대조 도면 추가 |

[CG-01~04](../parts/camera_guard/camera_guard.md) 공칭 설계 시험 통과. 세로 광로 여유는 1.324 mm, 지름 80 mm 강체 구의 정면 여유는 5.088 mm다. CG-05는 실제 브래킷과 출력 치수, 장착 전후 영상 및 더미 충격 시험 전까지 보류한다. ROS와 실기 코드는 그대로다.

## 2026-12-27 실기용 TCP 차단

기준은 `7eac2b0`이다. 포물선 추적을 유지하면서 사용자가 허용한 투구에 한해 고정된 Y와 손목 방향으로 TCP의 X·Z 이동을 요청한다. 기존의 별도 홈 복귀와 연속 손목 추종 작업은 포함하지 않는다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/start_y.py`, `tools/live_observe.py` | 실기 차단은 손 추종과 함께 사용 | `--move-from-home --block-tcp`에서 +Y 도착 후 해제로 시작한다. R로 한 투구만 준비하고 창·로그에서 준비와 차단을 구분한다. |
| `tools/live_follow.py` | 실제 장착 법선에서 계산, 손에 들었을 때 추종 | 장착 검증 후 TCP의 Y와 +Y 법선으로 계산하고 손에 든 동안 이동 0회다. 10 mm, 50 mm/s, 250 mm/s², 100 ms 여유를 유지한다. 공통 종료 경로에서 피드백 나이와 끝점을 확인할 때까지 정지 감시를 유지한다. |
| `tools/rgb_view.py`, `tools/tcp_search.py` | 정지 모의만 포물선 검색과 TCP 표시 | 움직이는 카메라의 노출 시점 FK로 검색하고 실기에서 `TCP BLOCK`과 `3D search`를 표시한다. |
| `tools/tcp_telemetry.py` | 실기 차단 전용 토크 기록 없음 | `joint_states`와 두 읽기 전용 서비스로 6축 위치·속도, effort, 관절 및 외력 토크와 누락을 분리한다. |

`test/test_live_tcp.py`, `test/test_live_tcp_flow.py`, `test/test_live_tcp_start.py`, `test/test_tcp_telemetry.py`를 함께 옮긴다. 기존 ROS 인터페이스와 다른 실행 모드의 CSV 열은 유지했다. [L0~L4 근거와 현장 절차](../parts/flight/flight.md#2026-12-27-실기용-tcp-차단)에 따라 오프라인 검증을 마쳤다. 합성 2 mm 차단 요청 1회, 보관 투구 0회다. 실제 동작과 접촉, 토크 기록, 시작 경로의 물리적 간섭과 정지 시간 확인은 현장 인수에 남겼다.

## 2026-12-27 TCP 한 번 자동 준비

기준 `7571367`. 사용자가 요청한 R 없는 첫 투구 준비와 던지기 직전의 추적 유지 기능을 추가했다. 기존 수동 명령과 실기 이동 제한을 유지했다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/start_y.py`, `tools/live_observe.py` | +Y 재검사 후 수동 R 필요 | `--move-from-home --block-tcp --auto-arm-once`에서 첫 수집만 자동으로 시작한다. 완료·취소·이탈 후 재시작을 막고 요약에 준비 횟수와 해제 사유를 남긴다. |
| `tools/live_follow.py` | 손 추종 기준 초과 또는 3D 누락 즉시 해제 | 새 옵션에서 같은 ID의 연속 접근과 손에 든 상태의 최대 2장 깊이 공백을 350 ms 이내 관측한다. 복귀 후 실측 최소 2장과 별도 포물선 확정이 필요하다. |
| `tools/rgb_view.py` | 수집과 준비 완료가 모두 ARMED로 보임 | AUTO ONCE, 수집, 대기, 투구 전환, 깊이 누락 및 해제 사유를 구분한다. |

`test/test_live_tcp.py`, `test/test_live_tcp_flow.py`, `test/test_live_tcp_start.py`, `test/test_rgb_view.py`도 함께 옮긴다. ROS와 기존 CSV 형식은 유지했다. [A1~A4 검증](../parts/flight/flight.md#2026-12-27-tcp-한-번-자동-준비와-투구-직전-추적)에서 각 투구를 별도 재생했을 때 분리까지 유지 0/3 → 2/3, 미확정 명령 0회다. 실기 인수는 남았다. 별도 미커밋 홈 복귀 및 연속 손목 추종 수정은 포함하지 않았다.

## 2026-12-27 TCP 자동 차단 지연과 연속 관측

기준 `cb890fb`. 첫 투구 전의 일시적인 영상 지연을 구분하고 초기 비행에서 다음 영상 검색 범위를 잡는다. 기존 `--move-from-home --block-tcp --auto-arm-once`에 적용한다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/live_observe.py`, `tools/tcp_input.py`, `tools/tcp_display.py` | 추론 사이에 수신하고 주 루프에서 화면 합성 | 전용 수신, 최신 RGB-D와 노출 자세 한 묶음, 화면 합성 작업 한 개. 상태 전환 시 이전 화면을 버린다. 기존 ROS 인터페이스 유지. 자동 CSV 끝에 정합 나이·대기·교체 누계를 추가한다. |
| `tools/live_follow.py`, `tools/rgb_view.py` | 100 ms 초과 시 정지 대기도 즉시 해제 | 같은 ID의 정지 대기에서만 최대 150 ms 지연 시 차단 금지 후 2초 안에 실측 6장 재확인. 첫 복귀는 250 ms·100 mm 이내. 비행 중 지연·조작 중지는 해제한다. |
| `tools/tcp_search.py` | 포물선 검증 전에는 2D 검색 | 초기 측정 3점부터 중력과 항력을 반영해 이미지 검색만 보정한다. 명령 조건과 실측 사용 원칙을 유지한다. |
| `tools/tcp_standby.py` | 대기 위치에 따른 실제 차단 시간 비교 없음 | 저장한 현재 자세, 손 위치와 이전 예측점을 비교한다. 실기 대기 이동을 추가하지 않았다. |

함께 옮길 시험은 `test/test_live_tcp.py`, `test/test_live_tcp_flow.py`, `test/test_rgb_view.py`, `test/test_tcp_input.py`, `test/test_tcp_display.py`, `test/test_tcp_search.py`, `test/test_tcp_standby.py`다. [B1~B4 근거](../parts/flight/flight.md#2026-12-27-tcp-자동-차단의-지연과-추적-연속성)에서 모의 이동 1회, 보관 실측 명령 0회, 직전 재생 준비 회복 1회를 확인했다. 고정 Y·손목과 10 mm 이동 제한은 유지했다. 실제 지연과 차단 성공 여부는 현장 검증이 필요하다. 별도 작업 중인 홈 복귀·중앙 정렬 변경은 제외했다.

## 2026-12-27 초기 인식과 가변 속도 차단

기준 `129a603`. 현장 `step123-ff258pe3`에서 준비 도중 103.87 ms 지연으로 첫 시도가 끝났다. 자동 TCP 차단의 준비 복구, 영상 처리와 접촉 전 정지 판단을 변경했다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/rgb_models.py`, `tools/rgb_track.py` | 사람마다 광역·확대 모델을 개별 호출 | `batch_search=True`에서 동일 단계 손 영역을 일괄 추론하고 후보가 불가능한 빨강 8화소 미만 영역을 생략한다. |
| `tools/live_observe.py`, `tools/rgb_view.py` | 자세와 카메라 FK 직렬 처리, 재확인 횟수만 표시 | 같은 영상에 병렬 처리, 6장 진행 수, 최초 회복·단절·전송 기록, 자동 모드 CSV에 호출·FK·속도·가속도·이동·관측 시간 열 추가. 기존 ROS 서비스 형식 유지. |
| `tools/rgb_input.py`, `tools/tcp_input.py` | 첫 정합 이후에도 영상 1초 공백이면 즉시 종료 | 관절이 신선한 경우에만 정합 시간 초과를 구분한다. 해제 후 최대 4초 더 관측하고 복구 후에는 R이 필요하다. |
| `tools/live_follow.py` | 첫 6장 중 지연되면 즉시 해제, 동일한 FK 두 번 조회 | 최초 수집도 150 ms 이내 짧은 지연에서 연속성 검사와 새 실측 6장을 요구한다. 2초 기한 유지. 이동 명령이 없고 관절값이 정확히 일치하는 같은 프레임에서만 FK를 재사용한다. |
| `tools/tcp_timing.py`, `tools/follow_driver.py` | 50 mm/s, 250 mm/s² 고정 요청 | 기존 한도 내에서 거리와 잔여 시간으로 두 값 계산. 재검사 후 단일 직선 전송. 자동 차단 정지 확인 여유를 50 → 100 ms로 바꾸고 계획에 한 프레임을 추가한다. |

`test/test_rgb_batch.py`, `test/test_tcp_acquire.py`, `test/test_tcp_input.py`, `test/test_tcp_timing.py`, `test/test_live_follow.py`, `test/test_live_tcp.py`, `test/test_live_tcp_flow.py`를 함께 옮긴다. [설계 및 S1~S4 검증](../parts/flight/flight.md#2026-12-27-첫-인식과-도착-시간-기반-tcp-차단)에서 원본 준비 해제를 재현하고 새 코드의 모의 준비 완료를 확인했다. 기존 미커밋 홈 복귀와 손목 중앙 정렬 변경은 제외했다. 현장 GPU·카메라 지연, 실제 정지와 공 접촉은 후속 검증 대상이다.
