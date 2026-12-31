# servol_stream 변경 기록

## 2026-12-29 손 검출과 영상 추적의 분리

기준은 `origin/codex`의 `d02c372`다. 자세 인식이 끝나야 추적과 판단으로 넘어가던 순서를 없애 판단 횟수를 카메라 속도까지 올리고, 분리 확정을 기다리는 동안의 실측을 버리지 않게 했다. 분리·포물선·확정 기준값, 로봇 이동 한도 10 mm, 50 mm/s, 250 mm/s², 100 ms 여유, ROS 인터페이스는 바꾸지 않았다. 새 동작은 `--async-pose`를 붙일 때만 켜졌으나 [2026-12-30](#2026-12-30-카메라-60-hz-고정)에 기본값으로 바꿨다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/rgb_async.py` (신규) | 없음 | `AsyncAppleTracker`와 작업 스레드 `Worker`. 자세 인식과 최초 사과 검출을 옮기고 대기 작업은 최신 한 장만 둔다. 늦게 온 손목은 같은 촬영 시각의 사과와 비교한다. 손 증거 유효 시간 `HAND_TTL_S` 0.200 s, 비교용 이력 `HISTORY_S` 0.500 s. 결과에 `hand_pending`, `hand_age_ms`를 더한다. |
| `tools/rgb_track.py` | `AppleTracker.update()`와 `acquire()` 안에 손목 깊이, 손 주변 영역, 확정 조건, 정지 사과 판정, 만료 처리가 섞여 있음 | 같은 식을 `wrist_range()`, `searches()`, `confirm()`, `moved()`, `begin()`으로 나누고 `acquire(..., candidates=None)`를 추가했다. 두 추적기가 규칙 하나를 공유하기 위한 분리이며 기존 방식의 결과는 같다. |
| `tools/rgb_flight.py` | 분리 확정 뒤의 표본부터 적합 | `ReplayPredictor` 추가. 같은 ID의 최근 0.350 s 실측을 보관했다가 분리 확정 프레임에서 기존 규칙에 차례로 입력한다. `FlightPredictor`와 `PreviewPredictor`는 그대로다. |
| `tools/live_follow.py` | 손목 증거가 없는 `held` 프레임은 `lost`로 해제 | `hand_pending`일 때 `_await_hand()`로 같은 ID의 연속성만 최대 350 ms 유지한다. 이동 권한은 없다. 준비 전이면 실측 6장을 처음부터 다시 모은다. `hand_pending`이 없는 기존 결과의 처리 경로는 같다. |
| `tools/live_observe.py`, `tools/rgb_observe.py` | 동기 추적기와 기존 예측기 | `async_pose=True`에서 위 추적기와 예측기를 쓰고 종료 시 작업 스레드를 닫는다. CSV 맨 뒤에 `hand_age_ms`, `replayed`, 요약에 `async_pose`, `pose_ms`를 추가한다. 끄면 기록 형식이 같다. |
| `tools/rgb_replay.py` | 열 `release_cue_used`로 예측기 선택 | 열 `replayed`가 있으면 `ReplayPredictor`로 재현한다. `--no-release-cue`를 주면 같은 기록을 기존 예측기로 계산해 비교한다. |
| `tools/start_y.py` | 옵션 없음 | `--async-pose` 추가. 기본값과 허용 모드는 2026-12-30 항목을 따른다. |

함께 옮길 시험은 신규 `test/test_rgb_async.py`와 항목을 추가한 `test/test_rgb_flight.py`, `test/test_tcp_acquire.py`, `test/test_live_tcp_flow.py`, `test/test_live_tcp_start.py`, `test/test_rgb_observe.py`, `test/test_tcp_cli.py`다. `test/test_rgb_async.py`는 `test/test_rgb_track.py`의 합성 검출기를 사용한다.

`docs/parts/flight/flight.md`의 2026-12-29 절도 함께 옮긴다. 이 절은 파일 끝에 새로 추가했고 기존 절은 고치지 않았다. [설계, 사용법, AS-01~08 검증과 남은 결정](../parts/flight/flight.md#2026-12-29-손-검출과-영상-추적의-분리)에 아래 내용의 근거가 있다.

- 시험은 362 → 399건이며 실패 0, 선택 CadQuery 4건 생략이다. `--no-async-pose`를 쓰면 CSV 열과 요약 항목이 변경 전과 같다.
- 합성 영상 벤치에서 접촉 전 확정은 30 Hz 9 → 28/35회, 60 Hz 37 → 38/38회다. 확정 시 남은 시간의 중앙값은 14 → 68 ms, 48 → 106 ms다.
- 실제 카메라, 로봇, GPU와 YOLO 가중치로는 실행하지 않았다. 옮긴 뒤 팔을 움직이지 않는 `--observe --preview-tcp`부터 확인한다.
- 모의 제어기로 돌린 실기 상태 기계 24회에서 이동 명령은 전후 모두 0회다. 로봇 이동 한도, 정착 여유, 패드 크기는 사용자 결정이 필요해 그대로 두었다. 4 m/s 상한은 2026-12-30에 바꿨다.

## 2026-12-29 자유낙하로 찾는 접촉점

위 항목 위에 이어서 적용했다. 정지 관측에서 접촉점을 더 자주, 더 일찍 확정하려는 변경이다. `--contact-fit`을 붙일 때만 켜지며 기존 예측기, 실기 이동 경로, 로봇 한도와 ROS 인터페이스는 바꾸지 않았다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/contact_fit.py` (신규) | 없음 | `ContactPredictor`. 픽셀 방향과 깊이를 각자의 오차로 가중해 적합하고 중력으로 비행을 판별한다. 상수: `PIXEL_SIGMA` 3 px, `INFLATION` 1.5, `OUTLIER_SIGMA` 3.5, `MAX_CONTACT_SIGMA_M` 0.025 m, `MAX_GRAVITY_SIGMA` 3 m/s², `MAX_CHI` 4, `WINDOW_S` 0.450 s, `MIN_VIEWS` 6, `MIN_DEPTHS` 4, `MIN_SPEED` 0.8 m/s, `STABLE_COUNT` 2, `STABLE_M` 0.020 m, `STABLE_S` 0.012 s. `rgb_flight.py`의 `FlightPredictor`를 상속하므로 함께 있어야 한다. |
| `tools/rgb_track.py` | 거리와 무관하게 새 후보로 추적 시작 | `AppleTracker.max_range_m`(기본 `None`, 기존과 같음)과 `beyond_range()` 추가. `acquire()`에서 막는 면 법선 방향으로 이 값보다 먼 실측 후보를 건너뛴다. 약 5 m 뒤 배경 물체를 잡던 문제 때문이다. |
| `tools/rgb_observe.py` | 예측기 두 가지 | `observe(..., contact_fit=False)` 추가. 켜면 `MAX_CANDIDATE_M` 3.0 m를 추적기에 넣고 결과에 `k`, `image_size`를 더한다. 탄도로 판정된 프레임은 손목 증거가 없어도 상태를 `flight`로 기록한다. CSV 맨 뒤에 `contact_views`, `contact_depths`, `camera_fx`, `camera_fy`, `camera_cx`, `camera_cy`, `image_w`, `image_h`, 요약에 `contact_fit`을 추가한다. 끄면 기록 형식이 같다. |
| `tools/rgb_replay.py` | 열 `replayed`, `release_cue_used`로 예측기 선택 | 열 `contact_views`가 있으면 `ContactPredictor`로 재현한다. `--contact-fit`, `--no-contact-fit`으로 바꿀 수 있다. 예전 기록은 저장된 픽셀과 XYZ로 카메라 내부값을 복원하며, 카메라가 움직인 기록은 거부한다. |
| `tools/start_y.py` | 옵션 없음 | `--contact-fit` 추가. RGB `--observe`에서만 허용하고 나머지는 ROS 시작 전에 거부한다. |

함께 옮길 시험은 신규 `test/test_contact_fit.py`와 항목을 추가한 `test/test_rgb_observe.py`, `test/test_rgb_track.py`, `test/test_tcp_cli.py`다. `docs/parts/flight/flight.md` 끝의 같은 제목 절도 함께 옮긴다. [방식, 사용법, 결과와 한계](../parts/flight/flight.md#2026-12-29-자유낙하로-찾는-접촉점)가 있다.

- 시험은 399 → 409건이며 실패 0, 생략 4건이다.
- 실기 기록 23개 투구에서 확정은 5 → 14개, 남은 시간의 중앙값은 95 → 151 ms다. 상수를 고른 기록과 같은 기록이다.
- 합성 벤치에서 접촉 전 확정은 30 Hz 4 → 20/20회, 60 Hz 19 → 20/20회다.
- 실제 카메라에서는 실행하지 않았다. 도착 시각을 약 15~20 ms 이르게 예측하는 편차의 원인도 확인되지 않았다.

## 2026-12-30 카메라 60 Hz 고정

위 두 항목 위에 이어서 적용했다. 카메라를 848×480 60 Hz로만 쓰기로 한 사용자 결정에 맞춰, 30 Hz를 전제로 하거나 영상 한 장당 이동량으로 정한 규칙을 고쳤다. 로봇 한도, 비행 확정 기준, 시간 검사와 ROS 인터페이스는 바꾸지 않았다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/start_y.py`의 `check_rate()`, `MIN_CAMERA_HZ` | `check_camera(rgb=True)`가 컬러·깊이 쌍 한 개만 확인 | 쌍 31개의 촬영 간격 중앙값으로 주기를 재고 55 Hz보다 낮으면 `RuntimeError`로 중단한다. 팔을 움직이거나 모델을 불러오기 전이며 `--check`에서도 검사한다. |
| `tools/start_y.py`의 `separate_detection()`, `--async-pose` | 붙일 때만 켜짐 | RGB `--observe`, 추종·막기 옵션이 없는 `--move-from-home`, `--move-from-home --block-tcp --auto-arm-once`에서 기본으로 켜진다. `--no-async-pose`로 끈다. 다른 모드에 `--async-pose`를 붙이면 ROS 시작 전에 거부한다. |
| `tools/live_follow.py`의 `_advancing()` 상한 | `distance <= 4.*dt` | `plausible_step(step, dt)`, 25 mm + 12 m/s × Δt. 이전 상한은 5 m/s 이상의 투구를 손을 떠나기 전에 모두 해제했다. `rgb_flight.py`의 함수를 가져온다. |
| `tools/live_follow.py`의 `_advancing()` 직전 변위 | `samples[-1]-samples[-2]` | Δt가 25 ms보다 짧으면 `samples[-1]-samples[-3]`. 60 Hz에서도 약 33 ms 구간으로 방향을 판단한다. |

카메라 실행 명령은 이 저장소 밖에 있다. `rgb_camera.color_profile:=848x480x60 depth_module.depth_profile:=848x480x60`을 함께 적용해야 관측이 시작된다.

함께 옮길 시험은 항목을 추가한 `test/test_start_y.py`, `test/test_live_tcp.py`와 새 기본값에 맞춘 `test/test_block_cli.py`, `test/test_live_tcp_start.py`, `test/test_start_sequence.py`, `test/test_tcp_cli.py`다. 문서는 `README.md`의 카메라 준비 문장, `docs/parts/flight/flight.md`의 명령과 끝의 같은 제목 절을 옮긴다. [변경 이유, 검증 결과, 남은 시간에 움직일 수 있는 거리](../parts/flight/flight.md#2026-12-30-카메라-60-hz-고정)가 있다.

- 시험은 409 → 412건이며 실패 0, 생략 4건이다.
- 모의 제어기로 돌린 60 Hz 투구 6회에서 손을 떠나기 전 해제는 6 → 0회다. 6회 모두 시간이 모자라 이동 명령은 0회다.
- 실제 카메라와 로봇으로는 실행하지 않았다.
- 투구 거리를 늘려도 확정 시 남은 시간은 약 200 ms다. 패드 크기, 조준 범위와 로봇 한도는 사용자 결정이 필요해 바꾸지 않았다.

## 2026-12-30 접촉점으로 계속 고치며 이동

위 세 항목 위에 이어서 적용했다. 확정된 뒤 한 번 움직이면 남은 시간이 약 200 ms뿐이어서, 손을 떠난 직후부터 움직이며 목표를 고치게 했다. `--track-contact` 또는 `--rehearse-contact`를 붙일 때만 켜진다. 기존 막기의 한도(10 mm, 50 mm/s, 250 mm/s²)와 확정 기준, 기록 형식은 바꾸지 않았다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/contact_track.py` (신규) | 없음 | `ContactTrack(LiveFollow)`와 예행용 `rehearse()`. 상수: `RADIUS_M` 0.100, `SETTLE_S` 0.060, `DELAY_MS` 80, `START_SIGMA_M` 0.30, `MAX_OFFSET_M` 0.50, `BLIND_S` 0.25, `AFTER_S` 0.10, 기본 `SPEED_MM_S` 50, `ACCEL_MM_S2` 250, 상한 450과 5,000. `_ahead()`가 반영 전 명령까지 계산하고 `reach()`가 접촉 전에 멈출 수 있는 거리로 목표를 자른다. 이동 중 허용 오차는 Y 5 mm, 회전 0.5°다. 이동 중에는 제어기 FK 대신 URDF FK를 쓰며, 시작 때 반경 가장자리 8곳에서 둘의 차이가 2 mm, 0.2° 이내인지 검사한다. |
| `tools/contact_fit.py`의 `View`, `Arc`, `flight_window()`, `ContactPredictor` | 카메라 자세 한 개 | 사진마다 카메라 자세를 저장해 적합한다. `ContactPredictor.camera`를 호출자가 프레임마다 지정한다. `Arc`와 `flight_window()`의 `camera` 인자를 없앴다. 카메라가 고정이면 기존 시험 결과와 같다. 결과에 `estimate`, `estimate_s`를 더해 25 mm보다 불확실한 추정도 볼 수 있다. 확정 조건은 그대로다. |
| `tools/follow_driver.py`의 `FollowDriver(stream=False)`, `stream()` | `MoveLine` 서비스만 사용 | `stream=True`일 때 `dsr_msgs2/msg/ServolStream`을 `/dsr01/dsr_controller2/servol_stream`에 발행한다. 2초 안에 구독자가 없으면 중단한다. 회전 한도 5°/s, 20°/s², `time` 0. |
| `tools/live_observe.py`의 `observe_live(track_contact=None)`, `rehearse_live()` | 없음 | `(mm/s, mm/s², ms)`를 받으면 `ContactPredictor`, `ContactTrack`, `MAX_CANDIDATE_M`을 쓴다. CSV 맨 뒤에 `estimate_x_m`, `estimate_z_m`, `estimate_left_ms`, 요약에 `track_contact`를 추가한다. |
| `tools/start_y.py` | 옵션 없음 | `--track-contact`, `--rehearse-contact`, `--track-limits MM_S MM_S2`, `--track-delay-ms`. 허용되지 않는 조합은 ROS 시작 전에 거부한다. `preflight_follow(stream=)`가 팔을 돌리기 전에 `ServolStream` 메시지를 확인한다. |
| `servol_test.sh`, `tools/servol_test.py` (신규) | 없음 | 로봇만으로 `servol_stream`의 지연, 속도, 목표 교체 반응, 정지 거리를 잰다. 기본은 점검만 한다. `--go-start`는 `start_y.py`의 `turn_from_home()`으로 홈에서 +Y까지 카메라 없이 이동하고, `--move`는 반응을 잰다. `--levels` 1~4, 기본 2. 결과 `delay_ms`를 `--track-delay-ms`에 넣는다. `follow_driver.py`의 `stream()`과 `start_y.py`의 `load_setup()`, `close_to()`를 사용한다. |
| `tools/rgb_view.py`의 `_motion()` | 목표를 표시하는 상태 5개 | `tracking`, `finished` 추가. |

함께 옮길 시험은 신규 `test/test_contact_track.py`, `test/test_servol_test.py`와 항목을 추가한 `test/test_follow_driver.py`, `test/test_live_tcp_flow.py`, `test/test_live_tcp_start.py`다. `test_live_tcp_flow.py`는 `test_contact_track.py`의 모의 팔 `Servo`를 사용한다. 문서는 `docs/parts/flight/flight.md` 끝의 같은 제목 절을 옮긴다. [동작, 현장 순서, 결과와 한계](../parts/flight/flight.md#2026-12-30-접촉점으로-계속-고치며-이동)가 있다.

- 시험은 412 → 437건이며 실패 0, 생략 4건이다.
- 모의 296회에서 지연 80 ms일 때 빗나간 거리 중앙값은 정지 82 mm, 50 mm/s 76 mm, 450 mm/s 12 mm다.
- 실제 로봇과 카메라로는 실행하지 않았다. 토픽 이름, 명령 지연, 실제 가속도를 현장에서 먼저 확인해야 한다.
- 로봇 한도는 사용자 결정이 필요해 기본값을 기존 막기 한도로 두었다.

## 2026-12-30 SciPy 1.17 이상 호환

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/kinematics.py`의 `Arm.frames()` | `Rotation.from_euler("z", q)` | `Rotation.from_euler("z", np.reshape(q, (-1, 1)))`. SciPy 1.17.1과 1.18.1은 축 하나에 관절 6개를 1차원으로 넣으면 `Expected last dimension of angles`로 거부한다. 계산 결과는 같다. |

- 같은 가상환경(SciPy 1.17.1, NumPy 2.5.3)에서 가짜 로봇으로 `servol_test.sh` 점검과 1단계를 확인했다.
- 실제 로봇에서는 Wi-Fi를 거쳐 `--go-start`로 +Y 자세까지 이동했다. 반응 시험은 이동 전에 두 번 중단됐다. 관절 값이 보통 27 ms, 최대 184 ms 늦었고 `CheckMotion`, `Ikin` 응답이 60 ms를 넘었다. 드라이버가 켜진 PC나 유선 연결에서 실행해야 한다.
- OpenCV 5.0.0과 NumPy 2.5.3에서는 `tools/rgb_replay.py`의 `geometry()`가 `pose.yml`을 읽지 못해 관련 시험 6건이 실패한다. 실기 제어와 반응 시험은 이 함수를 쓰지 않는다. 아직 고치지 않았다.
