# servol_rt 변경 기록

## 2026-12-31 servol_rt 접촉점 이동

`origin/main`과 `origin/servol_stream`을 병합한 `3d2e715` 위의 작업이다. `servol`은 반응이 느려 `--track-contact`의 이동을 `servol_rt`로 바꿨다. 다른 실행 모드의 이동 방식은 그대로다.

| 함께 옮길 경로 | 변경 전 | 변경 후와 이유 |
|---|---|---|
| `tools/rt_path.py`, `tools/rt_stream.py` (신규) | 없음 | 5차 경로와 5 ms 전송 전용 프로세스. 영상 처리가 전송을 늦추지 않게 한다. 부모가 0.25초 조용하면 스스로 감속한다. 같은 토픽에 다른 발행자가 있으면 시작하지 않는다. |
| `tools/rt_test.py`, `rt_test.sh` (신규) | 없음 | 카메라 없이 rt 이동의 속도를 재는 시험 |
| `tools/contact_track.py` | `servol` 목표, 반경 100 mm, 한도 450 mm/s, 지연 80 ms, 한 번 이동 | rt 경로, 방향별 최대 250 mm, 한도 800 mm/s와 5,000 mm/s², 지연 30 ms, 관절 범위 50°. 비행 조건으로만 출발하고 50 mm/s로 복귀한다. |
| `tools/live_follow.py` | 감시 정지 후 항상 종료 | `MotionGuard(recover=True)`일 때만 정지 확인 뒤 계속한다. 관절 범위와 깊이 누락 한도를 클래스 값으로 분리했다. 기본 동작은 같다. |
| `tools/live_observe.py`, `tools/rgb_view.py` | 한 번 준비 후 `R` 필요 | `--track-contact`에서 10초 대기, 자동 재준비, 복귀. 화면에 `START IN`, `RETURNING`을 표시한다. |
| `tools/contact_fit.py` | 측정한 깊이를 그대로 사용 | `ContactPredictor(depth_bend=0.)` 추가. `--track-contact`에서만 0.025를 넣어 깊이 z를 `z − 0.025 × z²`로 고친다. 기본값은 이전과 같다. 원인은 확인하지 못한 보정이다. |
| `tools/rgbd_record.py`, `record_step123.sh`, `upload_recordings.sh` (신규) | 투구 영상을 저장하지 않음 | 컬러, 깊이, 촬영 시각, 관절각을 `runs/rgbd-*/`에 저장하고 사용자의 구글 드라이브로 복사한다. 영상은 저장소에 넣지 않는다. |
| `tools/tcp_input.py`, `tools/start_y.py` | 고정된 관절 입력 한도 | 이동 속도에 맞춘 한도를 전달하고 `ServolRtStream`을 미리 확인한다. |

함께 옮길 시험은 신규 `test/test_rt_stream.py`, `test/test_rt_test.py`, `test/test_rgbd_record.py`와 수정한 `test/test_contact_track.py`, `test/test_contact_fit.py`, `test/test_live_tcp_flow.py`, `test/test_live_tcp_start.py`다. 문서는 `docs/images/contact-estimate-20261231.png`와 함께 옮긴다. 이 브랜치에는 홈 복귀(`tools/lift_home.py`)와 손목 중앙 정렬(`tools/center_follow.py`, `tools/smooth_follow.py`) 변경도 함께 들어 있다. `tools/live_follow.py`, `tools/live_observe.py`, `tools/start_y.py`에 두 작업이 섞여 있어 나누지 않았다. 해당 변경의 기록은 [main 문서](main.md)와 [중앙 정렬 문서](../parts/centering/centering.md)에 있다.

시험은 484건 통과, 30건 생략이다. 실기 투구 9번에서 2~73 mm 움직였고 접촉점에 도달한 투구는 없다. 첫 접촉점이 실제보다 높게 나오는 문제가 남았다. 깊이 보정은 기록으로만 확인했고 실기에서는 시험하지 않았다. [동작, 투구 결과, 오차 원인과 남은 일](../parts/flight/flight.md#2026-12-31-servol_rt로-접촉점까지-이동)에 근거가 있다.
