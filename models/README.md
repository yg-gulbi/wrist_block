# RGB 관측 모델

[RGB 관측 STEP 1–7](../README.md#step-17--rgb로-사람과-사과-추적하기)는 모든 모델을 로컬 파일에서 읽습니다. 실행 중 가중치를 내려받거나 패키지를 설치하지 않습니다. 신뢰할 수 있는 출처의 가중치만 사용하세요.

저장소에는 NanoTrack v2 ONNX 두 파일과 라이선스가 들어 있습니다. 아래 공식 링크에서 포즈와 사과 검출용 YOLO 파일 두 개를 받아 `models/`에 두고 SHA-256을 확인하세요. 별도의 과일 모델 `best.pt`도 준비해야 RGB 관측과 추종을 시작할 수 있습니다.

| 모델 파일 | 용도 |
|---|---|
| `models/yolov8n-pose.pt` | 전체 컬러 영상에서 사람을 검출합니다. 각 사람의 COCO 키포인트 9와 10에서 왼쪽과 오른쪽 손목을 찾습니다. |
| `models/yolo26s.pt` | 손목 주변 영상에서 COCO의 `apple` 클래스를 찾고 빨간색과 손목 거리를 확인합니다. |
| `models/fruit/best.pt` | 검출에 실패하면 탐색 영역별로 작은 빨간 후보를 최대 두 곳까지 확대해 이 모델의 `Apple` 클래스로 검사합니다. |
| `models/nanotrack_backbone_sim.onnx`, `models/nanotrack_head_sim.onnx` | 첫 검출 또는 사용자가 클릭한 물체의 특징을 뽑고 이후 영상에서 같은 물체의 위치와 크기를 추적합니다. |

사과가 손목에서 분리된 후보(`separated`)가 되면 포즈 모델로 약 0.2초마다 원래 손목을 다시 확인합니다. YOLO·NanoTrack의 위치에 정렬 깊이를 결합해 3차원 궤적이 자유비행 조건을 통과하면 `flight`로 표시합니다. [STEP 5의 가상 접촉면 예측](../docs/checks.md#rgb-접촉-예측-판정-기준)은 물리 모델로 계산하므로 추가 가중치가 필요 없습니다. [기록 재계산](../README.md#rgb-기록으로-예측-다시-확인하기)에서는 영상 모델을 불러오지 않습니다.

사람 자세 가중치는 [Ultralytics 공식 배포 파일](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt)입니다. [포즈 모델 문서](https://docs.ultralytics.com/tasks/pose/)와 [Ultralytics 라이선스](https://www.ultralytics.com/license)를 참고하세요.

[YOLO26s 공식 배포 파일](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt)과 [검출 모델 설명](https://docs.ultralytics.com/models/yolo26/)을 참고하세요. [NanoTrack v2 원본 가중치](https://github.com/HonglinChu/SiamTrackers/tree/master/NanoTrack/models/nanotrackv2)에는 [배포 라이선스 사본](NanoTrack-LICENSE)을 포함했습니다. OpenCV DNN으로 첫 특징을 추출하고 ONNX Runtime의 CPU 세션으로 후속 프레임을 처리합니다.

저장소 루트에서 `sha256sum models/*.pt models/*.onnx`로 확인할 수 있습니다.

```text
646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b  models/yolo26s.pt
c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212  models/yolov8n-pose.pt
530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4  models/nanotrack_backbone_sim.onnx
0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9  models/nanotrack_head_sim.onnx
```

과일 가중치는 별도 로컬 학습 파일입니다. 다른 위치의 파일을 사용하려면 `./step123.sh --observe --model-dir "models/fruit"`에서 디렉터리 경로를 바꾸세요. 그 안의 `best.pt`에 `Apple` 클래스가 있어야 합니다. 나머지 모델은 저장소의 `models/`에서 찾습니다.

## 로봇 없이 모델 점검

Python 3에서 NumPy, OpenCV, PyTorch, Ultralytics, ONNX Runtime을 사용합니다. CUDA를 사용할 수 있으면 첫 번째 GPU에서 FP16으로 실행하고, 이외에는 CPU를 사용합니다.

```bash
cd ~/wrist_block
python3 tools/rgb_models.py --benchmark
```

Ultralytics 예제 `zidane.jpg`와 과일 디렉터리의 `test/labels`, `test/images`에서 찾은 빨간 사과 사진으로 모든 모델을 따로 점검합니다. `--directory`로 벤치마크용 과일 디렉터리를 지정하고 `--device cpu`로 CPU를 선택할 수 있습니다. 출력은 검출 결과와 CPU로 결과를 가져오는 시간까지 포함한 처리 시간의 중앙값 및 95백분위수입니다. 손에 든 모형 사과의 검출과 실제 카메라 지연은 [실물 시험](../docs/checks.md#실물-rgb-관측)에서 따로 확인하세요.
