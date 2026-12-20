# K-pop Step Classification from 3D Pose

MediaPipe BlazePose 3D 관절 좌표(하체 10개 관절)로 K-pop 기본 스텝 5가지를 분류하는 PyTorch 프로젝트입니다.

| 라벨 | 동작 |
|---|---|
| `crab` | 양발을 벌렸다 모으며 옆으로 이동 |
| `penguin` | 발끝을 바깥으로 돌리며 걷기 |
| `hiphop_twostep` | 좌우로 한 발씩 딛는 투스텝 |
| `charleston` | 한 발씩 앞뒤로 차기 |
| `runningman_reverse` | 제자리에서 발을 뒤로 끄는 런닝맨 |

- 입력: 1초(30프레임) 조각, 프레임당 하체 10개 관절의 위치와 속도 (30 x 60)
- 모델: 1D CNN 5개의 예측 평균, 학습 때 춤추는 방향을 ±60° 안에서 무작위로 회전 (기준 모델: 제공된 MLP)
- 결과 (5-fold 교차검증, 영상 88개, 각 영상은 그 영상을 학습하지 않은 모델이 예측)

| 모델 | 영상별 조각 정확도 | 영상 단위 정답률 |
|---|---|---|
| MLP (기준, 위치만) | 45.6% | 45.5% |
| MLP + 속도 | 56.4% | 61.4% |
| 1D CNN + 속도 | 76.2% | 81.8% |
| 1D CNN + 속도 + 클래스 균형 | 77.7% | 87.5% |
| + 회전 학습 | 84.1% | 89.8% |
| **+ 회전 학습 + 5개 평균 (최종)** | **86.2%** | **90.9%** |

최종 모델을 고를 때 쓰지 않은 새 분할 5가지에서도 영상 단위 정답률 평균이 85.5% → **91.8%** 로 올랐습니다 (`p5_run_experiments.py --repeat`).

테스트 영상(학습에 쓰지 않은 별도 영상, 작성자가 아닌 사람이 춤, 스텝당 1개, 모두 5개): **영상 5/5 정답, 1초 조각 60/64 (93.8%)**. 회전 폭을 정할 때 이 결과를 한 번 참고했습니다 (REPORT 3.4절).

데모 영상 (1분 2초, 테스트 영상 5개 + 틀린 순간 0.5배속 다시 보기)은 저장소에 올리지 않고 E-class로 제출합니다. 만드는 명령은 아래 "4. 테스트 영상"에 있습니다.

자세한 설계, 실험, 분석은 [docs/REPORT.md](docs/REPORT.md)에 있습니다.
Assignment 02(3D 모션 데이터 후처리) PPT는 [docs/Assignment02_3D_motiondata.pptx](docs/Assignment02_3D_motiondata.pptx)입니다.

---

## 1. 설치

Python 3.10이 필요합니다.

```bash
git clone https://github.com/yurim0000/kpop-step-classification.git
cd kpop-step-classification
pip install -r requirements.txt
```

conda를 쓰면 `pip install` 대신 아래 두 줄로 설치합니다 (데모 영상을 만드는 6단계에 필요한 ffmpeg까지 설치됩니다).

```bash
conda env create -f environment.yml
conda activate ai_ml_final
```

- Python 3.10, mediapipe 0.10.21, torch 2.14.1 (CPU), opencv, scipy, pandas, matplotlib, viser, ffmpeg
- Windows에서는 **Anaconda Prompt에서 `conda activate ai_ml_final`을 한 뒤** 실행하세요. 환경을 켜지 않고 환경의 python.exe를 직접 부르면 scipy가 DLL 오류(0xc06d007f)로 멈출 수 있습니다.
- 모든 명령은 저장소 맨 위 폴더에서 실행합니다.

## 2. 바로 해 보기 (영상 없이, 학습된 모델 사용)

저장소에는 영상 88개에서 뽑은 관절 좌표(`data/raw_keypoints/`)와 학습된 모델(`checkpoints/`)이 들어 있습니다.

```bash
python scripts/p4_predict.py data/raw_keypoints/penguin/penguin_2.npz
```

- 콘솔에 스텝별 확률과 `Predicted action: ...`가 나옵니다.
- 브라우저에서 http://localhost:8080 을 열면 3D 골격이 재생됩니다. 끝낼 때는 Ctrl+C.
- Unity용 CSV가 `data/output/<영상>_<예측>.csv`로 저장됩니다.

## 3. 전체 파이프라인

영상 없이 처음부터 다시 실행하는 순서입니다.

```bash
python scripts/p1_2_post_processing.py      # 선택: 제공된 높이 보정. 결과는 data/processed/, 최종 모델은 쓰지 않음
python scripts/p2_create_dataset.py         # 데이터셋 만들기
python scripts/p3_train_mlp.py              # 학습
python scripts/p4_predict.py data/test_keypoints/crab/crab_test1.npz   # 예측과 3D 화면
```

| 단계 | 명령 | 하는 일 | 결과 |
|---|---|---|---|
| 0 | `python scripts/p0_mirror_videos.py` | 영상 좌우반전 증강, 원본-반전 짝 기록 | `data/raw_videos/` 에 반전 영상, `data/mirror_pairs.json` |
| 1 | `python scripts/p1_create_raw_keypoints.py` | 영상에서 MediaPipe 3D·2D 관절 추출 (이미 추출한 파일은 건너뜀) | `data/raw_keypoints/<step>/*.npz` |
| 1-3 | `python scripts/p1_3_analyze_postprocessing.py` | 후처리 전후 비교 (Assignment 02) | `data/output/all_metrics.csv`, 그래프 |
| 2 | `python scripts/p2_create_dataset.py` | 특징 생성, 1초 조각, 영상 단위 train/val 분할 | `data/dataset/` |
| 3 | `python scripts/p3_train_mlp.py` | 모델 학습 (`MODEL_TYPE = "cnn"` 또는 `"mlp"`) | `checkpoints/best_<type>.pth`, `model_meta.json` |
| 4 | `python scripts/p4_predict.py <npz>` | 영상 1개 예측 + 3D 뷰어 + Unity CSV | 콘솔, http://localhost:8080 |
| 5 | `python scripts/p5_run_experiments.py` | 5-fold 교차검증 실험 표 (약 15분) | `docs/figures/` |
| 5 | `python scripts/p5_run_experiments.py --repeat` | 새 분할 5가지에서 최종 모델 재확인 | `docs/figures/repeated_cv.csv` |
| 6 | `python scripts/p6_make_demo.py` | 데모 영상 (원본 + 골격 + 예측) | `data/output/demo.mp4` |

- 영상은 저작권 때문에 저장소에 넣지 않았습니다. 0·1단계와 6단계는 영상이 있을 때만 돌아갑니다. 영상 없이도 2~5단계는 그대로 재현됩니다.
- 영상 위치와 이름: `data/raw_videos/<step>/<step>_<n>.mp4` (폴더 이름이 라벨).
- 3단계의 모델은 2단계의 분할(시드 42)로 학습합니다. 5단계는 모든 영상을 한 번씩 검증에 쓰는 5-fold로 평가합니다.

## 4. 테스트 영상 (학습에 쓰지 않은 다른 사람의 영상)

```text
data/test_videos/<step>/<step>_test1.mp4   (영상, 저장소에는 없음)
data/test_keypoints/<step>/<step>_test1.npz (관절 좌표, 저장소에 포함)
```

```bash
python scripts/p1_create_raw_keypoints.py --test     # -> data/test_keypoints/
python scripts/p4_predict.py data/test_keypoints/crab/crab_test1.npz
python scripts/p6_make_demo.py --test --seconds 11            # -> data/output/demo_test.mp4 (테스트 5개 + 틀린 순간 0.5배속 다시 보기)
```

## 5. 설정

모든 설정은 각 파일 위쪽의 상수입니다.

| 파일 | 상수 | 기본값 | 뜻 |
|---|---|---|---|
| `scripts/features.py` | `FEATURE_SET` | `"lower"` | 하체 10개 관절 (`"full"`: 33개) |
| | `NORMALIZE` | `"video"` | 카메라 각도 정렬 + 다리 길이로 크기 맞춤 |
| | `VELOCITY` | `True` | 관절 속도 추가 |
| | `ROOT_MOTION` | `False` | 2D 영상의 골반 이동 추가 (실험용) |
| `scripts/p2_create_dataset.py` | `SEQ_LENGTH`, `STRIDE` | 30, 15 | 조각 길이, 간격 (프레임) |
| | `MAX_WINDOWS_PER_VIDEO` | 20 | 학습 영상 하나에서 쓰는 조각 수 상한 |
| | `SEED` | 42 | 분할 시드 |
| `scripts/p3_train_mlp.py` | `MODEL_TYPE` | `"cnn"` | `"mlp"` 로 바꾸면 기준 모델 |
| | `CLASS_WEIGHTS` | `True` | 클래스 불균형 보정 |
| | `ROTATE`, `MAX_ANGLE` | cnn만 `True`, 60 | 학습 조각을 수직축으로 ±60° 안에서 무작위 회전 |
| | `MEMBERS` | cnn 5, mlp 1 | 시드를 바꿔 학습해 확률을 평균 내는 모델 수 |
| `scripts/p5_run_experiments.py` | `N_FOLDS` | 5 | 교차검증 fold 수 |

학습 때 쓴 특징 설정은 `data/dataset/feature_meta.json`, 모델 종류는 `checkpoints/model_meta.json`에 자동 기록되고, p4와 p6은 이 파일을 읽어 학습 때와 똑같이 처리합니다.

## 6. 폴더 구조

```text
scripts/            파이프라인 (p0 ~ p6), features.py (입력 특징)
utils/viser_test.py 3D 뷰어
data/raw_keypoints/ 관절 좌표 .npz (원본 44 + 반전 44)
data/test_keypoints/ 테스트 영상 관절 좌표 .npz (5개)
data/mirror_pairs.json  원본-반전 짝
data/excluded/      발 가시성이 나빠 제외한 영상의 번호 대응표
data/dataset/       feature_meta.json, labels.json (나머지는 p2가 생성)
checkpoints/        best_cnn.pth (최종, 모델 5개 포함), best_mlp.pth (기준), model_meta.json
docs/REPORT.md      보고서
docs/figures/       실험 표, 그래프, 혼동행렬
docs/Assignment02_3D_motiondata.pptx  Assignment 02 PPT (4장)
docs/assignment02/  Assignment 02 그림·실험 스크립트
```
