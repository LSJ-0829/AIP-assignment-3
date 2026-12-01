# 실물(sim2real) 준비 기록 — 2026-12-01

시뮬레이션 정책(ChessPolicy)을 그대로 실물 SO-101 팔로워에 붙였습니다. 이 문서는 오늘 맞춘 세팅·보정값,
실행 순서, 확인한 것과 남은 문제를 정리합니다. 보정 사진·자료는 `outputs/real/`(git 제외)에 있습니다.

## 1. 하드웨어·연결

| 장치 | 연결 | 비고 |
|---|---|---|
| SO-101 팔로워 | CH343 USB 직렬(Windows COM3) → `usbipd attach --wsl --busid <id>` → WSL `/dev/ttyACM0` | `sudo chmod 666 /dev/ttyACM0` (또는 udev 규칙) |
| 삼각대 카메라 Logitech C270 | Windows DirectShow 1번 → `scripts/windows_camera_server.py --index 1 --port 8765` | 판 건너편에서 로봇 쪽을 내려다봄 |
| 손목 카메라 Innomaker U20CAM | Windows MSMF 2번 → `windows_camera_server.py --backend msmf --index 2 --port 8766` | 그리퍼에 고정, 집게 사이로 아래를 봄 |

- WSL 기본 커널에는 웹캠 드라이버가 없어서 카메라는 Windows에서 PNG로 받아 옵니다(WSL mirrored 네트워크, 127.0.0.1).
- USB를 다시 꽂으면 카메라 번호·busid가 바뀝니다. 사진이 검게 나오면 서버를 다시 띄웁니다.
- conda: `~/miniforge3` 의 `lerobot` 환경(lerobot 0.7.1 + mujoco 3.15 + so101-nexus 0.8.1 + opencv).

## 2. 보정값(오늘 실측)

| 항목 | 값 | 어디에 | 잰 방법 |
|---|---|---|---|
| 관절 캘리브레이션 | `~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json` (그리퍼 범위 2038~3225) | lerobot | `lerobot-calibrate` |
| 관절 영점 차(실물 = 모델 + 값) | 어깨 들기 +12.36, 팔꿈치 -0.36, 손목 +13.06도 | `outputs/real/real_config.json` | 집게 끝으로 판 꼭짓점 8곳(판 옮기기 전·후) 짚기 → `scripts/teach_corners.py`, 잔차 RMS 4 mm |
| 집게 길이 | 회전축 높이 `PIVOT_Z = -0.0297`(기본 모델보다 집게 끝이 1.0 cm 손목 쪽) | `chessbot/gripper.py` | 위와 같이 함께 맞춤 |
| 그리퍼 값 ↔ 벌림 | lerobot 0 = 닫힘, 8 → 집게 끝 20 mm, 20 → 50 mm(약 1.2도/1) | `real_config.gripper_open_angle` | 자로 잼 |
| 판 | 칸 2.5 cm(x, 랭크) x 2.7 cm(y, 파일), 두께 2.5 cm, 칸 영역 로봇 쪽 모서리 x = 12.9 cm, 판이 0.9도 돌아 있음(반영 안 함) | `chessbot/scene.py` ChessLayout | 위와 같이 함께 맞춤 |
| 판 글자·시작 배치 | 로봇 쪽 8랭크, a파일 = 로봇 오른쪽. 백 h·g파일, 흑 a·b파일(뒷줄 R N B Q K B N R = 1→8랭크) | ChessLayout `rank1_far`, `file_a_negy`, `start_on_files` | 사진 |
| 삼각대 카메라 자세 | 위치를 재지 않고 매번 빈 판 사진의 안쪽 꼭짓점 7x7을 판에 정렬(`align_to_board`, 오차 0.3~0.5 px) | `outputs/real/camera.json` | `real_setup.py camera` |
| 빈 작업대 사진 | 기물 없이 팔 대기 자세에서 | `outputs/real/background.png` | `real_setup.py background` |
| 관절 한계 | 실물 캘리브레이션 범위를 모델 각으로 옮긴 값(2도 여유) | `kinematics.REAL_LIMITS_DEG` | 계산 |
| 속도 | 정책 속도 x0.3(손끝 4.5 cm/s), 관절 공간 10도/s | `real_config.speed_scale` | 사용자 요청 |

## 3. 실행 순서

```bash
conda activate lerobot
cd code
python scripts/real_setup.py look            # 대기 자세
python scripts/real_setup.py camera          # 삼각대 정렬 + 배치 겹쳐 그림(outputs/real/camera_overlay.png)
python scripts/real_setup.py background      # 기물을 모두 치운 뒤 빈 작업대 사진
python scripts/real_setup.py scan            # 인식 확인(outputs/real/scan.png)
python scripts/pick_test.py g5 P             # 칸을 정해 한 개 집었다 놓기(인식 없이)
python scripts/run_real.py --task clear      # 태스크 실행(Enter = '게임 끝')
```

보정 도구: `teach_corners.py`(손으로 꼭짓점 짚기·맞춤), `touch_test.py`(손끝 내려 닿기), `gripper_set.py`(그리퍼 값),
`wrist_servo_cal.py`(손목 카메라 위치 조정 보정), `setup_gripper_motor.py`(그리퍼 모터 교체 시 ID·캘리브레이션).

## 4. 정책에서 실물 때문에 바꾼 것

- 집은 뒤·놓은 뒤 연직으로 올라감(기울여 잡아도 로봇 쪽으로 끌지 않음, `lift_pose`).
- 실물: 손끝을 아래로(90도) 먼저, 안 되는 먼 칸만 덜 기울임(`REAL_PITCHES`, 뒤로 젖히기 없음). 판을 로봇 쪽으로 6 cm
  옮긴 뒤 4~8랭크와 3랭크 대부분이 수직, 나머지는 70~80도.
- 실물 V자 그리퍼는 기물을 쥐어도 거의 닫힌 값으로 읽혀 '빈손' 판단을 끔(`grasp_check=False`).
- 나이트는 머리 방향에 직각으로 집게를 맞춤(`grip_axis`, 시뮬레이션은 정답 방향, 카메라는 학습한 방향 추정).
- 손목 카메라로 집기 직전 위치 미세 조정(`wrist_servo`, 보정 완료·동작 시험 중).
- 종류가 애매한 기물은 손목 카메라로 위에서 다시 봄(`inspect_uncertain`, 시뮬레이션에서 학습).

## 5. 확인한 것(실물)

- 그리퍼 모터 6개 통신·캘리브레이션, 그리퍼 0~100 동작.
- 삼각대 카메라 판 정렬(칸 이름이 실제 칸 위에 맞음), 로봇 원점 표시가 로봇 받침 위.
- 집기·놓기: g5 폰(수직) 여러 번 성공, b4 폰(80도) 성공(옆 b5 폰을 조금 밂).
  h2 나이트(70도)는 판을 옮기기 전에는 실패 → 판을 로봇 쪽으로 옮김(다시 시험 필요).
- 인식(빈 작업대 사진 차이): 판 위 6개 중 전경은 모두 잡히지만, 받침 판정에서 3개를 놓침(아래 2번).

## 6. 남은 문제와 다음 할 일

1. 판을 옮긴 뒤 집기 재확인(h2·a5 등 먼 칸, 기울인 칸). 판 0.9도 회전을 배치에 반영.
2. 실물 인식: 전경 차이 기준 15(시뮬레이션 8)는 맞음. 받침 판정(`_base_center`, `_side_bands`)이 시뮬레이션 기물 치수
   (받침 반지름 9 mm, 목 폭 15.5 mm)를 써서 실물 일부 기물(d2 폰, e3, e7)을 놓침 → 실물 기물 받침·몸통 치수를 재서
   `PIECE_SPECS`·`BASE_R`·`NECK_WIDTH`와 옆 띠 범위를 맞출 것.
3. 종류 분류기: 지금 `models/kind_classifier.npz`는 이전(상공) 카메라용이라 자동으로 쓰지 않음 →
   `real_setup.py collect` / `train`으로 실물 사진 학습.
4. 손목 위치 조정: 머리(원) 검출이 목·이웃 기물로 튀는 경우가 있어 마지막 시험에서 놓침(`servo_lost`) → 머리 검출
   개선 후 90도(수직) 보정 추가.
5. 실물 보관 줄·인계 위치는 아직 정하지 않음(배치는 판 양옆으로 가정).
6. 시뮬레이션: 실물 배치(판 위치·두께, 집게 길이)로 바뀌어 평가·분류기를 다시 돌려야 함(이전 결과표는 바뀌기 전 값).

## 7. 시뮬레이션 재구성(지금 세팅 그대로)

오늘 맞춘 값은 모두 저장소에 들어 있어, 아래만으로 같은 시뮬레이션(실물과 같은 배치·카메라 시점·그리퍼)을 다시 만들 수 있습니다.

| 무엇 | 파일 | 값 |
|---|---|---|
| 판·칸·글자 방향·시작 배치·보관 줄·인계 위치 | `chessbot/scene.py` `ChessLayout` 기본값 | 칸 2.5x2.7 cm, 두께 2.5 cm, 칸 영역 x 12.92~32.92 cm, y -10.79~+10.81 cm |
| 삼각대 카메라(시뮬레이션 카메라) | `ChessLayout.cam_pos / cam_target / cam_fovy` | (0.672, -0.097, 0.528) m → (0.141, 0.024, 0), 세로 화각 36.2도(C270, 640x480) |
| 실물 카메라 정렬 결과 사본 | `config/camera_tripod_2026-12-01.json` | `CameraModel.load()`로 읽음 |
| V자 그리퍼(집게 길이·벌림) | `chessbot/gripper.py` | `PIVOT_Z = -0.0297`, 집게 6 cm, 벌림 -8~22.3도 |
| 실물 관절 범위(모델 각) | `chessbot/kinematics.py` `REAL_LIMITS_DEG` | 정책이 `real_limits=True`일 때 사용 |
| 실물 연결·영점·그리퍼 대응·속도 | `config/real_config.json` (이 컴퓨터의 `outputs/real/real_config.json`이 없으면 이것을 씀) | 영점 어깨 +12.36, 팔꿈치 -0.36, 손목 +13.06도, 그리퍼 100 = 2.103 rad, 속도 x0.3 |
| 대기 자세 | `chessbot/env.py` `LOOK_DEG` | (0, -90, 0, 70, 0)도 |

```bash
source ~/venvs/assignment2/bin/activate        # 또는 conda activate lerobot
python scripts/evaluate.py --task sort --seeds 0-4 --cameras    # 지금 배치·카메라로 평가
python scripts/train_kind_classifier.py --train 800 --test 100  # 삼각대 시점 종류 분류기 다시 학습(모델 파일 갱신)
python scripts/train_wrist_classifier.py                         # 손목 분류기
python scripts/record_rollout.py --task clear --seed 0 --cameras --speed 2
```

주의: `models/kind_classifier.npz`는 이전(상공) 카메라로 학습한 것이라 특징 크기가 달라 자동으로 쓰지 않습니다(위 명령으로
다시 학습). README 1장의 결과표도 바뀌기 전 배치의 값입니다. `scripts/draw_layout.py`(배치 그림)는 아직 이전 상공 카메라 값을
써서 고쳐야 합니다.
