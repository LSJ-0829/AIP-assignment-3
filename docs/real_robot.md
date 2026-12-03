# 실물 로봇: 다른 컴퓨터에서 이어서 하기 (2026-12-03)

태스크 1·2·3을 실물 SO-101로 수행하는 방법과, 새 컴퓨터에서 같은 상태로 다시 세우는 순서입니다.
시뮬레이션 쪽은 README, 실물 보정 과정 기록은 `docs/sim2real.md`.

## 1. 방식 요약

- **집기 자세는 가르친 관절값을 그대로 씀**(`config/taught_squares.json`, 97개).
  체스판 64칸 + 흰 말 보관 `sw0`~`sw15` + 주황 말 보관 `sb0`~`sb15` + 인계 자리 `hand`.
  2026-12-03 리더 암 텔레옵(`scripts/teach_teleop.py`)으로 97개 모두 다시 기록. 위아래 이동만 IK(자세 유지)로 계산합니다.
- **삼각대 카메라 한 대로 판 인식**(`chessbot/board_vision.py`): 판 안쪽 꼭짓점 49개 → 칸 좌표.
  주황 = 채도, 흰 말 = 칸보다 밝음 + **빈 판 사진과의 차이로 받침 위치 보정**(밝은 칸 위 흰 말).
  판 밖 자리(보관·인계)는 카메라 자세(solvePnP)로 3D 원기둥을 투영해 **빈 자리 사진과 비교**.
- 태스크(`chessbot/real_tasks.py`, 실행 `scripts/chess_tidy.py`):
  - 1 sort: 플레이어가 잡힌 말을 인계 자리(흰 상자 위)에 놓으면 색에 맞게 sw/sb 다음 빈 자리로.
  - 2 clear: 판 위 모든 말을 색에 맞게 sw/sb로.
  - 3 setup: 보관 줄의 말을 인계 자리에 세워 높이로 종류를 판별(`config/piece_kinds.json`) → 시작 칸으로.
  - 옮길 때마다 사진으로 놓였는지 확인, 못 집었으면 2번까지 다시.

## 2. 저장소에 들어 있는 실물 상태

| 파일 | 내용 |
|---|---|
| `calibration/follower.json` | 팔로워(로봇) lerobot 보정. **가르친 관절값은 이 보정 기준**이므로 반드시 이 파일을 씀 |
| `calibration/leader.json` | 리더 암 보정(2026-12-03, 어깨 회전 범위가 좁게 기록됨: 텔레옵에는 문제없음) |
| `config/real_config.json` | 포트, 카메라 주소, 관절 영점 보정(shoulder_lift +12.36, elbow −0.36, wrist +13.06도) |
| `config/taught_squares.json` | 97개 집기 자세(이전 기록은 `taught_squares_*before*.json`) |
| `config/piece_kinds.json` | 종류별 높이 보정(현재 주황 룩만: 태스크 3 전에 쓰는 종류를 모두 보정할 것) |
| `outputs/real/board_empty*.{png,npy}` | 빈 판 사진 + 그때 판 꼭짓점 |
| `outputs/real/spots_empty*.{png,npy}` | 보관·인계 자리가 빈 사진 + 꼭짓점 |
| `outputs/real/storage_state.json` | 보관 자리 어디에 말이 있는지(로봇이 기록) |

삼각대·판·종이 띠 위치가 바뀌면 사진 기준(`board_empty`, `spots_empty`)은 다시 찍고(아래 5), 판·로봇 위치가 바뀌면
97개 자세를 다시 가르칩니다(`teach_teleop.py`).

## 3. 새 컴퓨터 준비 (Windows + WSL2 Ubuntu)

```bash
# WSL
git clone https://github.com/LSJ-0829/AIP-assignment-3.git
cd AIP-assignment-3

# lerobot 환경(0.7.1, 소스 설치)
conda create -n lerobot python=3.12 -y && conda activate lerobot
git clone https://github.com/huggingface/lerobot.git ~/lerobot
cd ~/lerobot && git checkout v0.7.1 && pip install -e ".[feetech]" && cd -
pip install -r requirements.txt   # mujoco 등(기구학 모델에 필요)

# 로봇 보정 파일을 lerobot 자리로
mkdir -p ~/.cache/huggingface/lerobot/calibration/robots/so_follower \
         ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader
cp calibration/follower.json ~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json
cp calibration/leader.json   ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/leader.json
```

Windows 쪽:
1. [usbipd-win](https://github.com/dorssel/usbipd-win) 설치. 로봇 보드(CH343, `1a86:55d3`)를 WSL에 붙임
   (관리자 PowerShell에서 처음 한 번 `usbipd bind --busid <번호>`, 그 뒤 `usbipd attach --wsl --busid <번호>`;
   `scripts/attach_robot.ps1` 참고). `usbipd list`로 번호 확인.
2. WSL에서 권한: `sudo chmod 666 /dev/ttyACM0` (리더도 쓰면 `/dev/ttyACM1`).
   팔로워/리더 구분: 팔로워 모터의 Homing_Offset이 `calibration/follower.json`과 같음.
3. 카메라는 Windows Python으로 서버를 띄움(WSL에서 USB 카메라를 직접 못 씀). Windows에 `pip install opencv-python numpy`:
   ```
   python scripts/windows_camera_server.py --index 2 --port 8765            # 삼각대(C270), 먼저 띄움
   python scripts/windows_camera_server.py --backend msmf --index 2 --port 8766   # 손목(지금 태스크에선 안 씀)
   ```
   (이 노트북 2026-12-03: 0·1번은 노트북 내장 카메라, 손목은 DirectShow로 열면 삼각대와 충돌해 MSMF로.)
   카메라 번호는 컴퓨터마다 다름: `http://127.0.0.1:8765/frame.png`를 열어 판이 보이는지 확인.
   WSL이 mirrored 네트워크가 아니면 `config/real_config.json`의 `tripod_url`을 Windows 주소로.

## 4. 실행

```bash
conda activate lerobot
python scripts/chess_tidy.py
```
입력: `1`(sort, `1 3` = 3개) · `2`(clear) · `3`(setup) · `l`(상태 보기) · `c R`(종류 보정) · `s`/`s empty`(보관 기록) ·
`e`(빈 자리 사진). 끄기 = 입력 대기 중 Ctrl+C. 동작 중 Ctrl+C = 그 태스크만 멈추고 대기 자세로.
각 태스크 기록: `outputs/real/task_<태스크>_<시각>/log.json`(성공 판정·단계별 결과) + 사진.

그 밖의 도구:
- `python scripts/taught_pick.py move e2 sb0` : 두 자리 사이 한 번 옮기기(사진 확인 없음), `check d4` : 칸 위로 내려가 보기
- `python scripts/teach_teleop.py [--from d5 | --only sw3 hand]` : 리더 암으로 자세 다시 가르치기
- `python scripts/reteach_squares.py --list` : 칸 자세가 격자에서 벗어난 정도

## 5. 자리를 옮겼거나 새로 세울 때 순서

1. 판·보관 종이 띠·인계 상자 배치(로봇 왼쪽 = a파일 쪽 = 주황 sb, 오른쪽 = 흰 sw, 인계는 로봇 오른쪽 앞 상자 위).
   보관 자리 번호: 카메라 쪽 끝 줄부터 `0` = 안쪽(판 쪽), `1` = 바깥쪽, `2`,`3` = 다음 줄 ... 로봇 쪽으로.
2. `teach_teleop.py` 로 97개 자세 기록.
3. 판 위·보관·인계 자리를 모두 비우고 `chess_tidy.py` 에서 `e` (빈 자리 사진) → '판이 비어 있으면 y'에 `y`
   (빈 판 사진). 눈으로 판이 빈 것을 확인할 것: 인식이 놓친 말이 있으면 그 말이 계속 안 보이게 됨. 사람 팔·그림자가 화면에 없게.
4. 태스크 3을 쓸 종류마다 인계 자리에 세우고 `c P`, `c R` ... (색마다 따로, 1~2번씩).

## 6. 알려진 문제 (2026-12-03 기준)

- 집기 실패가 가끔(특히 일부 칸): 놓은 뒤 사진 확인으로 다시 시도함. 그리퍼 값으로는 쥐었는지 알 수 없음.
- 사람 팔·그림자가 화면에 있으면 흰 말 칸을 한 칸 틀리게 볼 수 있음 → 사진 찍을 때 손을 치울 것.
- 로봇 가까운 밝은 칸 위 흰 폰을 못 보는 경우가 있음(2026-12-03 태스크 2에서 e2 흰 폰을 놓치고 '성공' 판정):
  태스크 2 뒤 판을 눈으로 확인. 삼각대가 빈 자리 사진 때보다 3 px 넘게 밀리면 log에 경고가 남음 → `e`로 다시 찍기.
- 보관 자리 확인은 옆 자리 말을 잡을 수 있음(검색 범위 ±8 mm, 투영 보정 −11 mm). 실패 시 log.json의 `dst_seen` 확인.
- 종류 판별은 높이·폭만 씀: 비슷한 높이(나이트·비숍)는 헷갈릴 수 있음.
