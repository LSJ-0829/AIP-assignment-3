"""카메라 각도 맞추기용 실시간 미리보기(Windows에서 실행, windows_camera_server.py가 켜져 있어야 함).

    python camera_preview.py                 # http://127.0.0.1:8765 에서 받아 창에 표시

화면에 체스판 안쪽 꼭짓점 7x7을 찾으면 초록 점과 'BOARD OK'를 그립니다(판 위 기물을 치운 상태에서).
판 전체와 양옆 보관 줄, 인계 위치가 모두 화면 안에 들어오고, 판이 화면의 절반 이상을 차지하게 맞추세요.
q 또는 Esc로 끝.
"""

from __future__ import annotations

import argparse
import time
import urllib.request

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    a = ap.parse_args()
    cv2.namedWindow("camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("camera", 960, 720)
    last_check, ok, corners = 0.0, False, None
    while True:
        try:
            data = urllib.request.urlopen(a.url + "/frame.png", timeout=2).read()
        except OSError as e:
            print("프레임을 못 받음:", e)
            time.sleep(0.5)
            continue
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if time.time() - last_check > 0.5:  # 판 인식은 0.5초마다
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ok, corners = cv2.findChessboardCornersSB(gray, (7, 7))
            last_check = time.time()
        view = img.copy()
        h, w = view.shape[:2]
        cv2.line(view, (w // 2, 0), (w // 2, h), (200, 200, 200), 1)
        cv2.line(view, (0, h // 2), (w, h // 2), (200, 200, 200), 1)
        if ok:
            cv2.drawChessboardCorners(view, (7, 7), corners, ok)
        sat = int((img.max(axis=2) >= 250).mean() * 1000) / 10
        cv2.putText(view, "BOARD OK" if ok else "board not found", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 200, 0) if ok else (0, 0, 255), 2)
        cv2.putText(view, f"saturated {sat}%", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255) if sat > 1 else (0, 200, 0), 2)
        cv2.imshow("camera", view)
        if cv2.waitKey(30) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
