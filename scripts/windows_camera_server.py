"""Windows에서 웹캠(C270) 사진을 WSL로 넘겨 주는 작은 서버. WSL 기본 커널에는 웹캠 드라이버가 없어서 씁니다.

Windows 파이썬(opencv-python 설치)에서 실행합니다. WSL은 mirrored 네트워크라 127.0.0.1로 받습니다.

    python windows_camera_server.py --index 1 --port 8765                    # 삼각대 C270
    python windows_camera_server.py --backend msmf --index 2 --port 8766     # 손목 Innomaker
    # 노출 고정(흰 칸·흰 기물이 하얗게 날아가지 않게):  --exposure -6   (DirectShow 값, 작을수록 어두움)

WSL 쪽: chessbot.real_io.RemoteCamera("http://127.0.0.1:8765") 또는 curl http://127.0.0.1:8765/frame.png -o f.png
- /frame.png : 지금 프레임(무손실 PNG)
- /info      : 해상도·노출 설정(JSON)
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


class Grabber:
    def __init__(self, index: int, width: int, height: int, exposure: float | None, mjpg: bool, backend: str = "dshow"):
        self.cap = cv2.VideoCapture(index, cv2.CAP_MSMF if backend == "msmf" else cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise SystemExit(f"카메라 {index}를 열 수 없습니다")
        if mjpg:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if exposure is not None:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # DirectShow: 수동
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        self.lock = threading.Lock()
        self.frame = None
        self.t = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.t = f, time.time()

    def png(self) -> bytes | None:
        with self.lock:
            f = self.frame
        if f is None:
            return None
        ok, buf = cv2.imencode(".png", f)
        return buf.tobytes() if ok else None

    def info(self) -> dict:
        c = self.cap
        return {"width": int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "exposure": c.get(cv2.CAP_PROP_EXPOSURE), "auto_exposure": c.get(cv2.CAP_PROP_AUTO_EXPOSURE),
                "frame_age_s": round(time.time() - self.t, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=1)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--no-mjpg", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="WSL이 NAT 네트워크면 0.0.0.0 (WSL에서는 Windows 호스트 IP로 받음: ip route의 default via 주소)")
    ap.add_argument("--backend", choices=("dshow", "msmf"), default="dshow",
                    help="손목 Innomaker는 msmf 2번(2026-12-01 기준), 삼각대 C270은 dshow 1번")
    a = ap.parse_args()
    g = Grabber(a.index, a.width, a.height, a.exposure, not a.no_mjpg, a.backend)

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/frame"):
                body, ctype = g.png(), "image/png"
            elif self.path.startswith("/info"):
                body, ctype = json.dumps(g.info()).encode(), "application/json"
            else:
                body, ctype = b"/frame.png or /info", "text/plain"
            if body is None:
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"카메라 {a.index} → http://{a.host}:{a.port}/frame.png  (Ctrl+C로 끝)")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
