"""말 종류 판별을 Claude(비전)에 물어보기(2026-12-04 시험).

키·굵기만으로는 흰 말 높이가 배경 때문에 잘 안 재지고(킹 23 mm로 나옴), 나이트·비숍처럼 키가 비슷한 종류는 구분이
어려워 사진을 보여 주고 종류를 묻습니다. 답은 JSON 스키마로 받습니다(종류 K Q R B N P, 색 w/b, 확신도).
인증: ANTHROPIC_API_KEY 환경 변수(또는 ant auth login 프로필). 인터넷 필요, 한 번에 몇 초.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass

import cv2
import numpy as np

MODEL = "claude-opus-5-5"
KIND_NAMES = {"K": "king", "Q": "queen", "R": "rook", "B": "bishop", "N": "knight", "P": "pawn"}

PROMPT = """These are photos of ONE chess piece from a robot's cameras. Pieces are either white (cream/ivory) or \
orange-brown (the "black" side). The piece of interest stands alone at the center of each crop; ignore anything at \
the edges. Identify its type.

Hints for this set: pawn = shortest, small ball head; rook = straight tower with a notched (crenellated) top; \
knight = horse head, asymmetric profile; bishop = tall with a pointed/oval mitre head, often with a slit; \
queen = tall with a coronet of small balls; king = tallest, with a cross on top.
{extra}
Answer with the piece type letter: K (king), Q (queen), R (rook), B (bishop), N (knight), P (pawn)."""

SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": list(KIND_NAMES)},
        "color": {"type": "string", "enum": ["w", "b"]},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
    "required": ["kind", "color", "confidence", "reason"],
    "additionalProperties": False,
}


@dataclass
class KindGuess:
    kind: str | None
    color: str | None
    confidence: str
    reason: str
    model: str = MODEL


def _png_b64(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return base64.standard_b64encode(buf.tobytes()).decode("ascii")


def classify(images: list[np.ndarray], labels: list[str] | None = None, extra: str = "",
             client=None, allow_none: bool = False) -> KindGuess:
    """images: RGB 사진(말이 가운데 오게 자른 것) 1~3장. labels: 사진마다 설명(예: 'side view from tripod')."""
    import anthropic
    client = client or anthropic.Anthropic()
    content = []
    for i, img in enumerate(images):
        if labels:
            content.append({"type": "text", "text": f"Photo {i + 1}: {labels[i]}"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png_b64(img)}})
    schema = SCHEMA
    if allow_none:  # 자리가 비었을 수도 있을 때(보관 줄 훑기): 종류에 "none"
        schema = json.loads(json.dumps(SCHEMA))
        schema["properties"]["kind"]["enum"] = list(KIND_NAMES) + ["none"]
        schema["properties"]["color"]["enum"] = ["w", "b", "none"]
        extra = extra + ("\nThe spot may be EMPTY: if no piece stands at the center, "
                         "answer kind \"none\" and color \"none\".")
    content.append({"type": "text", "text": PROMPT.format(extra=extra)})
    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        betas=["server-side-fallback-2026-06-01"],
        fallbacks=[{"model": "claude-opus-4-8"}],  # 정책 거절 시 같은 요청을 다른 모델로(분류라 드묾)
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": content}],
    )
    if resp.stop_reason == "refusal":
        return KindGuess(None, None, "low", "refusal")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        return KindGuess(None, None, "low", f"JSON 아님: {text[:80]}")
    return KindGuess(d.get("kind"), d.get("color"), d.get("confidence", "low"), d.get("reason", ""), resp.model)


def crop_around(rgb: np.ndarray, pose, base_xyz, height: float = 0.07, half_w: float = 0.03,
                scale: int = 4) -> np.ndarray:
    """삼각대 사진에서 base_xyz(판 좌표계 m)에 선 말 둘레를 잘라 키움(말이 사진에서 작아서)."""
    b = np.asarray(base_xyz, float)
    pts = pose.project([b + [dx, dy, dz] for dx in (-half_w, half_w) for dy in (-half_w, half_w) for dz in (0.0, height)])
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    crop = rgb[y0:y1, x0:x1]
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
