"""chessbot: 보드게임 카페 체스 정리·재세팅 로봇 시뮬레이션 (인공지능프로젝트 과제 3, B팀).

import하면 환경 ID "ChessTidy-v0"가 등록됩니다.
"""

from chessbot.env import ENV_ID, LOOK, TASKS, ChessConfig, ChessTidyEnv, PiecePoses, register

register()

__all__ = ["ENV_ID", "LOOK", "TASKS", "ChessConfig", "ChessTidyEnv", "PiecePoses", "register"]
