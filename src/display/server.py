"""Local web UI: one shared, in-memory Connect6 game per server process."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..connect6 import Connect6


class ResetRequest(BaseModel):
    size: int = Field(default=19, ge=1, le=19, strict=True)


class MoveRequest(BaseModel):
    action: int = Field(ge=0, strict=True)


class GameState(BaseModel):
    size: int
    win_length: int
    board: list[list[int]]
    current_player: int
    stones_left: int
    move_count: int
    done: bool
    winner: int | None
    last_move: tuple[int, int] | None
    history: list[tuple[int, int, int]]
    status: str


def create_app() -> FastAPI:
    app = FastAPI(title="Connect6")
    game = Connect6()
    static = Path(__file__).parent / "static"

    def snapshot() -> GameState:
        return GameState(
            size=game.size,
            win_length=game.win_length,
            board=game.board.tolist(),
            current_player=game.current_player,
            stones_left=game.stones_left,
            move_count=game.move_count,
            done=game.done,
            winner=game.winner,
            last_move=game.last_move,
            history=game.history,
            status=game.status_line(),
        )

    @app.get("/api/state", response_model=GameState)
    async def state():
        return snapshot()

    @app.post("/api/reset", response_model=GameState)
    async def reset(request: ResetRequest):
        nonlocal game
        game = Connect6(size=request.size)
        return snapshot()

    @app.post("/api/move", response_model=GameState)
    async def move(request: MoveRequest):
        if game.done:
            raise HTTPException(status_code=409, detail="Game is over. Start a new game.")
        # Check bounds before step(), whose error formatter assumes a valid column.
        if request.action >= game.size * game.size:
            raise HTTPException(status_code=400, detail="That move is off the board.")
        try:
            game.step(request.action)
        except ValueError:
            raise HTTPException(status_code=400, detail="That intersection is occupied.") from None
        return snapshot()

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(static / "index.html")

    app.mount("/static", StaticFiles(directory=static), name="static")
    return app


app = create_app()
