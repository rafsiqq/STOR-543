# builtin
from pathlib import Path
from contextlib import asynccontextmanager
from random import choice
from typing import Annotated

# external
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field, model_validator

# internal
from src.display.methods import PROJECT_ROOT, builtin_methods, load_methods
from src.game.agent import TacticalAgent
from src.rl.agent.selection import ActMode


Cell = Annotated[int, Field(ge=-1, le=1, strict=True)]
BoardRow = Annotated[list[Cell], Field(min_length=1, max_length=19)]


class MoveRequest(BaseModel):
    board: list[BoardRow] = Field(min_length=1, max_length=19)
    current_player: int = Field(strict=True, ge=-1, le=1)
    stones_left: int = Field(ge=1, le=2, strict=True)
    mode: ActMode = "evaluate"

    @model_validator(mode="after")
    def validate_position_shape(self):
        if any(len(row) != len(self.board) for row in self.board):
            raise ValueError("Board must be square.")
        if self.current_player == 0:
            raise ValueError("Current player must be 1 or -1.")
        return self


class MoveResponse(BaseModel):
    action: int | None


def create_app(config_dir: str | Path | None = None) -> FastAPI:
    directory = Path(config_dir) if config_dir is not None else PROJECT_ROOT / 'configs' / 'routes'

    @asynccontextmanager
    async def lifespan(app):
        app.state.methods = load_methods(directory)
        try:
            yield
        finally:
            app.state.methods.clear()

    app = FastAPI(title="Connect6", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    static = Path(__file__).parent / "static"

    @app.get('/api/methods')
    def methods():
        return builtin_methods() + [method.metadata() for method in app.state.methods.values()]

    @app.post("/api/move/{method_id}", response_model=MoveResponse)
    def move(method_id: str, request: MoveRequest):
        if method_id == 'tactical':
            board = np.asarray(request.board)
            if not (board == 0).any():
                return MoveResponse(action=None)
            player = 1 if request.current_player == 1 else 2
            return MoveResponse(action=TacticalAgent().choose(np.where(board == -1, 2, board), player, request.stones_left))
        if method_id != 'random':
            method = app.state.methods.get(method_id)
            if method is None:
                raise HTTPException(status_code=404, detail='Unknown method')
            if len(request.board) not in method.config.board_sizes:
                sizes = ', '.join(f'{size} × {size}' for size in method.config.board_sizes)
                raise HTTPException(status_code=422, detail=f'{method.config.name} supports board sizes: {sizes}')
            try:
                return MoveResponse(action=method.suggest(request.board, request.current_player, mode=request.mode))
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
        size = len(request.board)
        actions = [
            row * size + col
            for row, cells in enumerate(request.board)
            for col, cell in enumerate(cells)
            if cell == 0
        ]
        return MoveResponse(action=choice(actions) if actions else None)

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(static / "index.html")

    app.mount("/static", StaticFiles(directory=static), name="static")
    return app


app = create_app()
