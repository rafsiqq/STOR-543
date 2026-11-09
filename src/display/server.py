"""Serve the demo UI and stateless, single-stone move suggestions."""

from pathlib import Path
from random import choice
from typing import Annotated

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator


Cell = Annotated[int, Field(ge=-1, le=1, strict=True)]
BoardRow = Annotated[list[Cell], Field(min_length=1, max_length=19)]


class MoveRequest(BaseModel):
    board: list[BoardRow] = Field(min_length=1, max_length=19)
    current_player: int = Field(strict=True, ge=-1, le=1)
    stones_left: int = Field(ge=1, le=2, strict=True)

    @model_validator(mode="after")
    def validate_position_shape(self):
        if any(len(row) != len(self.board) for row in self.board):
            raise ValueError("Board must be square.")
        if self.current_player == 0:
            raise ValueError("Current player must be 1 or -1.")
        return self


class MoveResponse(BaseModel):
    action: int | None


def create_app() -> FastAPI:
    app = FastAPI(title="Connect6", docs_url=None, redoc_url=None, openapi_url=None)
    static = Path(__file__).parent / "static"

    @app.post("/api/move/random", response_model=MoveResponse)
    async def move(request: MoveRequest):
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
