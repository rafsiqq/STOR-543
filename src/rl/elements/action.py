# builtin
from abc import ABC

# external
from pydantic import BaseModel

# internal


class Action(ABC, BaseModel):
    pass