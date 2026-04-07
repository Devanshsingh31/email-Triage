from pydantic import BaseModel
from typing import List, Optional

class Observation(BaseModel):
    emails: List[str]
    step: int
    goal: str

class Action(BaseModel):
    action_type: str   # classify / prioritize / reply
    content: str       # model output

class Reward(BaseModel):
    score: float