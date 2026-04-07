import random
from .models import Observation
from .data import EMAILS, REPLIES
from .graders import *

class EmailEnv:

    def __init__(self):
        self.step_count = 0
        self.max_steps = 3
        self.emails = []
        self.goal = ""

    def reset(self):
        self.step_count = 0
        self.emails = random.sample(EMAILS, 3)

        self.goal = random.choice([
            "Classify emails into spam, important, or normal",
            "Prioritize emails into high or low priority",
            "Generate appropriate reply to important email"
        ])

        return Observation(
            emails=[e["text"] for e in self.emails],
            step=0,
            goal=self.goal
        )

    def step(self, action):
        reward = 0.0

        if "classify" in self.goal.lower():
            truths = [e["label"] for e in self.emails]
            preds = action.content.split(",")

            base_score = grade_classification(preds, truths)
            reward = base_score

        elif "prioritize" in self.goal.lower():
            truths = ["high" if e["label"] == "important" else "low" for e in self.emails]
            preds = action.content.split(",")

            reward = grade_prioritization(preds, truths)

        elif "reply" in self.goal.lower():
            email = next((e for e in self.emails if e["label"] == "important"), None)

            if email:
                expected = REPLIES.get(email["text"], "")
                reward = grade_reply(action.content, expected)
            else:
                reward = 0.2  # small reward if no important email

        # Penalty for bad format
        if len(action.content) < 3:
            reward -= 0.2

        self.step_count += 1
        done = self.step_count >= self.max_steps

        return (
            Observation(
                emails=[e["text"] for e in self.emails],
                step=self.step_count,
                goal=self.goal
            ),
            max(0.0, min(1.0, reward)),
            done,
            {}
        )

    def state(self):
        return {
            "emails": self.emails,
            "goal": self.goal
        }