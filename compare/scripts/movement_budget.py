"""The movement-run accounting used by SuperNav's simulator _Session."""
from dataclasses import dataclass


@dataclass
class MovementBudget:
    remaining_runs: int = 20
    last_action: str = None
    budget_exhausted: bool = False

    def allows_action(self, action):
        if self.remaining_runs == 0 and action != self.last_action:
            self.budget_exhausted = True
        return not self.budget_exhausted

    def record_action(self, action):
        if self.remaining_runs is not None and action != self.last_action:
            self.remaining_runs -= 1
        self.last_action = str(action)
