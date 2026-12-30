"""OC4 uses completed rollout rounds, never wall time, as its cycle clock."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MetaSchedule:
    warmup_rounds: int
    joint_rounds: int
    archive_rounds: int
    fixed_option_steps: int = 0

    def __post_init__(self):
        for key in ("warmup_rounds", "joint_rounds", "archive_rounds"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.fixed_option_steps) is not int or self.fixed_option_steps < 0:
            raise ValueError("fixed_option_steps must be a nonnegative integer")

    @property
    def rounds(self):
        return self.warmup_rounds + self.joint_rounds

    def warmup(self, completed):
        return completed % self.rounds < self.warmup_rounds

    def reset_due(self, completed):
        return completed > 0 and completed % self.rounds == 0

    def archive_due(self, completed, frozen):
        return completed % self.archive_rounds == 0 or (
            not frozen and completed % self.rounds in (0, self.warmup_rounds)
        )
