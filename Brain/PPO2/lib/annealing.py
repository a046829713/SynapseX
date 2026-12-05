import numpy as np


class ScalarAnnealer:
    """
    Stateless curriculum annealing scheduler for a single non-negative scalar parameter.
    Supports linear and cosine interpolation with optional delayed warm-up.
    """

    VALID_SCHEDULES = ("linear", "cosine")

    def __init__(
        self,
        start_value: float,
        target_value: float,
        start_iter: int,
        end_iter: int,
        schedule: str = "cosine",
        name: str = "scalar",
    ):
        self.name = str(name)
        self.start_value = float(start_value)
        self.target_value = float(target_value)
        self.start_iter = int(start_iter)
        self.end_iter = int(end_iter)
        self.schedule = str(schedule).lower()

        assert self.end_iter >= self.start_iter, (
            f"[{self.name}] end_iter ({self.end_iter}) must be >= "
            f"start_iter ({self.start_iter})"
        )
        assert np.isfinite(self.start_value) and self.start_value >= 0.0, (
            f"[{self.name}] start_value must be finite and >= 0.0, got {start_value}"
        )
        assert np.isfinite(self.target_value) and self.target_value >= 0.0, (
            f"[{self.name}] target_value must be finite and >= 0.0, got {target_value}"
        )
        assert self.schedule in self.VALID_SCHEDULES, (
            f"[{self.name}] Unsupported schedule '{self.schedule}'; "
            f"expected one of {self.VALID_SCHEDULES}"
        )

    def compute(self, iteration: int) -> float:
        """
        Pure stateless computation of the annealed scalar value at the given iteration.
        """
        if iteration <= self.start_iter:
            prog = 0.0
        elif iteration >= self.end_iter:
            prog = 1.0
        else:
            span = max(1, self.end_iter - self.start_iter)
            if self.schedule == "linear":
                prog = (iteration - self.start_iter) / span
            else:  # cosine
                prog = 0.5 * (
                    1.0 - np.cos(np.pi * (iteration - self.start_iter) / span)
                )

        return float(self.start_value + (self.target_value - self.start_value) * prog)

    def __call__(self, iteration: int) -> float:
        return self.compute(iteration)

    def __repr__(self) -> str:
        return (
            f"ScalarAnnealer(name={self.name!r}, "
            f"start_value={self.start_value}, target_value={self.target_value}, "
            f"start_iter={self.start_iter}, end_iter={self.end_iter}, "
            f"schedule={self.schedule!r})"
        )
