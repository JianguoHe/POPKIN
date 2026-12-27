"""Track outcomes shared by individual runs and population workers."""

from dataclasses import dataclass
from time import perf_counter

from popkin.tracks import evolution_reached_endpoint


@dataclass(slots=True)
class TrackResult:
    index: int
    matches: tuple[str, ...] = ()
    output_rows: tuple[int, ...] = ()
    evolution_seconds: float = 0.
    orbit_seconds: float = 0.
    failure: dict | None = None

    def fail_initialization(self, end_time_myr, error):
        """Report a rejected initial model without pretending a row was saved."""
        self.failure = dict(stage="evolution", reason=f"{type(error).__name__}: {error}",
                            end_time_myr=end_time_myr, time_myr=0., steps=0, last_saved_time_myr=None)
        return self

    def fail(self, track, stage, reason):
        if isinstance(reason, Exception):
            reason = f"{type(reason).__name__}: {reason}"
        # In a truncated track the internal clock can be one step ahead of
        # the final saved state. The unsliced array can contain unused slots.
        saved = min(track.step, len(track.data)) if stage in ("step_limit", "evolution") else len(track.data)
        self.failure = dict(stage=stage, reason=reason, end_time_myr=track.max_evolution_time_myr,
                            time_myr=track.time / 1e6, steps=track.step,
                            last_saved_time_myr=track.data["time"][saved - 1] if saved else None)
        return self

    def evolve(self, track, *, propagate=False):
        start = perf_counter()
        try:
            track.evolve()
        except Exception as exc:
            self.fail(track, "step_limit" if track.step >= track.max_evolution_steps else "evolution", exc)
            if propagate and self.failure["stage"] != "step_limit":
                raise
        else:
            if not evolution_reached_endpoint(track):
                if track.step >= track.max_evolution_steps:
                    self.fail(track, "step_limit", "max_evolution_steps reached before saving the endpoint")
                else:
                    self.fail(track, "evolution", "Missing requested endpoint")
        finally:
            self.evolution_seconds = perf_counter() - start


def evolve_one(create_track, config, report):
    """Retain individual partial tracks for diagnosis and propagate exceptions."""
    result = TrackResult(config.index)

    def inputs(index):
        values = dict(Z_birth=config.metallicity, Z=config.metallicity)
        if config.program == "sse":
            return dict(**values, mass=config.mass)
        return dict(**values, m1=config.m1, m2=config.m2, period_days=config.period,
                    sep_rsun=config.sep, ecc=config.ecc)

    try:
        track = create_track()
    except (ValueError, ArithmeticError) as exc:
        report.record(result.fail_initialization(config.max_evolution_time, exc), inputs)
        raise
    try:
        result.evolve(track, propagate=True)
    finally:
        report.record(result, inputs)
    return track
