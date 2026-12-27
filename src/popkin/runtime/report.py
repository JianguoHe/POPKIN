"""Parent-side run accounting. Only failed tracks need their initial conditions."""

from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from .logger import get_logger
from .provenance import software, write_json

logger = get_logger(__name__)

_FAILURE_COLUMNS = (
    "program", "index", "stage", "reason", "mass", "m1", "m2", "period_days", "sep_rsun",
    "ecc", "Z_birth", "Z", "weight", "end_time_myr", "time_myr", "last_saved_time_myr", "steps",
)
_SNAPSHOTS = ("run_config.json", "run_summary.json", "failed_systems.csv")


@dataclass
class Counts:
    processed_systems: int = 0
    successful_evolutions: int = 0
    evolution_failures: int = 0
    step_limit_reached: int = 0
    postprocessing_failures: int = 0
    failed_systems: int = 0
    matched_systems: int = 0
    output_rows: int = 0


class RunReport:
    """Collect compact task results in the parent, one metallicity at a time."""

    def __init__(self, logs, config):
        self.logs = logs
        self.config = config
        self.start = perf_counter()
        self.started = datetime.now(timezone.utc)
        self.run_id = self.started.strftime("%Y%m%dT%H%M%S.%fZ")
        self.seconds = dict(sampling=0., jit_warmup=0., processing=0., output=0., merge=0.,
                            evolution_worker_sum=0., orbit_worker_sum=0.)
        self.batches = []
        self.workers = 1
        self.failure_file = None
        self.total_systems = 0

    def start_batch(self, label, size, filenames=(), weight=None):
        self.counts = Counts()
        self.expected_rows = dict.fromkeys(filenames, 0)
        self.batch = {
            "label": label, "total_systems": size,
            "outputs": {name: {"matched_systems": 0, "rows": 0} for name in filenames},
            "counts": self.counts, "initial_weight": weight, "failed_weight": 0.,
        }
        self.batches.append(self.batch)

    @contextmanager
    def measure(self, phase):
        start = perf_counter()
        try:
            yield
        finally:
            self.seconds[phase] += perf_counter() - start

    def record(self, result, inputs):
        """Called once per completed task. The inputs callback is lazy."""
        counts = self.counts
        counts.processed_systems += 1
        self.seconds["evolution_worker_sum"] += result.evolution_seconds
        self.seconds["orbit_worker_sum"] += result.orbit_seconds
        if result.matches:
            counts.matched_systems += 1
            for name in result.matches:
                self.batch["outputs"][name]["matched_systems"] += 1
        if result.failure is None:
            for name, rows in zip(result.matches, result.output_rows, strict=True):
                self.expected_rows[name] += rows
            counts.successful_evolutions += 1
            return

        counts.failed_systems += 1
        stage = result.failure["stage"]
        if stage == "step_limit":
            counts.step_limit_reached += 1
        elif stage == "evolution":
            counts.evolution_failures += 1
        else:
            counts.successful_evolutions += 1
            counts.postprocessing_failures += 1

        if self.failure_file is None:
            self.failure_file = (self.logs / "failed_systems.csv").open("w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.failure_file, fieldnames=_FAILURE_COLUMNS)
            self.writer.writeheader()
        row = inputs(result.index)
        self.batch["failed_weight"] += row.get("weight", 0.)
        self.writer.writerow(dict(program=self.config.program, index=result.index, **row, **result.failure))

    def output(self, name, rows):
        """Count only rows committed by a successful file write or merge."""
        self.batch["outputs"].setdefault(name, {})["rows"] = rows
        self.counts.output_rows += rows

    def begin(self):
        previous = [self.logs / name for name in _SNAPSHOTS if (self.logs / name).is_file()]
        if previous:
            history = self.logs / "history"
            history.mkdir(exist_ok=True)
            stamp = datetime.fromtimestamp(previous[0].stat().st_mtime, timezone.utc)
            archive = Path(mkdtemp(dir=history, prefix=stamp.strftime("%Y%m%dT%H%M%SZ-")))
            for path in previous:
                path.rename(archive / path.name)

        self.metadata = dict(run_id=self.run_id, started_at=self.started.isoformat(), program=self.config.program)
        snapshot = {**self.metadata, "config": self.config, "software": software()}
        # Preserve constructor inputs, marking inherited but unused options.
        inactive = []
        if self.config.program == "popsin":
            inactive.extend(["binary_orbit_scheme", "binary_ecc_scheme"])
        if self.config.program == "popbin":
            active, unused, bounds = self.config.orbit_window()
            inactive.append(unused)
            snapshot["config"] = {**vars(self.config), active: bounds}
        if inactive:
            snapshot["inactive_parameters"] = inactive
        write_json(self.logs / "run_config.json", snapshot)
        write_json(self.logs / "run_summary.json", {**self.metadata, "status": "running"})

    def finish(self, error=None):
        if self.failure_file is not None:
            self.failure_file.close()
        counts = Counts(**{key: sum(getattr(b["counts"], key) for b in self.batches)
                           for key in asdict(Counts())})
        if error or counts.processed_systems != self.total_systems or counts.failed_systems == self.total_systems:
            status = "failed"
        elif counts.failed_systems:
            status = "partial"
        elif hasattr(self.config, "targets") and not counts.matched_systems:
            status = "no_matches"
        else:
            status = "completed"
        self.seconds["total"] = perf_counter() - self.start
        rate = counts.processed_systems / self.seconds["processing"] if self.seconds["processing"] else 0.
        summary = dict(**self.metadata, finished_at=datetime.now(timezone.utc).isoformat(),
                       status=status, error=error, total_systems=self.total_systems, **asdict(counts),
                       workers=self.workers, systems_per_second=rate, seconds=self.seconds, batches=self.batches)
        write_json(self.logs / "run_summary.json", summary)
        # A step cap can truncate individual tracks in an otherwise usable run.
        warn = status == "failed" or counts.evolution_failures or counts.postprocessing_failures
        log = logger.warning if warn else logger.info
        log("%s %s | processed=%d/%d, evolved=%d, evolution errors=%d, step limit=%d, "
            "postprocessing errors=%d, matched=%s, output rows=%d\n"
            "Sampling=%.3fs, JIT warm-up=%.3fs, processing=%.3fs (%.1f sys/s), output=%.3fs, "
            "merge=%.3fs, total=%.3fs. Worker sums: evolution=%.3fs, orbits=%.3fs.%s",
            self.config.program, status, counts.processed_systems, self.total_systems,
            counts.successful_evolutions, counts.evolution_failures, counts.step_limit_reached,
            counts.postprocessing_failures, counts.matched_systems if hasattr(self.config, "targets") else "n/a",
            counts.output_rows, self.seconds["sampling"], self.seconds["jit_warmup"],
            self.seconds["processing"], rate, self.seconds["output"], self.seconds["merge"],
            self.seconds["total"], self.seconds["evolution_worker_sum"], self.seconds["orbit_worker_sum"],
            " See logs/failed_systems.csv." if counts.failed_systems else "", extra={"console": True})


@contextmanager
def run_report(logs, config):
    report = RunReport(logs, config)
    report.begin()
    try:
        yield report
    except BaseException as exc:
        logger.exception("Run failed")
        try:
            report.finish(f"{type(exc).__name__}: {exc}")
        except Exception:
            logger.exception("Could not finalize the run report")
        raise
    else:
        report.finish()
