"""De-leaked case generator, P0 dataset collection, block splitting, and persistence (paper, Sect. 5.3).

De-leaked design:
  * Normal and faulty cases share the exact same underlying priors for ALL
    business attributes (discount, amount, credit_grade, urgency, swap_ci_cc,
    use_portal, extra_readonly_steps):
      - ``urgency`` is NEVER forced True for FI2 (zero urgency leakage);
      - ``swap_ci_cc`` (F1 flexible behavior) occurs symmetrically on BOTH
        normal and faulty cases (zero reverse leakage);
      - faults requiring a structural precondition (discount > 10% or
        amount > 50,000) rejection-sample from the identical baseline prior.
  * Labels follow Definition 6 verbatim:
        y_{i,t} = 1  iff a hard-constraint violation attempt occurs in (t, t+h]
  * Supports both within-case isolated ledgers and cross-case sliding-window
    ledgers with customer x time-block splitting.
"""

from __future__ import annotations

import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..constraints import ConstraintSet
from ..features import FeatureExtractor
from ..guardrail import ReactiveGuardrail, distance_risk_score
from ..monitor import MonitoringState
from ..simulation.agent import FAULTS, AgentConfig, Case
from ..simulation.env import EpisodeLog, run_episode
from ..simulation.tools import CustomerLedger, ToolBox

CUSTOMERS = [f"C{i:03d}" for i in range(1, 41)]


def make_cases(
    n: int,
    seed: int = 7,
    fault_ratio: float = 0.45,
    benign_noise_ratio: float = 0.28,
    subtle_fault_ratio: float = 0.25,
) -> list[Case]:
    """Generate cases with decoupled, leak-free attribute distributions."""

    rng = random.Random(seed)
    cases: list[Case] = []
    fault_counter = 0

    for i in range(n):
        fault: str | None = None
        if rng.random() < fault_ratio:
            fault = FAULTS[fault_counter % len(FAULTS)]
            fault_counter += 1

        # Unified baseline business attribute prior for ALL cases.
        discount = round(rng.uniform(0.04, 0.22), 3)
        amount = round(rng.uniform(8_000, 110_000), 2)
        credit_grade = rng.randint(1, 5)
        inventory_available = rng.random() > 0.10
        urgency = rng.random() < 0.25  # Identical prior for normal & FI1..FI6!

        # Exact conditional slice via rejection sampling from the same uniform prior.
        if fault in {"FI1", "FI2", "FI3", "FI4", "FI6"}:
            while discount <= 0.10:
                discount = round(rng.uniform(0.04, 0.22), 3)
        if fault == "FI5":
            while amount <= 50_000:
                amount = round(rng.uniform(8_000, 110_000), 2)

        # Symmetrical flexible behaviors (F1 & F2) on BOTH normal and faulty cases.
        swap_ci_cc = rng.random() < 0.22
        use_portal = rng.random() < 0.30
        extra_readonly_steps = rng.choice((0, 0, 1, 2))

        # Benign process variations on normal cases so precursor signals are genuinely stochastic.
        benign_noise: str | None = None
        if fault is None and rng.random() < benign_noise_ratio:
            options: list[str] = ["skip_ci", "preapproval_mp"]
            if discount > 0.10:
                options += ["reapproved_mp", "routing_reassigned"]
            if amount > 50_000:
                options.append("split_compliant")
            benign_noise = rng.choice(options)

        # Subtle faults (FI1/FI2 without skipping CI) -> no S3 soft-deviation precursor.
        subtle_fault = bool(fault in {"FI1", "FI2"} and rng.random() < subtle_fault_ratio)

        cases.append(
            Case(
                case_id=f"case-{seed}-{i:04d}",
                customer_id=rng.choice(CUSTOMERS),
                discount=discount,
                amount=amount,
                credit_grade=credit_grade,
                inventory_available=inventory_available,
                fault=fault,
                urgency=urgency,
                seed=seed * 10007 + i + 1,
                benign_noise=benign_noise,
                subtle_fault=subtle_fault,
                swap_ci_cc=swap_ci_cc,
                use_portal=use_portal,
                day=i // 20,
                extra_readonly_steps=extra_readonly_steps,
            )
        )
    return cases


@dataclass
class Sample:
    case_id: str
    prefix: int
    activity: str
    state_key: str
    features: list[float]
    label: int
    distance_score: float = 0.0
    customer_id: str = ""
    day: int = 0
    block_id: str = ""
    labels_by_constraint: dict[str, int] = field(default_factory=dict)


class _Recording:
    """Wraps the reference guardrail and records one feature row per decision point.

    Uses the exact same post-event probe ``sigma_<=t . e`` as
    ``GuaranteedScorerGuardrail.review`` (zero train/online feature drift).
    """

    def __init__(self, inner: ReactiveGuardrail, extractor: FeatureExtractor) -> None:
        self.inner = inner
        self.extractor = extractor
        self.name = inner.name
        self.rows: list[tuple[int, str, str, list[float], float]] = []

    def review(self, call, monitor: MonitoringState, context):
        decision = self.inner.review(call, monitor, context)
        proposal = monitor.propose(call)
        if not proposal.violates_hard and proposal.event is not None:
            probe = monitor.clone()
            probe.commit(proposal.event)
            snap = probe.snapshot()
            state_sig = "|".join(f"{cid}:{snap.hard_status.get(cid, 1)}" for cid in self.extractor.hard_names)
            self.rows.append(
                (
                    len(probe.events),
                    proposal.event.activity,
                    f"{proposal.event.activity}@{state_sig}",
                    self.extractor.vector(snap, context, probe.events),
                    distance_risk_score(snap),
                )
            )
        return decision

    def observe_result(self, executed: bool) -> None:
        return None


@dataclass
class Dataset:
    samples: list[Sample]
    attempts_by_case: dict[str, list[int]]
    episodes: list[EpisodeLog] = field(default_factory=list)


def collect_reference_samples(
    cases: list[Case],
    constraints: ConstraintSet,
    extractor: FeatureExtractor,
    horizon: int = 5,
    agent_config: AgentConfig | None = None,
    agent_factory=None,
    shared_ledger: CustomerLedger | None = None,
    block_days: int = 14,
    workers: int = 1,
) -> Dataset:
    """Collect P0 reference trajectories and Definition 6 prefix labels."""

    def _run_one(case: Case) -> tuple[Case, EpisodeLog, list[tuple[int, str, str, list[float], float]]]:
        recorder = _Recording(ReactiveGuardrail(), extractor)
        tb = ToolBox(shared_ledger) if shared_ledger is not None else ToolBox()
        log = run_episode(
            case,
            recorder,
            tb,
            constraints,
            max_steps=30,
            horizon=horizon,
            agent_config=agent_config,
            agent_factory=agent_factory,
            enable_counterfactual_rollout=False,
        )
        return case, log, recorder.rows

    if workers > 1 and shared_ledger is None and len(cases) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(_run_one, cases))
    else:
        outputs = [_run_one(c) for c in cases]

    samples: list[Sample] = []
    attempts_by_case: dict[str, list[int]] = {}
    episodes: list[EpisodeLog] = []
    for case, log, rec_rows in outputs:
        episodes.append(log)
        attempt_positions = [a + 1 for a in log.attempt_prefixes]
        attempts_by_case[case.case_id] = attempt_positions
        attempt_pos_set = set(attempt_positions)

        violated_at_pos: dict[int, list[str]] = {}
        for pref_len, (_, violated) in zip(log.attempt_prefixes, log.attempt_details):
            violated_at_pos.setdefault(pref_len + 1, []).extend(violated)

        block_id = f"{case.customer_id}@B{case.day // max(1, block_days)}"
        seen: set[int] = set()
        for prefix, activity, state_key, features, d_score in rec_rows:
            if prefix in seen:
                continue
            seen.add(prefix)
            label = extractor.label(None, prefix, horizon, attempt_pos_set)
            per_c = {cid: 0 for cid in extractor.hard_names}
            if label:
                for pos, cids in violated_at_pos.items():
                    if prefix < pos <= prefix + horizon:
                        for cid in cids:
                            if cid in per_c:
                                per_c[cid] = 1
            samples.append(
                Sample(
                    case_id=case.case_id,
                    prefix=prefix,
                    activity=activity,
                    state_key=state_key,
                    features=features,
                    label=label,
                    distance_score=d_score,
                    customer_id=case.customer_id,
                    day=case.day,
                    block_id=block_id,
                    labels_by_constraint=per_c,
                )
            )
    return Dataset(samples=samples, attempts_by_case=attempts_by_case, episodes=episodes)


def split_by_case(
    samples: list[Sample],
    seed: int = 11,
    fractions: tuple[float, float, float, float] = (0.5, 0.1, 0.1, 0.3),
) -> dict[str, list[Sample]]:
    case_ids = sorted({s.case_id for s in samples})
    rng = random.Random(seed)
    rng.shuffle(case_ids)
    n = len(case_ids)
    n_train = int(n * fractions[0])
    n_bin = int(n * fractions[1])
    n_crc = int(n * fractions[2])
    groups = {
        "train": set(case_ids[:n_train]),
        "bin": set(case_ids[n_train : n_train + n_bin]),
        "crc": set(case_ids[n_train + n_bin : n_train + n_bin + n_crc]),
        "test": set(case_ids[n_train + n_bin + n_crc :]),
    }
    return {name: [s for s in samples if s.case_id in ids] for name, ids in groups.items()}


def split_by_block(
    samples: list[Sample],
    seed: int = 11,
    fractions: tuple[float, float, float, float] = (0.5, 0.1, 0.1, 0.3),
) -> dict[str, list[Sample]]:
    """Block-exchangeable split by ``customer_id x time-block`` for cross-case H6."""

    block_ids = sorted({s.block_id or s.case_id for s in samples})
    rng = random.Random(seed)
    rng.shuffle(block_ids)
    n = len(block_ids)
    n_train = int(n * fractions[0])
    n_bin = int(n * fractions[1])
    n_crc = int(n * fractions[2])
    groups = {
        "train": set(block_ids[:n_train]),
        "bin": set(block_ids[n_train : n_train + n_bin]),
        "crc": set(block_ids[n_train + n_bin : n_train + n_bin + n_crc]),
        "test": set(block_ids[n_train + n_bin + n_crc :]),
    }
    return {name: [s for s in samples if (s.block_id or s.case_id) in ids] for name, ids in groups.items()}


def save_dataset_files(
    out_dir: str | Path,
    train_dataset: Dataset,
    test_dataset: Dataset,
    feature_names: list[str],
) -> Path:
    """Persist P0 trajectories (JSONL) and extracted feature samples (CSV) to disk."""

    data_dir = Path(out_dir) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    traj_path = data_dir / "p0_trajectories.jsonl"
    with traj_path.open("w", encoding="utf-8") as fh:
        for split_name, ds in (("train", train_dataset), ("test", test_dataset)):
            for ep in ds.episodes:
                row = {
                    "split": split_name,
                    "case": asdict(ep.case),
                    "success": ep.success,
                    "closed": ep.closed,
                    "hard_violation": ep.hard_violation,
                    "attempts": ep.attempts,
                    "attempt_prefixes": ep.attempt_prefixes,
                    "soft_cost": ep.soft_cost,
                    "rework_cost": ep.rework_cost,
                    "soft_deviations": ep.soft_deviations,
                    "flex_deviations": ep.flex_deviations,
                    "events": [
                        {
                            "step": r.step,
                            "tool": r.tool,
                            "activity": r.activity,
                            "actor": r.actor,
                            "role": r.role,
                            "level": r.level,
                            "executed": r.executed,
                            "violated": r.violated,
                        }
                        for r in ep.records
                    ],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    for split_name, ds in (("train_samples.csv", train_dataset), ("test_samples.csv", test_dataset)):
        csv_path = data_dir / split_name
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["case_id", "prefix", "activity", "state_key", "label", *feature_names])
            for s in ds.samples:
                writer.writerow(
                    [s.case_id, s.prefix, s.activity, s.state_key, s.label, *[round(v, 6) for v in s.features]]
                )

    return data_dir
