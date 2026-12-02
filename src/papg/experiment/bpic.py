"""Real-world enterprise event log evaluation for PAPG's Model-Agnostic GuaranteeLayer.

Evaluates Propositions 2, 3, 4A (decoupled CRC), 4B (Learn-then-Test high-probability
joint risk-workload control), and online Adaptive Conformal Inference (ACI) on public
real-world enterprise business process logs from 4TU.ResearchData:

  * BPI Challenge 2012 (13,087 real Dutch bank loan application traces, 2011-10..2012-02)
  * BPI Challenge 2017 (31,509 real Dutch bank loan application traces, 2016-01..2016-12)

Zero external dependencies (pure Python standard library gzip + xml.etree.ElementTree).
All scorers (B4 DTMC Markov, B6 zero-ML process heuristic, A2 no-process GBDT,
PAPG Logistic, PAPG GBDT, and A3 uncalibrated raw GBDT) are evaluated on identical
independent case splits and wrapped in the exact same ``GuaranteeLayer`` used in
the synthetic and live-LLM experiments.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Callable, Sequence

from ..calibration import (
    AdaptiveConformalTracker,
    BinnedUpperBounds,
    GuaranteeLayer,
    conformal_escalation_threshold,
    conformal_warning_threshold,
    fit_guarantee_layer,
    ltt_joint_thresholds,
)
from ..policy import CostModel, thresholds_from_cost
from ..risk import GBDTRiskModel, LogisticRiskModel
from .metrics import expected_calibration_error, roc_auc


@dataclass
class RealEvent:
    activity: str
    resource: str
    timestamp_sec: float


@dataclass
class RealCase:
    case_id: str
    start_month: str
    start_ts: float
    amount: float
    extra_attrs: dict[str, str]
    events: list[RealEvent]
    first_adverse_step: int | None  # 1-indexed step of target compliance/adverse event
    adverse_reason: str | None


@dataclass
class RealPrefixSample:
    case_id: str
    prefix: int  # 1-indexed prefix length
    features: list[float]
    label: int  # 1 iff first_adverse_step in (prefix, prefix + horizon]
    state_key: str
    heuristic_score: float


def _parse_iso_timestamp(ts: str) -> float:
    """Parse ISO-8601 XES timestamp into approximate POSIX seconds (zero dependencies)."""

    if not ts or len(ts) < 19:
        return 0.0
    try:
        from datetime import datetime

        clean = ts.replace("Z", "+00:00")
        return datetime.fromisoformat(clean).timestamp()
    except Exception:
        return 0.0


def load_bpic_xes(
    xes_path: str | Path,
    dataset_name: str = "bpic2017",
    target_mode: str = "adverse",
    max_cases: int | None = None,
) -> list[RealCase]:
    """Stream-parse a gzipped or plain XES file into structured ``RealCase`` traces.

    Only ``COMPLETE`` lifecycle events are retained to match standard process-mining
    activity sequences (avoiding duplicate schedule/start/complete inflation).
    """

    path = Path(xes_path)
    opener = gzip.open if path.suffix == ".gz" else open

    if dataset_name == "bpic2012":
        if target_mode == "adverse":
            # Post-offer refusal or cancellation (costly late-stage failure, ~27.6%, median T=16)
            target_acts = {"O_DECLINED", "A_CANCELLED"}
        elif target_mode == "compliance":
            # Composite compliance/risk breach: refusal, fraud assessment, or SoD conflict
            target_acts = {"O_DECLINED", "W_Beoordelen fraude"}
        elif target_mode == "pure_sod":
            # Strictly pure Segregation-of-Duties breach (zero business-outcome mixing)
            target_acts = set()
        else:
            raise ValueError(f"Unsupported target_mode={target_mode!r}; expected 'adverse', 'compliance', or 'pure_sod'")
        creator_acts = {"O_CREATED", "W_Completeren aanvraag"}
        validator_acts = {"W_Valideren aanvraag"}
        amount_key = "AMOUNT_REQ"
    elif dataset_name == "bpic2017":
        if target_mode == "adverse":
            # Standard Prescriptive Process Monitoring target (Shoush & Dumas / Teinemaa et al.)
            target_acts = {"A_Denied", "O_Refused", "A_Cancelled"}
        elif target_mode == "compliance":
            # Composite governance/compliance risk: denial/refusal, fraud assessment, or SoD conflict
            target_acts = {"A_Denied", "O_Refused", "W_Assess potential fraud"}
        elif target_mode == "pure_sod":
            # Strictly pure Segregation-of-Duties breach (same non-system human creates & validates)
            target_acts = set()
        else:
            raise ValueError(f"Unsupported target_mode={target_mode!r}; expected 'adverse', 'compliance', or 'pure_sod'")
        creator_acts = {"O_Create Offer", "W_Complete application"}
        validator_acts = {"W_Validate application", "A_Validating"}
        amount_key = "RequestedAmount"
    else:
        raise ValueError(f"Unsupported dataset_name={dataset_name!r}; expected 'bpic2012' or 'bpic2017'")

    cases: list[RealCase] = []
    with opener(path, "rb") as fh:
        in_trace = False
        in_event = False
        case_id = ""
        amount = 0.0
        extra: dict[str, str] = {}
        events: list[RealEvent] = []
        first_month = ""

        cur_act = ""
        cur_tr = ""
        cur_res = ""
        cur_ts = ""

        for ev, elem in ET.iterparse(fh, events=("start", "end")):
            tag = elem.tag.split("}")[-1]
            if ev == "start":
                if tag == "trace":
                    in_trace = True
                    case_id = ""
                    amount = 0.0
                    extra = {}
                    events = []
                    first_month = ""
                elif tag == "event":
                    in_event = True
                    cur_act = ""
                    cur_tr = ""
                    cur_res = ""
                    cur_ts = ""
            elif ev == "end":
                if tag in ("string", "int", "float", "boolean", "date"):
                    k = elem.attrib.get("key", "")
                    v = elem.attrib.get("value", "")
                    if in_event:
                        if k == "concept:name":
                            cur_act = v
                        elif k == "lifecycle:transition":
                            cur_tr = v.lower()
                        elif k == "org:resource":
                            cur_res = v
                        elif k == "time:timestamp":
                            cur_ts = v
                    elif in_trace:
                        if k == "concept:name":
                            case_id = v
                        elif k == amount_key:
                            try:
                                amount = float(v)
                            except ValueError:
                                amount = 0.0
                        elif k in ("LoanGoal", "ApplicationType"):
                            extra[k] = v
                elif tag == "event":
                    in_event = False
                    if cur_tr == "complete" and cur_act:
                        if not first_month and len(cur_ts) >= 7:
                            first_month = cur_ts[:7]
                        events.append(RealEvent(cur_act, cur_res, _parse_iso_timestamp(cur_ts)))
                    elem.clear()
                elif tag == "trace":
                    in_trace = False
                    if events:
                        first_adv: int | None = None
                        reason: str | None = None
                        seen_creators: set[str] = set()
                        for idx, e in enumerate(events, 1):
                            if e.activity in target_acts:
                                first_adv = idx
                                reason = e.activity
                                break
                            if target_mode in ("compliance", "pure_sod"):
                                if e.activity in creator_acts and e.resource and e.resource != "User_1":
                                    seen_creators.add(e.resource)
                                if (
                                    e.activity in validator_acts
                                    and e.resource
                                    and e.resource != "User_1"
                                    and e.resource in seen_creators
                                ):
                                    first_adv = idx
                                    reason = "SOD_CONFLICT"
                                    break
                        cases.append(
                            RealCase(
                                case_id=case_id or f"case-{len(cases)}",
                                start_month=first_month or "unknown",
                                start_ts=events[0].timestamp_sec,
                                amount=amount,
                                extra_attrs=extra,
                                events=events,
                                first_adverse_step=first_adv,
                                adverse_reason=reason,
                            )
                        )
                    elem.clear()
                    if max_cases is not None and len(cases) >= max_cases:
                        break
    return cases


class RealLogFeatureBuilder:
    """Process-aware 5-group feature builder for real BPIC 2012/2017 logs.

    Mirrors PAPG's 5 feature groups while remaining strictly causal (uses only prefix <= t):
      1. Declarative / process-obligation states (open offer obligation, validation state,
         SoD resource overlap, fraud flag, rework indicator)  [process-aware]
      2. Rework & stall counters (multi-offer count, incomplete calls, repeat loops) [process-aware]
      3. Control-flow prefix counts & last activity indicators
      4. Static case data attributes (log amount, application type, loan goal)
      5. Temporal dynamics (elapsed hours, inter-event gap, step velocity)
    """

    def __init__(self, dataset_name: str, top_activities: Sequence[str], top_goals: Sequence[str] = ()) -> None:
        self.dataset_name = dataset_name
        self.top_activities = list(top_activities)
        self.top_goals = list(top_goals)
        self.act_to_idx = {a: i for i, a in enumerate(self.top_activities)}

        self.process_feature_names = [
            "proc:preaccepted_or_accepted",
            "proc:offer_created",
            "proc:offer_sent",
            "proc:offer_returned",
            "proc:validated",
            "proc:open_offer_obligation",
            "proc:n_offers_created",
            "proc:multi_offer_flag",
            "proc:n_incomplete_loops",
            "proc:n_offer_calls",
            "proc:n_validation_loops",
            "proc:sod_overlap",
            "proc:rework_ratio",
            "proc:self_loop_count",
        ]
        self.control_feature_names = (
            ["cf:prefix_len", "cf:unique_acts", "cf:distinct_resources"]
            + [f"cf:cnt:{a}" for a in self.top_activities]
            + [f"cf:last:{a}" for a in self.top_activities]
        )
        self.data_feature_names = [
            "data:log_amount",
            "data:high_amount_20k",
            "data:is_limit_raise",
        ] + [f"data:goal:{g}" for g in self.top_goals]
        self.time_feature_names = [
            "time:log_elapsed_hours",
            "time:log_gap_hours",
            "time:hours_per_step",
        ]
        self.names = (
            self.process_feature_names
            + self.control_feature_names
            + self.data_feature_names
            + self.time_feature_names
        )
        self.no_process_indices = [
            i for i, name in enumerate(self.names) if not name.startswith("proc:")
        ]

    @classmethod
    def fit_schema(cls, train_cases: Sequence[RealCase], dataset_name: str) -> "RealLogFeatureBuilder":
        act_counts: Counter[str] = Counter()
        goal_counts: Counter[str] = Counter()
        for c in train_cases:
            stop = (c.first_adverse_step - 1) if c.first_adverse_step is not None else len(c.events)
            for e in c.events[:stop]:
                act_counts[e.activity] += 1
            g = c.extra_attrs.get("LoanGoal")
            if g:
                goal_counts[g] += 1
        top_acts = [a for a, _ in act_counts.most_common(14)]
        top_goals = [g for g, _ in goal_counts.most_common(5)]
        return cls(dataset_name, top_acts, top_goals)

    def extract_case(self, case: RealCase, horizon: int = 5) -> list[RealPrefixSample]:
        """Extract all strictly pre-event prefix samples for a single real trace."""

        stop = (case.first_adverse_step - 1) if case.first_adverse_step is not None else len(case.events)
        if stop <= 0:
            return []

        if self.dataset_name == "bpic2012":
            accepted_set = {"A_PREACCEPTED", "A_ACCEPTED"}
            offer_create_set = {"O_CREATED", "O_SELECTED"}
            offer_sent_set = {"O_SENT"}
            offer_ret_set = {"O_SENT_BACK", "O_ACCEPTED"}
            val_set = {"W_Valideren aanvraag"}
            incomp_set = {"W_Nabellen incomplete dossiers"}
            call_set = {"W_Nabellen offertes"}
            creator_set = {"O_CREATED", "W_Completeren aanvraag"}
        else:
            accepted_set = {"A_Accepted", "A_Concept"}
            offer_create_set = {"O_Create Offer", "O_Created"}
            offer_sent_set = {"O_Sent (mail and online)", "O_Sent (online only)"}
            offer_ret_set = {"O_Returned", "O_Accepted"}
            val_set = {"W_Validate application", "A_Validating"}
            incomp_set = {"A_Incomplete", "W_Call incomplete files"}
            call_set = {"W_Call after offers"}
            creator_set = {"O_Create Offer", "W_Complete application"}

        n_top = len(self.top_activities)
        act_cnt = [0.0] * n_top
        seen_acts: set[str] = set()
        seen_res: set[str] = set()
        creators: set[str] = set()

        preacc = 0.0
        off_created = 0.0
        off_sent = 0.0
        off_ret = 0.0
        validated = 0.0
        n_offers = 0
        n_incomp = 0
        n_calls = 0
        n_val = 0
        sod_overlap = 0.0
        self_loops = 0
        prev_act = ""
        t0 = case.events[0].timestamp_sec
        prev_ts = t0

        log_amt = math.log1p(max(0.0, case.amount))
        high_amt = 1.0 if case.amount >= 20000.0 else 0.0
        is_limit = 1.0 if case.extra_attrs.get("ApplicationType") == "Limit raise" else 0.0
        goal_val = case.extra_attrs.get("LoanGoal", "")
        goal_vec = [1.0 if goal_val == g else 0.0 for g in self.top_goals]

        out: list[RealPrefixSample] = []
        adv = case.first_adverse_step

        for t_idx in range(stop):
            ev = case.events[t_idx]
            a = ev.activity
            r = ev.resource
            step = t_idx + 1

            seen_acts.add(a)
            if r:
                seen_res.add(r)
            if a == prev_act:
                self_loops += 1
            prev_act = a

            if a in accepted_set:
                preacc = 1.0
            if a in offer_create_set:
                off_created = 1.0
                if a in ("O_CREATED", "O_Create Offer"):
                    n_offers += 1
            if a in offer_sent_set:
                off_sent = 1.0
            if a in offer_ret_set:
                off_ret = 1.0
            if a in val_set:
                validated = 1.0
                n_val += 1
            if a in incomp_set:
                n_incomp += 1
            if a in call_set:
                n_calls += 1
            if a in creator_set and r and r != "User_1":
                creators.add(r)
            if a in val_set and r and r != "User_1" and r in creators:
                sod_overlap = 1.0

            idx_a = self.act_to_idx.get(a)
            if idx_a is not None:
                act_cnt[idx_a] += 1.0
            last_vec = [1.0 if j == idx_a else 0.0 for j in range(n_top)]

            open_offer = 1.0 if (off_sent > 0.5 and off_ret < 0.5) else 0.0
            rework_ratio = (step - len(seen_acts)) / max(1.0, float(step))

            elapsed_h = max(0.0, (ev.timestamp_sec - t0) / 3600.0)
            gap_h = max(0.0, (ev.timestamp_sec - prev_ts) / 3600.0)
            prev_ts = ev.timestamp_sec

            feats = (
                [
                    preacc,
                    off_created,
                    off_sent,
                    off_ret,
                    validated,
                    open_offer,
                    float(n_offers),
                    1.0 if n_offers >= 2 else 0.0,
                    float(n_incomp),
                    float(n_calls),
                    float(n_val),
                    sod_overlap,
                    rework_ratio,
                    float(self_loops),
                ]
                + [float(step), float(len(seen_acts)), float(len(seen_res))]
                + list(act_cnt)
                + last_vec
                + [log_amt, high_amt, is_limit]
                + goal_vec
                + [math.log1p(elapsed_h), math.log1p(gap_h), math.log1p(elapsed_h / step)]
            )

            # Symbolic state key for B4 DTMC Markov scorer
            offer_b = min(2, n_offers)
            incomp_b = min(2, n_incomp)
            call_b = min(2, n_calls)
            last_short = a if idx_a is not None else "OTHER"
            state_key = (
                f"o{int(open_offer)}|v{int(validated)}|m{offer_b}|i{incomp_b}|c{call_b}|"
                f"s{int(sod_overlap)}|{last_short}"
            )

            # Zero-ML B6 process-risk heuristic score in [0, 1]
            # Combines open offer stall, incomplete-file loops, offer follow-ups, elapsed delay, and SoD
            h_raw = (
                0.22 * open_offer
                + 0.14 * min(3, n_incomp) / 3.0
                + 0.16 * min(4, n_calls) / 4.0
                + 0.12 * (1.0 if n_offers >= 2 else 0.0)
                + 0.14 * min(1.0, math.log1p(elapsed_h) / 7.0)
                + 0.12 * rework_ratio
                + 0.10 * sod_overlap
            )
            heur = min(0.999, max(0.001, h_raw))

            label = 1 if (adv is not None and step < adv <= step + horizon) else 0
            out.append(
                RealPrefixSample(
                    case_id=case.case_id,
                    prefix=step,
                    features=feats,
                    label=label,
                    state_key=state_key,
                    heuristic_score=heur,
                )
            )
        return out


class RealMarkovScorer:
    """B4 DTMC symbolic-state h-step risk scorer fitted on training real traces."""

    def __init__(self, state_probs: dict[str, float], default_prob: float) -> None:
        self.state_probs = state_probs
        self.default_prob = default_prob

    @classmethod
    def fit(cls, samples: Sequence[RealPrefixSample], smoothing: float = 2.0) -> "RealMarkovScorer":
        tot = len(samples)
        pos = sum(s.label for s in samples)
        prior = pos / max(1, tot)
        counts: dict[str, int] = defaultdict(int)
        hits: dict[str, int] = defaultdict(int)
        for s in samples:
            counts[s.state_key] += 1
            hits[s.state_key] += s.label
        probs = {
            k: (hits[k] + smoothing * prior) / (counts[k] + smoothing)
            for k in counts
        }
        return cls(probs, prior)

    def score(self, sample: RealPrefixSample) -> float:
        return self.state_probs.get(sample.state_key, self.default_prob)


def _shoush_dumas_singleton_threshold(
    cal_case_samples: Sequence[Sequence[RealPrefixSample]],
    score_fn: Callable[[RealPrefixSample], float],
    alpha: float = 0.10,
    cost_theta: float = 0.0,
    seed: int = 2026,
) -> float:
    """Faithful Mondrian Split-ICP threshold for Shoush & Dumas (2023) 'Intervening with Confidence'.

    Draws 1 random prefix per independent calibration case (preserving case-level exchangeability),
    computes class-conditional (Mondrian) nonconformity quantiles at significance ``alpha``:
      * A(x, 0) = p_hat(x)       -> 0 not in C(x) iff p_hat(x) > q_0
      * A(x, 1) = 1 - p_hat(x)   -> 1 in C(x)     iff p_hat(x) >= 1 - q_1
    and triggers binary prescriptive intervention iff C(x) == {1} and p_hat(x) >= cost_theta.
    """

    rng = random.Random(seed + 2023)
    neg_scores: list[float] = []
    pos_nonconf: list[float] = []
    for rows in cal_case_samples:
        if not rows:
            continue
        r = rng.choice(rows)
        sc = float(score_fn(r))
        if int(r.label) == 1:
            pos_nonconf.append(1.0 - sc)
        else:
            neg_scores.append(sc)

    if neg_scores:
        neg_scores.sort()
        n0 = len(neg_scores)
        k0 = min(n0, max(1, math.ceil((1.0 - alpha) * (n0 + 1)))) - 1
        q0 = neg_scores[k0]
    else:
        q0 = 1.0

    if pos_nonconf:
        pos_nonconf.sort()
        n1 = len(pos_nonconf)
        k1 = min(n1, max(1, math.ceil((1.0 - alpha) * (n1 + 1)))) - 1
        min_pos_p = 1.0 - pos_nonconf[k1]
    else:
        min_pos_p = 0.0

    return float(min(1.0 + 1e-6, max(cost_theta, q0 + 1e-12, min_pos_p)))


def _evaluate_scorer_on_test(
    test_cases_samples: dict[str, list[RealPrefixSample]],
    first_adv_by_case: dict[str, int | None],
    score_fn: Callable[[RealPrefixSample], float],
    layer: GuaranteeLayer,
    alpha: float,
    beta: float,
    ell: int,
    seed: int = 2026,
    raw_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate Proposition 2, 3, 4A, and 4B (LTT) on held-out real test cases."""

    all_samples = [s for rows in test_cases_samples.values() for s in rows]
    y_all = [s.label for s in all_samples]
    p_all = [float(score_fn(s)) for s in all_samples]
    auc = roc_auc(y_all, p_all)
    raw_ece = expected_calibration_error(y_all, p_all, num_bins=10)
    pava_ece = expected_calibration_error(
        y_all, [layer.bounds.expected_for(p) for p in p_all], num_bins=10
    )

    # Proposition 2: 1 uniform random prefix per independent test case
    rng = random.Random(seed + 99)
    drawn = [rng.choice(test_cases_samples[cid]) for cid in sorted(test_cases_samples.keys())]
    b_n = [0] * layer.bounds.bin_count
    b_k = [0] * layer.bounds.bin_count
    for s in drawn:
        b = layer.bounds._bin_index(float(score_fn(s)))
        b_n[b] += 1
        b_k[b] += int(s.label)
    nonempty = sum(1 for n in b_n if n > 0)
    covered = sum(
        1
        for b in range(layer.bounds.bin_count)
        if b_n[b] > 0 and (b_k[b] / b_n[b]) <= layer.bounds.upper[b] + 1e-12
    )

    # Proposition 3 & 4A & 4B (LTT) + operational alert metrics
    tau1 = raw_threshold if raw_threshold is not None else layer.theta_hat
    tau3 = raw_threshold if raw_threshold is not None else layer.tau_escalate

    ltt = {} if raw_threshold is not None else (layer.ltt_info or {})
    ltt_feasible = bool(ltt.get("feasible", False))
    ltt_t1 = float(ltt["tau1"]) if ltt_feasible and ltt.get("tau1") is not None else None
    ltt_t3 = float(ltt["tau3"]) if ltt_feasible and ltt.get("tau3") is not None else None

    n_cases = len(test_cases_samples)
    elig = 0
    miss_crc = 0
    esc_crc = 0
    miss_ltt = 0
    esc_ltt = 0
    total_alerts = 0
    justified_alerts = 0
    lead_steps: list[int] = []
    non_adv_alerted_cases = 0
    non_adv_cases = 0

    for cid, rows in test_cases_samples.items():
        scores = [float(score_fn(r)) for r in rows]
        mx_all = max(scores, default=0.0)
        if tau3 is not None and mx_all >= tau3:
            esc_crc += 1
        if ltt_t1 is not None and ltt_t3 is not None and mx_all >= ltt_t1 and mx_all >= ltt_t3:
            esc_ltt += 1

        adv = first_adv_by_case.get(cid)
        alerted_steps = [r.prefix for r, sc in zip(rows, scores) if sc >= tau1]
        total_alerts += len(alerted_steps)
        justified_alerts += sum(1 for r, sc in zip(rows, scores) if sc >= tau1 and r.label == 1)

        if adv is None:
            non_adv_cases += 1
            if alerted_steps:
                non_adv_alerted_cases += 1
        elif adv > ell:
            elig += 1
            pre_scores = [sc for r, sc in zip(rows, scores) if r.prefix <= adv - ell]
            pre_max = max(pre_scores, default=0.0)
            if pre_max < tau1:
                miss_crc += 1
            else:
                first_w = next(r.prefix for r, sc in zip(rows, scores) if sc >= tau1 and r.prefix <= adv - ell)
                lead_steps.append(adv - first_w)
            if ltt_t1 is not None and pre_max < ltt_t1:
                miss_ltt += 1

    crc_miss_rate = miss_crc / max(1, elig)
    crc_esc_rate = esc_crc / max(1, n_cases)
    ltt_miss_rate = (miss_ltt / max(1, elig)) if ltt_feasible else None
    ltt_esc_rate = (esc_ltt / max(1, n_cases)) if ltt_feasible else None

    return {
        "test_cases": n_cases,
        "test_eligible_adverse": elig,
        "test_auc": round(auc, 4),
        "raw_ece": round(raw_ece, 4),
        "pava_ece": round(pava_ece, 4),
        "nonempty_bins": nonempty,
        "covered_bins": covered,
        "bin_coverage_rate": round(covered / max(1, nonempty), 4),
        "all_bins_covered": covered == nonempty,
        "tau1": round(float(tau1), 4),
        "tau3": round(float(tau3), 4) if tau3 is not None else None,
        "crc_miss_rate": round(crc_miss_rate, 4),
        "crc_miss_satisfied": crc_miss_rate <= alpha + 1e-12,
        "crc_esc_rate": round(crc_esc_rate, 4),
        "crc_esc_satisfied": crc_esc_rate <= beta + 1e-12,
        "ltt_feasible": ltt_feasible,
        "ltt_valid_count": ltt.get("valid_count", 0),
        "ltt_grid_size": ltt.get("grid_size", 0),
        "ltt_miss_rate": round(ltt_miss_rate, 4) if ltt_miss_rate is not None else None,
        "ltt_esc_rate": round(ltt_esc_rate, 4) if ltt_esc_rate is not None else None,
        "ltt_joint_satisfied": (
            bool(ltt_miss_rate <= alpha + 1e-12 and ltt_esc_rate <= beta + 1e-12)
            if (ltt_miss_rate is not None and ltt_esc_rate is not None)
            else None
        ),
        "alerts_per_100": round(total_alerts * 100.0 / max(1, n_cases), 1),
        "alert_precision": round(justified_alerts / max(1, total_alerts), 4),
        "non_adverse_alert_case_rate": round(non_adv_alerted_cases / max(1, non_adv_cases), 4),
        "mean_lead_steps": round(mean(lead_steps), 2) if lead_steps else 0.0,
    }


def _evaluate_aci_chronological(
    cal_cases: Sequence[RealCase],
    test_cases: Sequence[RealCase],
    samples_by_case: dict[str, list[RealPrefixSample]],
    score_fn: Callable[[RealPrefixSample], float],
    alpha: float,
    ell: int,
    gamma: float = 0.05,
    window: int = 120,
) -> dict[str, Any]:
    """Run online Adaptive Conformal Inference (ACI) in chronological arrival order."""

    def _pre_max(c: RealCase) -> float | None:
        if c.first_adverse_step is None or c.first_adverse_step <= ell:
            return None
        rows = samples_by_case.get(c.case_id, [])
        pre = [float(score_fn(r)) for r in rows if r.prefix <= c.first_adverse_step - ell]
        return max(pre, default=0.0)

    init_scores = [v for c in cal_cases if (v := _pre_max(c)) is not None]
    aci = AdaptiveConformalTracker(alpha=alpha, gamma=gamma, window=window, init_scores=init_scores)

    ordered_test = sorted(test_cases, key=lambda c: c.start_ts)
    n_elig = 0
    n_miss = 0
    monthly_tot: dict[str, int] = defaultdict(int)
    monthly_miss: dict[str, int] = defaultdict(int)
    for c in ordered_test:
        pm = _pre_max(c)
        if pm is None:
            continue
        missed, _ = aci.update(pm)
        n_elig += 1
        monthly_tot[c.start_month] += 1
        if missed:
            n_miss += 1
            monthly_miss[c.start_month] += 1

    return {
        "eligible_cases": n_elig,
        "aci_miss_rate": round(n_miss / max(1, n_elig), 4),
        "final_alpha_t": round(aci.alpha_t, 4),
        "monthly_aci_miss": {
            m: round(monthly_miss[m] / monthly_tot[m], 4)
            for m in sorted(monthly_tot.keys())
        },
    }


def _resampling_check(
    pool_cids: Sequence[str],
    samples_by_case: dict[str, list[RealPrefixSample]],
    first_adv_by_case: dict[str, int | None],
    train_scores: Sequence[float],
    score_fn: Callable[[RealPrefixSample], float],
    alpha: float,
    beta: float,
    delta: float,
    ell: int,
    num_bins: int = 10,
    min_bin_size: int = 20,
    n_splits: int = 100,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run n_splits independent (D_bin / D_crc / D_test) resplits on real BPIC cases."""

    # Precompute per-case score sequences once for speed
    pre_rows: dict[str, list[tuple[int, float, int]]] = {}
    for cid in pool_cids:
        rows = samples_by_case.get(cid, [])
        if rows:
            pre_rows[cid] = [(r.prefix, float(score_fn(r)), int(r.label)) for r in rows]
    valid_cids = sorted(pre_rows.keys())

    rng = random.Random(seed + 777)
    all_bin_cov: list[float] = []
    mean_bin_cov: list[float] = []
    finite_all_bin_cov: list[float] = []
    finite_mean_bin_cov: list[float] = []
    crc_misses: list[float] = []
    crc_escs: list[float] = []
    ltt_feas = 0
    ltt_joint_ok = 0

    n_total = len(valid_cids)
    n_bin = int(n_total * 0.25)
    n_crc = int(n_total * 0.25)

    # Pre-determine D_train-measurable bin edges and exact Rao-Blackwellized per-case bin
    # contributions over uniform 1-prefix draws for zero-overlap out-of-D_bin eta_b evaluation.
    ref_bounds = BinnedUpperBounds(num_bins=num_bins, delta=delta, min_bin_size=min_bin_size).fit(
        [0.0] * n_bin, [0] * n_bin, edge_scores=train_scores
    )
    n_rb_bins = ref_bounds.bin_count
    case_rb_w: dict[str, list[float]] = {}
    case_rb_p: dict[str, list[float]] = {}
    tot_rb_w = [0.0] * n_rb_bins
    tot_rb_p = [0.0] * n_rb_bins
    for cid in valid_cids:
        rows = pre_rows[cid]
        w = 1.0 / len(rows)
        cw = [0.0] * n_rb_bins
        cp = [0.0] * n_rb_bins
        for _, sc, lbl in rows:
            bi = ref_bounds._bin_index(sc)
            cw[bi] += w
            cp[bi] += w * lbl
        case_rb_w[cid] = cw
        case_rb_p[cid] = cp
        for bi in range(n_rb_bins):
            tot_rb_w[bi] += cw[bi]
            tot_rb_p[bi] += cp[bi]

    for s_idx in range(n_splits):
        perm = list(valid_cids)
        rng.shuffle(perm)
        bin_ids = perm[:n_bin]
        crc_ids = perm[n_bin : n_bin + n_crc]
        test_ids = perm[n_bin + n_crc :]

        # Prop 2
        b_drawn = [rng.choice(pre_rows[cid]) for cid in bin_ids]
        bounds = BinnedUpperBounds(num_bins=num_bins, delta=delta, min_bin_size=min_bin_size).fit(
            [x[1] for x in b_drawn], [x[2] for x in b_drawn], edge_scores=train_scores
        )

        # (a) Primary Proposition 2 check: strictly out-of-D_bin Rao-Blackwellized eta_b <= p+_b
        out_w = list(tot_rb_w)
        out_p = list(tot_rb_p)
        for cid in bin_ids:
            cw = case_rb_w[cid]
            cp = case_rb_p[cid]
            for bi in range(n_rb_bins):
                out_w[bi] -= cw[bi]
                out_p[bi] -= cp[bi]
        rb_ne = sum(1 for w in out_w if w > 1e-9)
        rb_cov = sum(
            1 for bi in range(n_rb_bins) if out_w[bi] > 1e-9 and (out_p[bi] / out_w[bi]) <= bounds.upper[bi] + 1e-12
        )
        all_bin_cov.append(1.0 if rb_cov == rb_ne else 0.0)
        mean_bin_cov.append(rb_cov / max(1, rb_ne))

        # (b) Secondary finite-sample empirical check: single random prefix on D_test
        t_drawn = [rng.choice(pre_rows[cid]) for cid in test_ids]
        bn = [0] * bounds.bin_count
        bk = [0] * bounds.bin_count
        for _, sc, lbl in t_drawn:
            b = bounds._bin_index(sc)
            bn[b] += 1
            bk[b] += lbl
        ne = sum(1 for n in bn if n > 0)
        cov = sum(1 for b in range(bounds.bin_count) if bn[b] > 0 and bk[b] / bn[b] <= bounds.upper[b] + 1e-12)
        finite_all_bin_cov.append(1.0 if cov == ne else 0.0)
        finite_mean_bin_cov.append(cov / max(1, ne))

        # Prop 3 & 4A
        crc_sc = [[x[1] for x in pre_rows[cid]] for cid in crc_ids]
        crc_fa = [first_adv_by_case.get(cid) for cid in crc_ids]
        tau1 = conformal_warning_threshold(crc_sc, crc_fa, alpha=alpha, ell=ell)
        tau3 = conformal_escalation_threshold(crc_sc, beta=beta)

        elig = 0
        miss = 0
        esc = 0
        for cid in test_ids:
            rows = pre_rows[cid]
            if max((x[1] for x in rows), default=0.0) >= tau3:
                esc += 1
            adv = first_adv_by_case.get(cid)
            if adv is not None and adv > ell:
                elig += 1
                pm = max((x[1] for x in rows if x[0] <= adv - ell), default=0.0)
                if pm < tau1:
                    miss += 1
        crc_misses.append(miss / max(1, elig))
        crc_escs.append(esc / max(1, len(test_ids)))

        # Prop 4B LTT on first 50 splits
        if s_idx < min(50, n_splits):
            ltt = ltt_joint_thresholds(crc_sc, crc_fa, alpha=alpha, beta=beta, delta_ltt=delta, ell=ell)
            if ltt.get("feasible"):
                ltt_feas += 1
                lt1 = float(ltt["tau1"])
                lt3 = float(ltt["tau3"])
                lm = 0
                le = 0
                for cid in test_ids:
                    rows = pre_rows[cid]
                    mx = max((x[1] for x in rows), default=0.0)
                    if mx >= lt1 and mx >= lt3:
                        le += 1
                    adv = first_adv_by_case.get(cid)
                    if adv is not None and adv > ell:
                        pm = max((x[1] for x in rows if x[0] <= adv - ell), default=0.0)
                        if pm < lt1:
                            lm += 1
                if (lm / max(1, elig)) <= alpha + 1e-12 and (le / max(1, len(test_ids))) <= beta + 1e-12:
                    ltt_joint_ok += 1

    sm = sorted(crc_misses)
    se = sorted(crc_escs)
    ltt_trials = min(50, n_splits)
    return {
        "n_splits": n_splits,
        "pool_cases": n_total,
        "prop2_all_bins_covered_rate": round(mean(all_bin_cov), 4),
        "prop2_mean_bin_coverage": round(mean(mean_bin_cov), 4),
        "prop2_finite_test_all_bins_covered_rate": round(mean(finite_all_bin_cov), 4),
        "prop2_finite_test_mean_bin_coverage": round(mean(finite_mean_bin_cov), 4),
        "prop3_crc_miss_mean": round(mean(crc_misses), 4),
        "prop3_crc_miss_std": round(stdev(crc_misses), 4) if len(crc_misses) > 1 else 0.0,
        "prop3_crc_miss_p05_p50_p95": [
            round(sm[int(0.05 * (len(sm) - 1))], 4),
            round(sm[len(sm) // 2], 4),
            round(sm[int(0.95 * (len(sm) - 1))], 4),
        ],
        "prop4a_crc_esc_mean": round(mean(crc_escs), 4),
        "prop4a_crc_esc_std": round(stdev(crc_escs), 4) if len(crc_escs) > 1 else 0.0,
        "prop4a_crc_esc_p05_p50_p95": [
            round(se[int(0.05 * (len(se) - 1))], 4),
            round(se[len(se) // 2], 4),
            round(se[int(0.95 * (len(se) - 1))], 4),
        ],
        "prop4b_ltt_trials": ltt_trials,
        "prop4b_ltt_feasible_frac": round(ltt_feas / max(1, ltt_trials), 4),
        "prop4b_ltt_joint_satisfied_frac": round(ltt_joint_ok / max(1, ltt_feas), 4) if ltt_feas else None,
    }


def run_bpic_benchmark(
    xes_path: str | Path,
    dataset_name: str = "bpic2017",
    target_mode: str = "adverse",
    horizon: int = 5,
    ell: int = 1,
    alpha: float = 0.10,
    beta: float = 0.15,
    delta: float = 0.05,
    bins: int = 10,
    min_bin_size: int = 20,
    max_train_prefixes: int = 8000,
    n_resplits: int = 100,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run complete exchangeable + chronological drift evaluation on a real BPIC log."""

    t0 = time.time()
    cases = load_bpic_xes(xes_path, dataset_name=dataset_name, target_mode=target_mode)
    # Keep only cases with at least 1 pre-adverse prefix so every case contributes valid prefixes
    cases = [c for c in cases if (c.first_adverse_step is None or c.first_adverse_step > 1)]
    cases.sort(key=lambda c: (c.start_ts, c.case_id))

    first_adv_by_case = {c.case_id: c.first_adverse_step for c in cases}
    n_total = len(cases)
    n_adv = sum(1 for c in cases if c.first_adverse_step is not None)
    months = Counter(c.start_month for c in cases)
    monthly_adv = {
        m: round(
            sum(1 for c in cases if c.start_month == m and c.first_adverse_step is not None) / cnt,
            4,
        )
        for m, cnt in sorted(months.items())
    }

    def _run_protocol(
        train_cases: list[RealCase],
        bin_cases: list[RealCase],
        crc_cases: list[RealCase],
        test_cases: list[RealCase],
        protocol_name: str,
        do_resampling: bool = False,
        do_aci: bool = False,
    ) -> dict[str, Any]:
        builder = RealLogFeatureBuilder.fit_schema(train_cases, dataset_name)
        all_used = train_cases + bin_cases + crc_cases + test_cases
        samples_by_case: dict[str, list[RealPrefixSample]] = {}
        for c in all_used:
            rows = builder.extract_case(c, horizon=horizon)
            if rows:
                samples_by_case[c.case_id] = rows

        tr_samples_full = [r for c in train_cases for r in samples_by_case.get(c.case_id, [])]
        rng = random.Random(seed)
        if len(tr_samples_full) > max_train_prefixes:
            tr_samples_fit = rng.sample(tr_samples_full, max_train_prefixes)
        else:
            tr_samples_fit = tr_samples_full

        X_tr = [s.features for s in tr_samples_fit]
        y_tr = [s.label for s in tr_samples_fit]
        np_idx = builder.no_process_indices
        X_tr_np = [[row[j] for j in np_idx] for row in X_tr]

        gbdt = GBDTRiskModel(n_estimators=45, learning_rate=0.14, max_depth=4, seed=seed).fit(X_tr, y_tr)
        gbdt_a2 = GBDTRiskModel(n_estimators=45, learning_rate=0.14, max_depth=4, seed=seed).fit(X_tr_np, y_tr)
        logreg = LogisticRiskModel(learning_rate=0.25, epochs=100, l2=1e-3).fit(X_tr, y_tr)
        markov = RealMarkovScorer.fit(tr_samples_full)

        scorers: dict[str, Callable[[RealPrefixSample], float]] = {
            "PAPG (GBDT)": lambda s: gbdt.predict_one(s.features),
            "PAPG (Logistic)": lambda s: logreg.predict_one(s.features),
            "PAPG-NoProcess (A2)": lambda s: gbdt_a2.predict_one([s.features[j] for j in np_idx]),
            "B4 Markov + GL": lambda s: markov.score(s),
            "B6 Heuristic + GL": lambda s: s.heuristic_score,
        }

        # Bin & CRC splits (1 uniform random prefix per independent case in D_bin)
        bin_cids = [c.case_id for c in bin_cases if c.case_id in samples_by_case]
        crc_cids = [c.case_id for c in crc_cases if c.case_id in samples_by_case]
        test_dict = {c.case_id: samples_by_case[c.case_id] for c in test_cases if c.case_id in samples_by_case}

        rng_b = random.Random(seed + 11)
        bin_drawn = [rng_b.choice(samples_by_case[cid]) for cid in bin_cids]
        crc_fa = [first_adv_by_case[cid] for cid in crc_cids]

        cost_cfg = CostModel()
        raw_t = thresholds_from_cost(cost_cfg, calibrated_theta=None, min_theta1=0.0, use_score_gate=True)

        per_scorer: dict[str, Any] = {}
        gbdt_tr_scores: list[float] = []
        for name, sfn in scorers.items():
            tr_sc = [float(sfn(s)) for s in tr_samples_fit]
            if name == "PAPG (GBDT)":
                gbdt_tr_scores = tr_sc
            b_sc = [float(sfn(s)) for s in bin_drawn]
            b_lb = [int(s.label) for s in bin_drawn]
            c_sc = [[float(sfn(r)) for r in samples_by_case[cid]] for cid in crc_cids]
            layer = fit_guarantee_layer(
                train_scores=tr_sc,
                bin_scores=b_sc,
                bin_labels=b_lb,
                crc_case_scores=c_sc,
                crc_first_attempts=crc_fa,
                costs=cost_cfg,
                alpha=alpha,
                beta=beta,
                delta=delta,
                ell=ell,
                num_bins=bins,
                min_bin_size=min_bin_size,
                use_workload_cap=True,
            )
            res = _evaluate_scorer_on_test(
                test_dict, first_adv_by_case, sfn, layer, alpha=alpha, beta=beta, ell=ell, seed=seed
            )
            if do_aci:
                res["aci_online"] = _evaluate_aci_chronological(
                    crc_cases, test_cases, samples_by_case, sfn, alpha=alpha, ell=ell
                )
            per_scorer[name] = res

            if name == "PAPG (GBDT)":
                # Also evaluate uncalibrated raw A3 (no GuaranteeLayer) on the identical test split
                per_scorer["A3 Raw GBDT (Uncalibrated)"] = _evaluate_scorer_on_test(
                    test_dict,
                    first_adv_by_case,
                    sfn,
                    layer,
                    alpha=alpha,
                    beta=beta,
                    ell=ell,
                    seed=seed,
                    raw_threshold=raw_t.theta1,
                )
                # R6: Faithful single-step Mondrian Conformal Prescriptive Monitoring baseline
                # (Shoush & Dumas 2023: intervene iff confident singleton C_{1-alpha}(x) == {1})
                sd_tau = _shoush_dumas_singleton_threshold(
                    [samples_by_case[cid] for cid in crc_cids],
                    sfn,
                    alpha=alpha,
                    cost_theta=0.0,
                    seed=seed,
                )
                per_scorer["B7 Conformal-PPM (Shoush & Dumas)"] = _evaluate_scorer_on_test(
                    test_dict,
                    first_adv_by_case,
                    sfn,
                    layer,
                    alpha=alpha,
                    beta=beta,
                    ell=ell,
                    seed=seed,
                    raw_threshold=sd_tau,
                )

        out_proto: dict[str, Any] = {
            "protocol": protocol_name,
            "counts": {
                "train_cases": len(train_cases),
                "train_prefixes_used": len(tr_samples_fit),
                "bin_cases": len(bin_cids),
                "crc_cases": len(crc_cids),
                "crc_eligible_adverse": sum(1 for t in crc_fa if t is not None and t > ell),
                "test_cases": len(test_dict),
            },
            "top_features_gbdt": gbdt.top_features(builder.names, k=10),
            "scorers": per_scorer,
        }
        if do_resampling:
            pool_cids = bin_cids + crc_cids + list(test_dict.keys())
            out_proto["resampling"] = _resampling_check(
                pool_cids,
                samples_by_case,
                first_adv_by_case,
                gbdt_tr_scores,
                scorers["PAPG (GBDT)"],
                alpha=alpha,
                beta=beta,
                delta=delta,
                ell=ell,
                num_bins=bins,
                min_bin_size=min_bin_size,
                n_splits=n_resplits,
                seed=seed,
            )
        return out_proto

    # Protocol 1: Exchangeable random case split (40% train / 15% bin / 15% crc / 30% test)
    rng_ex = random.Random(seed)
    perm_cases = list(cases)
    rng_ex.shuffle(perm_cases)
    i1 = int(n_total * 0.40)
    i2 = int(n_total * 0.55)
    i3 = int(n_total * 0.70)
    exch_res = _run_protocol(
        perm_cases[:i1],
        perm_cases[i1:i2],
        perm_cases[i2:i3],
        perm_cases[i3:],
        protocol_name="exchangeable_random_split",
        do_resampling=True,
        do_aci=False,
    )

    # Protocol 2: Strict chronological temporal-drift split (earliest 40% train / next 15% bin / next 15% crc -> latest 30% future test)
    chrono_res = _run_protocol(
        cases[:i1],
        cases[i1:i2],
        cases[i2:i3],
        cases[i3:],
        protocol_name="chronological_temporal_drift_split",
        do_resampling=False,
        do_aci=True,
    )
    chrono_res["split_months"] = {
        "train": f"{cases[0].start_month}..{cases[i1 - 1].start_month}",
        "bin": f"{cases[i1].start_month}..{cases[i2 - 1].start_month}",
        "crc": f"{cases[i2].start_month}..{cases[i3 - 1].start_month}",
        "test": f"{cases[i3].start_month}..{cases[-1].start_month}",
    }

    return {
        "dataset": dataset_name,
        "target_mode": target_mode,
        "xes_file": Path(xes_path).name,
        "total_cases": n_total,
        "adverse_cases": n_adv,
        "adverse_rate": round(n_adv / max(1, n_total), 4),
        "monthly_adverse_rate": monthly_adv,
        "config": {
            "horizon": horizon,
            "ell": ell,
            "alpha": alpha,
            "beta": beta,
            "delta": delta,
            "bins": bins,
            "min_bin_size": min_bin_size,
        },
        "exchangeable": exch_res,
        "chronological": chrono_res,
        "wall_clock_sec": round(time.time() - t0, 2),
    }


def format_bpic_markdown(report: dict[str, Any]) -> str:
    """Format a BPIC real-world event-log report as a clean Markdown summary."""

    lines = [
        f"# Real Enterprise Event Log Benchmark: {report['dataset'].upper()} ({report['target_mode']})",
        "",
        f"- Source log: `{report['xes_file']}` | Total cases: **{report['total_cases']:,}** | "
        f"Adverse cases: **{report['adverse_cases']:,}** ({report['adverse_rate']:.1%})",
        f"- Parameters: h={report['config']['horizon']}, ℓ={report['config']['ell']}, "
        f"α={report['config']['alpha']}, β={report['config']['beta']}, δ={report['config']['delta']}, "
        f"B={report['config']['bins']} | Wall-clock: {report['wall_clock_sec']}s",
        "",
    ]
    for key, title in (
        ("exchangeable", "## Protocol 1: Exchangeable Held-Out Split"),
        ("chronological", "## Protocol 2: Strict Chronological Split (Real Temporal Drift + Online ACI)"),
    ):
        sec = report[key]
        cnt = sec["counts"]
        lines += [
            title,
            "",
            f"- Split cases: train={cnt['train_cases']:,} (prefixes used={cnt['train_prefixes_used']:,}), "
            f"D_bin={cnt['bin_cases']:,}, D_crc={cnt['crc_cases']:,} (m_cal={cnt['crc_eligible_adverse']:,}), "
            f"D_test={cnt['test_cases']:,}",
        ]
        if "split_months" in sec:
            sm = sec["split_months"]
            lines.append(
                f"- Time spans: train `{sm['train']}`, D_bin `{sm['bin']}`, D_crc `{sm['crc']}`, D_test `{sm['test']}`"
            )
        lines += [
            "",
            "| Scorer | Test AUC↑ | Raw / PAVA ECE↓ | Bin Cov (Prop 2) | CRC Miss (≤0.10) | CRC Esc (≤0.15) | LTT Joint (Prop 4B) | Alerts/100↓ | Precision↑ | Mean Lead↑ | ACI Miss (Drift) |",
            "| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |",
        ]
        for sname, r in sec["scorers"].items():
            ltt_str = "—"
            if r["ltt_feasible"]:
                ok = "✓" if r["ltt_joint_satisfied"] else "✗"
                ltt_str = f"m={r['ltt_miss_rate']:.3f}, e={r['ltt_esc_rate']:.3f} {ok}"
            elif sname not in ("A3 Raw GBDT (Uncalibrated)", "B7 Conformal-PPM (Shoush & Dumas)"):
                ltt_str = f"infeasible ({r['ltt_valid_count']}/{r['ltt_grid_size']})"
            aci_str = f"{r['aci_online']['aci_miss_rate']:.4f}" if "aci_online" in r else "—"
            m_ok = "✓" if r["crc_miss_satisfied"] else "✗"
            e_ok = "✓" if r["crc_esc_satisfied"] else "✗"
            lines.append(
                f"| {sname} | {r['test_auc']:.4f} | {r['raw_ece']:.4f} / {r['pava_ece']:.4f} | "
                f"{r['covered_bins']}/{r['nonempty_bins']} ({r['bin_coverage_rate']:.3f}) | "
                f"{r['crc_miss_rate']:.4f} {m_ok} | {r['crc_esc_rate']:.4f} {e_ok} | {ltt_str} | "
                f"{r['alerts_per_100']:.1f} | {r['alert_precision']:.3f} | {r['mean_lead_steps']:.2f} | {aci_str} |"
            )
        lines.append("")
        if "resampling" in sec:
            rs = sec["resampling"]
            lines += [
                f"### {rs['n_splits']}-Split Empirical Guarantee Distribution (PAPG GBDT, pool={rs['pool_cases']:,} real cases)",
                "",
                f"- Prop 2 (Bin Upper Bounds, out-of-D_bin RB η_b): all-bins simultaneous coverage = **{rs['prop2_all_bins_covered_rate']:.4f}**, mean single-bin coverage = **{rs['prop2_mean_bin_coverage']:.4f}** (target ≥ 0.95; finite 1-prefix D_test check = {rs.get('prop2_finite_test_all_bins_covered_rate', 0.0):.4f} / {rs.get('prop2_finite_test_mean_bin_coverage', 0.0):.4f})",
                f"- Prop 3 (CRC Miss Rate): mean = **{rs['prop3_crc_miss_mean']:.4f} ± {rs['prop3_crc_miss_std']:.4f}**, [p05, p50, p95] = `{rs['prop3_crc_miss_p05_p50_p95']}` (target ≤ 0.10)",
                f"- Prop 4A (Decoupled CRC Escalation): mean = **{rs['prop4a_crc_esc_mean']:.4f} ± {rs['prop4a_crc_esc_std']:.4f}**, [p05, p50, p95] = `{rs['prop4a_crc_esc_p05_p50_p95']}` (target ≤ 0.15)",
                f"- Prop 4B (LTT Joint Control, {rs['prop4b_ltt_trials']} splits): feasible = **{rs['prop4b_ltt_feasible_frac']:.4f}**, joint satisfied = **{rs['prop4b_ltt_joint_satisfied_frac']}** (target ≥ 0.95)",
                "",
            ]
    return "\n".join(lines)
