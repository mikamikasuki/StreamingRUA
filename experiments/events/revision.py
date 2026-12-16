"""Streaming revision log v1. Offline evaluation, no inference client."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import isfinite
from statistics import mean, median

__version__ = "1.0.1"
EPS = 1e-6  # ms, CSV roundoff
MODES = {"native", "async_text", "replay", "synthetic", "frozen"}
KINDS = {
    "draft",
    "instruction",
    "keep",
    "switch",
    "correction",
    "negation",
    "clarification",
    "ambiguous",
}
STATES = {"valid", "partial", "invalid", "missing"}
ACKS = {"accepted", "rejected", "missing", "not_required"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def finite(x):
    return type(x) in (int, float) and isfinite(x)


def ordered(*values):
    known = [x for x in values if x is not None]
    require(all(finite(t) and t >= 0 for t in known), "invalid time")
    require(all(a <= b + EPS for a, b in zip(known, known[1:])), "time inversion")


def available(u):
    """Wall time of a usable response from the host's point of view."""
    require(
        u["kind"] in KINDS and u["status"] in STATES and u["ack"] in ACKS,
        "unknown update type, status or receipt",
    )
    side = u["answer"]
    if u["status"] == "valid":
        require(type(side) is int and side in (-1, 1), "valid answer requires a direction")
    else:
        require(side is None, "only valid commands receive a direction")
    require(type(u["truth"]) is int and u["truth"] in (-1, 1), "invalid ground truth")
    r, ack = u.get("reply_wall"), u.get("ack_wall")
    require((ack is not None) == (u["ack"] in ("accepted", "rejected")), "receipt fields disagree")
    require((r is None) == (u["status"] == "missing"), "reply fields disagree")
    # Local send return and receipt can occur before OR after a reply.
    for stop in (u.get("send_return_wall"), ack, r):
        ordered(u["capture_wall"], u.get("send_wall"), stop)
    if u["status"] != "valid" or u["ack"] not in {"accepted", "not_required"}:
        return None
    return max(r, ack) if ack is not None else r


def turn(event, u, limit, epsilon):
    """Classify a measured transition, censor at the next independent decision."""
    old, samples = event.get("old"), event.get("velocity")
    if old is None:
        return ("unknown_incumbent", None)
    if old == u["answer"]:
        return ("no_switch", None)
    if not samples:
        return ("unmeasured", None)
    times = [t for t, _ in samples]
    ordered(*times, limit)
    require(
        times[0] == event["apply_sim"] and len(set(times)) == len(times),
        "velocity must start at dispatch, one sample per instant",
    )
    require(
        all(finite(v) for _, v in samples) and all(finite(t) for t in times),
        "invalid velocity samples",
    )
    projected = [v * u["answer"] for _, v in samples]
    if projected[0] > epsilon:
        return ("already_aligned", None)
    moving = projected[0] < -epsilon
    for t, v in zip(times, projected):
        if v > epsilon:
            return ("reversal" if moving else "restart", t - times[0])
    return ("censored_moving" if moving else "censored_stopped", None)


def evaluate(log):
    require(log["version"] == 1 and log["mode"] in MODES, "unsupported log")
    for name in ("id", "block", "condition", "task", "service"):
        require(isinstance(log[name], str) and log[name], "invalid " + name)
    end, cut = log["end_sim"], log["cut_sim"]
    require(finite(end) and finite(cut) and end > 0, "missing horizon or decision")
    ordered(cut, end)
    updates, receivers = log["updates"], log["receivers"]
    epsilon = log.get("epsilon_mm_s", 1)
    require(finite(epsilon) and epsilon >= 0, "invalid velocity deadband")
    require(updates and receivers, "expected at least one update and receiver")
    for name in ("capture_sim", "capture_wall"):
        require(all(finite(u[name]) for u in updates), "missing " + name)
        ordered(*(u[name] for u in updates))
    ready = [available(u) for u in updates]
    results = {}
    for agent in receivers:
        name = agent["name"]
        require(
            isinstance(name, str) and name and name not in results, "duplicate or missing receiver"
        )
        events, grades = agent["events"], agent["grades"]
        require(len(events) == len(updates), "one slot per bulletin required")
        require(
            grades and all(s is None or type(s) is int and s in (0, 1) for s in grades),
            "require binary or unknown task grades",
        )
        if agent.get("breach_sim") is not None:
            ordered(agent["breach_sim"], end)
            require(len(grades) == 1 and grades[0] != 1, "breach is for a single failed task")
        delays = []
        # The next actual dispatch bounds all attribution, even across unused slots.
        applied = [ev["apply_sim"] for ev in events if ev.get("apply_sim") is not None]
        ordered(*applied)
        ordered(*(ev.get("apply_wall") for ev in events))
        replacements = iter(applied[1:])
        for u, wall, ev in zip(updates, ready, events):
            tick = u.get("eligible_sim")
            app, host = ev.get("apply_sim"), ev.get("apply_wall")
            motor, tip = ev.get("motor_sim"), ev.get("motion_sim")
            require(u["capture_sim"] <= end, "update beyond horizon")
            require(wall is not None or tick is None, "ineligible response exposed")
            ordered(u["capture_sim"], tick)
            require(finite(ev["permission_sim"]), "missing permission tick")
            ordered(u["capture_sim"], ev["permission_sim"], app)
            ordered(tick, app)
            if app is None:
                require(
                    all(t is None for t in (host, motor, tip, ev.get("velocity"))),
                    "unapplied answer with execution events",
                )
                kind, delay = "unapplied", None
            else:
                require(wall is not None and finite(host), "dispatch without host availability")
                ordered(wall, host)
                limit = ev.get("through_sim", end)
                require(finite(limit), "invalid observation horizon")
                ordered(app, limit, end)
                limit = min(limit, next(replacements, end))
                ordered(app, motor, tip, limit)
                old = ev.get("old")
                if old is not None:
                    require(
                        type(old) is int
                        and old in (-1, 1)
                        and ev.get("origin") in {"external", "service", "local"},
                        "record the incumbent source",
                    )
                if ev.get("velocity"):
                    require(
                        old is not None and old != u["answer"],
                        "velocity requires a directional switch",
                    )
                kind, delay = turn(ev, u, limit, epsilon)
            delays.append(
                dict(
                    status=u["status"],
                    accepted=u["ack"] == "accepted",
                    usable=wall is not None,
                    correct=wall is not None and u["answer"] == u["truth"],
                    capture_to_usable_wall=None if wall is None else wall - u["capture_wall"],
                    eligible_at_cut=None
                    if wall is not None and tick is None
                    else wall is not None and tick <= cut,
                    applied=app is not None,
                    history_failed=None
                    if app is None or agent.get("breach_sim") is None
                    else agent["breach_sim"] <= app,
                    applied_before_cut=app is not None and app < cut,
                    motion_before_cut=tip is not None and tip < cut,
                    turn=kind,
                    turn_delay_sim=delay if kind == "reversal" else None,
                    restart_delay_sim=delay if kind == "restart" else None,
                    apply_to_tip_sim=None if tip is None else tip - app,
                )
            )
        results[name] = dict(updates=delays, score=None if None in grades else mean(grades))
    return results


def describe(rows):
    def distribution(col):
        values = [x[col] for x in last if x[col] is not None]
        return dict(n=len(values), median=median(values) if values else None)

    last = [r["updates"][-1] for r in rows]
    scores = [r["score"] for r in rows if r["score"] is not None]
    return dict(
        n=len(rows),
        graded=len(scores),
        score=mean(scores) if scores else None,
        correct_history=Counter(
            "".join(str(int(t["correct"])) for t in r["updates"]) for r in rows
        ),
        terminal_status=Counter(x["status"] for x in last),
        terminal_turn=Counter(x["turn"] for x in last),
        counts={
            k: sum(x[k] is True for x in last)
            for k in (
                "accepted",
                "usable",
                "correct",
                "eligible_at_cut",
                "applied",
                "applied_before_cut",
                "motion_before_cut",
            )
        },
        eligibility_unknown=sum(x["eligible_at_cut"] is None for x in last),
        prior_breach_known=sum(x["history_failed"] is True for x in last),
        correct_if_usable=(
            sum(x["correct"] for x in last) / sum(x["usable"] for x in last)
            if any(x["usable"] for x in last)
            else None
        ),
        correct_then_pass=sum(x["correct"] and r["score"] == 1 for x, r in zip(last, rows)),
        **{
            k: distribution(k)
            for k in (
                "capture_to_usable_wall",
                "apply_to_tip_sim",
                "turn_delay_sim",
                "restart_delay_sim",
            )
        },
    )


def aggregate(records):
    groups = defaultdict(list)
    assigned = set()
    for r in records:
        require(r["id"] not in assigned, "duplicate assignment " + r["id"])
        assigned.add(r["id"])
        key = tuple(r[k] for k in ("task", "service", "mode", "condition"))
        groups[key].append((r["block"], evaluate(r)))
    require(assigned, "no assignments")
    output = []
    for (task, service, mode, condition), group in sorted(groups.items()):
        blocks = set(b for b, _ in group)
        names = sorted(group[0][1])
        require(all(sorted(d) == names for b, d in group), "missing receiver slots")
        receivers = {name: describe([d[name] for _, d in group]) for name in names}
        paired = []
        for a, b in combinations(names, 2):
            by_block = defaultdict(list)
            for block, d in group:
                x, y = d[a]["score"], d[b]["score"]
                if x is not None and y is not None:
                    by_block[block].append(x - y)
            values = [mean(delta) for delta in by_block.values()]
            paired.append(
                dict(
                    first=a,
                    second=b,
                    paired_n=sum(map(len, by_block.values())),
                    blocks=len(values),
                    mean_paired_by_block=mean(values) if values else None,
                )
            )
        output.append(
            dict(
                task=task,
                service=service,
                mode=mode,
                condition=condition,
                assignments=len(group),
                blocks=len(blocks),
                receivers=receivers,
                paired=paired,
            )
        )
    return dict(assignments=len(assigned), groups=output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version", action="version", version=__version__)
    cli.add_argument("jsonl")
    args = cli.parse_args()
    with open(args.jsonl, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    print(json.dumps(aggregate(records), sort_keys=True, indent=2, allow_nan=False))
