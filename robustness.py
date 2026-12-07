"""Reproduce a matched, seeded gridworld comparison."""
import argparse
import csv
from collections import deque
from dataclasses import dataclass
from random import Random
from statistics import mean
import sys

from simulation import BlackSwanEnvironment, RTIContradictionDetector

WARMUP = 16
TRIALS = 96
RECOVERY_WINDOW = 12
SCENARIOS = {
    "no shift": (),
    "horizontal reversal": ((32, 0),),
    "both axes reverse": ((32, 0), (32, 1)),
    "staggered reversals": ((32, 0), (56, 1)),
}
POLICIES = ("fixed", "switch on error", "confirmed errors", "confirmed contradiction")


@dataclass
class Result:
    seed: int
    noise: float
    scenario: str
    policy: str
    incorrect_overrides: int = 0
    recovery_correct: int = 0
    recovery_trials: int = 0
    shifts: int = 0
    recovered_shifts: int = 0
    delay_total: int = 0
    correct: int = 0


def make_trials(seed, noise):
    rng = Random(seed)
    position = (5, 5)
    return [
        (
            position,
            rng.choice((1, 3) if trial % 2 == 0 else (0, 2)),
            trial >= WARMUP and rng.random() < noise,
        )
        for trial in range(TRIALS)
    ]


def replay(result, trials, shifts):
    environment = BlackSwanEnvironment()
    actual_rules = [False, False]
    predicted_rules = [False, False]
    detectors = [RTIContradictionDetector() for _ in actual_rules]
    recent = [deque(maxlen=5) for _ in actual_rules]
    pending = {}
    for trial, (state, action, noisy) in enumerate(trials):
        for time, axis in shifts:
            if time == trial:
                actual_rules[axis] = not actual_rules[axis]
                pending[axis] = trial
                result.shifts += 1
        axis = 0 if action in (1, 3) else 1
        environment.inverted = actual_rules[axis]
        correct_next = environment.step(state, action)
        observed_next = environment.step(state, (action + 2) % 4) if noisy else correct_next
        environment.inverted = predicted_rules[axis]
        predicted_next = environment.step(state, action)

        correct = predicted_next == correct_next
        result.correct += correct
        if any(time <= trial < time + RECOVERY_WINDOW for time, _ in shifts):
            result.recovery_trials += 1
            result.recovery_correct += correct
        if correct and axis in pending:
            result.recovered_shifts += 1
            result.delay_total += trial - pending.pop(axis)

        observed_error = predicted_next != observed_next
        flagged, _ = detectors[axis].evaluate(0.01 if observed_error else 0.99)
        signal = flagged if result.policy == "confirmed contradiction" else observed_error
        recent[axis].append(signal)
        switch = (
            result.policy == "switch on error" and observed_error
            or result.policy in ("confirmed errors", "confirmed contradiction") and signal and sum(recent[axis]) >= 3
        )
        if switch:
            predicted_rules[axis] = not predicted_rules[axis]
            result.incorrect_overrides += predicted_rules[axis] != actual_rules[axis]
            recent[axis].clear()
            detectors[axis].reset()
    return result


def run(seeds):
    for noise in (0.0, 0.15):
        for scenario, shifts in SCENARIOS.items():
            for seed in range(seeds):
                trials = make_trials(seed, noise)
                for policy in POLICIES:
                    yield replay(Result(seed, noise, scenario, policy), trials, shifts)


def print_summary(results):
    print("| Scenario | Noise | Policy | Accuracy | Recovery accuracy | Incorrect overrides / run | Shifts recovered | Mean delay |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for noise in (0.0, 0.15):
        for scenario in SCENARIOS:
            for policy in POLICIES:
                rows = [r for r in results if (r.noise, r.scenario, r.policy) == (noise, scenario, policy)]
                recovery_trials = sum(r.recovery_trials for r in rows)
                recovered = sum(r.recovered_shifts for r in rows)
                shifts = sum(r.shifts for r in rows)
                recovery_accuracy = (
                    f"{sum(r.recovery_correct for r in rows) / recovery_trials:.1%}" if recovery_trials else "—"
                )
                delay = f"{sum(r.delay_total for r in rows) / recovered:.1f}" if recovered else "—"
                print(f"| {scenario} | {noise:.0%} | {policy} | {mean(r.correct for r in rows) / TRIALS:.1%}"
                      f" | {recovery_accuracy} | {mean(r.incorrect_overrides for r in rows):.2f}"
                      f" | {f'{recovered}/{shifts}' if shifts else '—'} | {delay} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--csv", action="store_true", help="Print per-run counters instead of the summary.")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    results = list(run(args.seeds))
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(Result.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        writer.writerows(vars(result) for result in results)
    else:
        print_summary(results)
