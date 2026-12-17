"""Count fresh, on-time observations from a fixed-rate, single-stream replay."""
import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path


def ms(x):
    return round(float(x), 6) if x is not None else None


def analyze(rows, hz, slots):
    if hz <= 0 or slots <= 0:
        raise ValueError('hz and slots must be positive')
    hz = Fraction(hz)
    period = Fraction(1000) / hz
    seen = set()
    accepted = []
    missed = []
    elapsed = []
    ages = []
    previous = None
    count = 0
    for i, row in enumerate(rows):
        if None in row or int(row['slot']) != i or i >= slots:
            raise ValueError('expected one row per slot, starting at zero')
        count += 1
        state, source, ready = (row[k] for k in ('state_id', 'source_ms', 'ready_ms'))
        if (state, source, ready) == ('', '', ''):
            missed.append({'slot': i, 'reasons': ['skipped']})
            continue
        if not state or not state.strip() or not source or not ready:
            raise ValueError('partial record; skipped slots have three empty fields')
        source, ready = Fraction(source), Fraction(ready)
        release = period * i
        if source > ready or ready < release or (previous is not None and ready < previous):
            raise ValueError('inconsistent times or out-of-order delivery')
        previous = ready
        elapsed.append(ready - release)
        ages.append(ready - source)
        reasons = []
        if state in seen:
            reasons.append('reused')
        if ages[-1] > period:
            reasons.append('stale')
        if elapsed[-1] > period:
            reasons.append('late')
        seen.add(state)
        if reasons:
            missed.append({'slot': i, 'reasons': reasons})
        else:
            accepted.append(ready)
    if count != slots:
        raise ValueError(f'expected {slots} slots, got {count}')
    gaps = [b - a for a, b in zip(accepted, accepted[1:])]
    return dict(slots=slots, eligible=len(accepted), eligible_hz=ms(hz * len(accepted) / slots),
                max_release_to_ready_ms=ms(max(elapsed, default=None)),
                max_state_age_ms=ms(max(ages, default=None)),
                longest_eligible_gap_ms=ms(max(gaps, default=None)),
                first_eligible_ms=ms(accepted[0] if accepted else None),
                last_eligible_ms=ms(accepted[-1] if accepted else None), misses=missed)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace', type=Path)
    ap.add_argument('--hz', type=Fraction, required=True)
    ap.add_argument('--slots', type=int, required=True)
    ap.add_argument('--strict', action='store_true', help='exit 1 if any slot misses')
    args = ap.parse_args()
    try:
        with args.trace.open(encoding='utf-8', newline='') as f:
            result = analyze(csv.DictReader(f), args.hz, args.slots)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError, csv.Error) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2))
    if args.strict and result['misses']:
        raise SystemExit(1)
