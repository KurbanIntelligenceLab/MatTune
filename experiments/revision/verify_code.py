"""Replay count correction against saved edits; no model sampling or training."""
import gzip
import json
import math
from pathlib import Path

from collections import Counter
from mattune.crystal.mp20 import CrystalVocab, ELEMENTS
from mattune.crystal.correction import pick, refine, correct

HERE = Path(__file__).resolve().parents[2] / "results/revision"


def same(actual, expected):
    if isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            same(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            same(left, right)
    else:
        assert actual == expected


def main():
    vocab = CrystalVocab(ELEMENTS)
    checked = 0
    for seed in range(3):
        base = HERE / 'paired-counts' / f'replicate-s{seed}-t3-off'
        with gzip.open(str(base) + '.json.gz', 'rt') as stream:
            rows = json.load(stream)['rows']
        with gzip.open(str(base) + '-changes.json.gz', 'rt') as stream:
            delta = json.load(stream)['deltas']
        single, pair = dict(delta['single']), dict(delta['pair'])
        ceiling_single, ceiling_pair = dict(delta['ceiling_single']), dict(delta['ceiling_pair'])
        indices = sorted(set(range(16)) | set(list(single)[:8]) | set(list(pair)[:8]) | set(list(ceiling_single)[:8]) | set(list(ceiling_pair)[:8]))
        for index in indices:
            raw = rows[index]
            corrected = refine(raw, 3, vocab, Counter())
            paired = pick(raw, corrected, 3, vocab, Counter(), ceiling=False, paired=True)
            same(corrected, single.get(index, raw))
            same(paired, pair.get(index, single.get(index, raw)))
            same(correct(raw, 3, vocab), paired)
            same(correct(raw, 3, vocab, single_only=True), corrected)
            same(correct(raw, 3, vocab, ceiling=True, single_only=True), ceiling_single.get(index, raw))
            same(correct(raw, 3, vocab, ceiling=True), ceiling_pair.get(index, ceiling_single.get(index, raw)))
            checked += 1
    print(f'Passed: point-target and ceiling correction for {checked} saved proposals across three seeds.')


if __name__ == '__main__':
    main()
