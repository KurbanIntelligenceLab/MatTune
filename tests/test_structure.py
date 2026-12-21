from pathlib import Path

import numpy as np
import pytest

from mattune.structure.verify import score, select, verify


def test_development_panel():
    summary = verify(Path(__file__).resolve().parents[1]/"results")
    assert summary["MatTune maximin"]["by_seed"] == [8, 5, 5]
    assert summary["MatTune transfer"]["by_seed"] == [9, 6, 5]
    assert summary["CrystaLLM-π maximin"]["retained"] == 23
    assert summary["CrystaLLM-π transfer"]["retained"] == 27
    assert summary["CrystaLLM-π native"]["retained"] == 36


def test_no_redraw():
    with pytest.raises(ValueError, match="Missing strict"):
        select([None]*64, 3)


def test_retention_boundaries():
    query = dict(seed=0, symbols=["Li"], target=1., density=1., volume=8.)
    end = dict(frac=[[0, 0, 0]], cell=2*np.eye(3), volume=8., shortest=2.,
               density=1., max_generalized_force=.05)
    assert not score(query, end)["retained"]
    end["max_generalized_force"] = .049
    assert score(query, end)["retained"]
    end.update(cell=3*np.eye(3), volume=27., shortest=3., density=8/27)
    assert not score(query, end)["retained"]
