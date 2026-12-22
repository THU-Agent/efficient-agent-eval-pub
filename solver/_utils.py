"""Shared solver input validation and history merging."""
import operator
from pathlib import Path

import numpy as np

from ..core import _question_string

_MAX_COUNT = 2**53 - 1


def _integer(value, name, minimum=0):
    assert not isinstance(value, (bool, np.bool_)), f'{name} must be an integer >= {minimum}'
    try:
        value = operator.index(value)
    except TypeError:
        assert False, f'{name} must be an integer >= {minimum}'
    assert value >= minimum, f'{name} must be an integer >= {minimum}'
    return value


def _identifiers(values, name):
    if isinstance(values, (str, bytes)):
        raise TypeError(f'{name} must be a sequence of string identifiers')
    values = tuple(_question_string(v) for v in values) if name == 'questions' else tuple(values)
    assert (
        values
        and all(isinstance(v, str) and v for v in values)
    ), f'{name} must contain nonempty string identifiers'
    assert len(set(values)) == len(values), f'{name} must not contain duplicates'
    return values


def _merge_histories(histories):
    if isinstance(histories, (str, bytes, Path)):
        raise TypeError('The algorithm core accepts in-memory histories, not file paths')
    merged = {}
    if histories is None:
        return merged
    for index, record in enumerate(histories):
        try:
            assert not isinstance(record, (str, bytes)), (
                f'histories[{index}] must be (model, question, total, passed)'
            )
            model, question, total, passed = record
        except (TypeError, ValueError):
            assert False, f'histories[{index}] must be (model, question, total, passed)'
        question = _question_string(question)
        assert all(isinstance(v, str) and v for v in (model, question)), (
            f'histories[{index}] identifiers must be nonempty strings'
        )
        total = _integer(total, f'histories[{index}].total')
        passed = _integer(passed, f'histories[{index}].passed')
        assert passed <= total, f'histories[{index}] requires passed <= total'
        previous_total, previous_passed = merged.get((model, question), (0, 0))
        total += previous_total
        assert total <= _MAX_COUNT, 'Historical counts exceed the exact float64 integer range'
        merged[model, question] = (total, passed + previous_passed)
    return merged
