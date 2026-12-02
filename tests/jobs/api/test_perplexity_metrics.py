# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import math

from domyn_swarm.jobs.api.chat_completion import _compute_perplexity, compute_perplexity_metrics


def test_perplexity_typical_case():
    logprobs = [-1.0, -2.0, -1.5]
    result = _compute_perplexity(logprobs)
    expected = math.exp(-sum(logprobs) / len(logprobs))
    assert math.isclose(result, expected)


def test_perplexity_empty_list_returns_inf():
    result = _compute_perplexity([])
    assert result == float("inf")


def test_perplexity_single_value():
    logprobs = [-2.0]
    result = _compute_perplexity(logprobs)
    assert math.isclose(result, math.exp(2.0))


def test_perplexity_all_zero_logprobs():
    logprobs = [0.0, 0.0, 0.0]
    result = _compute_perplexity(logprobs)
    assert math.isclose(result, 1.0)


def test_perplexity_metrics_normal_case():
    logprobs = [-1.0, -2.0, -3.0, -4.0, -5.0]
    perp, bottom_perp = compute_perplexity_metrics(logprobs, bottom_k=3)

    # Expected: perplexity over all, and perplexity over 3 smallest (most negative) logprobs
    expected_full = math.exp(-sum(logprobs) / len(logprobs))
    bottom = sorted(logprobs)[:3]
    expected_bottom = math.exp(-sum(bottom) / len(bottom))

    assert math.isclose(perp, expected_full)
    assert math.isclose(bottom_perp, expected_bottom)


def test_perplexity_metrics_empty_list():
    perp, bottom_perp = compute_perplexity_metrics([], bottom_k=5)
    assert perp == float("inf")
    assert bottom_perp == float("inf")


def test_perplexity_metrics_bottom_k_larger_than_list():
    logprobs = [-1.0, -1.5]
    perp, bottom_perp = compute_perplexity_metrics(logprobs, bottom_k=10)

    assert math.isclose(perp, math.exp(-sum(logprobs) / len(logprobs)))
    assert math.isclose(bottom_perp, math.exp(-sum(logprobs) / len(logprobs)))


def test_perplexity_metrics_identical_logprobs():
    logprobs = [-2.0] * 10
    perp, bottom_perp = compute_perplexity_metrics(logprobs, bottom_k=5)
    expected = math.exp(2.0)
    assert math.isclose(perp, expected)
    assert math.isclose(bottom_perp, expected)
