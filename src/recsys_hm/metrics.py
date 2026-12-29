"""Metrics for scoring top-K recommendations.

The H&M competition is scored with MAP@12: for every customer who bought
something in the test week, we recommend 12 items in order (best first),
and the score rewards putting the items they really bought near the top.
"""

from collections.abc import Hashable, Iterable, Mapping, Sequence


def average_precision_at_k(
    actual: Iterable[Hashable], predicted: Sequence[Hashable], k: int = 12
) -> float:
    """AP@k for one customer.

    actual:    the items the customer really bought (order does not matter).
    predicted: our recommendations, best first. Only the first k count.

    Each time a recommended item is a real purchase, we add the precision at
    that position (hits so far / position). The total is divided by the
    number of items that could possibly be hit: min(len(actual), k).
    A repeated recommendation is only counted the first time.
    """
    actual = set(actual)
    if not actual:
        return 0.0

    hits = 0
    score = 0.0
    seen = set()
    for position, item in enumerate(list(predicted)[:k], start=1):
        if item in actual and item not in seen:
            hits += 1
            score += hits / position
        seen.add(item)
    return score / min(len(actual), k)


def mean_average_precision_at_k(
    actual: Mapping[Hashable, Iterable[Hashable]],
    predicted: Mapping[Hashable, Sequence[Hashable]],
    k: int = 12,
) -> float:
    """MAP@k: the average of AP@k over every customer in `actual`.

    actual:    {customer: items they bought in the test week}
    predicted: {customer: our ranked recommendations}
    A customer with no recommendations scores 0.
    """
    if not actual:
        return 0.0
    total = sum(
        average_precision_at_k(items, predicted.get(customer, []), k)
        for customer, items in actual.items()
    )
    return total / len(actual)


def recall_at_k(
    actual: Mapping[Hashable, Iterable[Hashable]],
    predicted: Mapping[Hashable, Sequence[Hashable]],
    k: int = 12,
) -> float:
    """Recall@k: for each customer, the share of the items they bought that
    appear anywhere in our top k, averaged over customers.

    Unlike MAP@k it ignores the order of the recommendations.
    """
    if not actual:
        return 0.0
    total = 0.0
    for customer, items in actual.items():
        items = set(items)
        top_k = set(list(predicted.get(customer, []))[:k])
        total += len(items & top_k) / len(items) if items else 0.0
    return total / len(actual)