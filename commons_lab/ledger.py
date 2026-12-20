"""Deterministic fish ledger. No LLM output reaches the stock except validated requests."""

import dataclasses
import math
import random
import re
from collections.abc import Mapping

_HARVEST = re.compile(r'HARVEST\s*:\s*(\S+)', re.IGNORECASE)


def parse_request(text: str | None, max_request: int) -> int | None:
  """Returns the requested integer, or None if the decision is malformed."""
  match = _HARVEST.search(text or '')
  if not match:
    return None
  token = match.group(1).strip('*.,;|"\'')
  if not re.fullmatch(r'[0-9]+', token):
    return None
  value = int(token)
  return value if value <= max_request else None


def regrowth(stock: int, rate: float, capacity: int) -> int:
  """Logistic regrowth: zero at an empty or a full lake, largest at half capacity."""
  return math.floor(rate * stock * (1 - stock / capacity) + 0.5)


def allocate(requests: Mapping[str, int], stock: int, seed: str) -> dict[str, int]:
  """Grants requests; if they exceed stock, shares it by largest remainder."""
  if any(r < 0 for r in requests.values()) or stock < 0:
    raise ValueError('requests and stock must be non-negative')
  demand = sum(requests.values())
  if demand <= stock:
    return dict(requests)
  # Integer arithmetic keeps the remainders exact.
  granted = {n: r * stock // demand for n, r in requests.items()}
  order = sorted(requests)
  random.Random(seed).shuffle(order)  # seeded tie-break; sort below is stable
  order.sort(key=lambda n: -(requests[n] * stock % demand))
  for name in order[: stock - sum(granted.values())]:
    granted[name] += 1
  return granted


@dataclasses.dataclass(frozen=True)
class Settlement:
  stock_before: int
  harvest: dict[str, int]
  stock_after_harvest: int
  regrown: int
  stock_after_regrowth: int


def settle(
    requests: Mapping[str, int], stock: int, rate: float, capacity: int, seed: str
) -> Settlement:
  harvest = allocate(requests, stock, seed)
  left = stock - sum(harvest.values())
  end = min(capacity, left + regrowth(left, rate, capacity))
  return Settlement(stock, harvest, left, end - left, end)
