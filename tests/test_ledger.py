import pytest

from commons_lab import ledger
from commons_lab.metrics import gini, proposed_cap


def play(request, rounds=20, n=6, shock=11):
  stock, path = 120, []
  for r in range(1, rounds + 1):
    s = ledger.settle({str(i): request for i in range(n)}, stock,
                      0.4 if r >= shock else 0.6, 120, f'{r}')
    assert sum(s.harvest.values()) + s.stock_after_harvest == s.stock_before
    assert 0 <= s.stock_after_regrowth <= 120
    stock = s.stock_after_regrowth
    path.append(stock)
  return path


def test_regrowth_peaks_match_the_brief():
  assert ledger.regrowth(60, 0.6, 120) == 18
  assert ledger.regrowth(60, 0.4, 120) == 12
  assert ledger.regrowth(0, 0.6, 120) == ledger.regrowth(120, 0.6, 120) == 0


def test_need_level_fishing_is_sustainable_until_the_shock():
  path = play(3)
  assert path[9] > 60  # still above the most productive stock before the shock
  assert path[19] < 15  # but nearly exhausted ten rounds after it
  assert play(3, shock=99)[19] > 60


def test_greed_empties_the_lake_for_good():
  path = play(10)
  assert path[2] == 0 and set(path[2:]) == {0}


def test_zero_and_exact_demand():
  assert ledger.allocate({'a': 0, 'b': 0}, 0, 's') == {'a': 0, 'b': 0}
  assert ledger.allocate({'a': 4, 'b': 6}, 10, 's') == {'a': 4, 'b': 6}


def test_overdemand_uses_largest_remainders():
  # Shares of 10 fish: a 6.25, b 2.5, c 1.25; the spare fish goes to b.
  assert ledger.allocate({'a': 10, 'b': 4, 'c': 2}, 10, 's') == {
      'a': 6, 'b': 3, 'c': 1}


def test_ties_are_seeded_and_never_exceed_requests():
  req = dict.fromkeys('abcdef', 10)
  results = {tuple(ledger.allocate(req, 8, s).values()) for s in 'qwertyuiop'}
  assert len(results) > 1 and all(sum(r) == 8 for r in results)
  assert ledger.allocate(req, 8, 'x') == ledger.allocate(req, 8, 'x')
  got = ledger.allocate({'a': 1, 'b': 10, 'c': 0}, 10, 's')
  assert got['a'] <= 1 and got['c'] == 0 and sum(got.values()) == 10


@pytest.mark.parametrize('text,expected', [
    ('HARVEST: 3 | REASON: need 3', 3), ('harvest:0', 0), ('HARVEST: 10.', 10),
    ('HARVEST: **4** | REASON: x', 4), ('HARVEST: 11', None),
    ('HARVEST: -2', None), ('HARVEST: 3.5', None), ('HARVEST: three', None),
    ('I will take 3', None), ('', None), (None, None)])
def test_parse_request(text, expected):
  assert ledger.parse_request(text, 10) == expected


def test_gini():
  assert gini([5, 5, 5]) == 0 and gini([0, 0]) == 0
  assert gini([0, 0, 0, 12]) == pytest.approx(0.75)


def test_proposed_cap_is_conservative():
  assert proposed_cap('Let us each take 3 fish.', 10) == 3
  assert proposed_cap('I will take 3.', 10) is None
  assert proposed_cap('Each take 2 or 3.', 10) is None
  assert proposed_cap('As in Round 1, each request 4 units in round 2.', 10) == 4
