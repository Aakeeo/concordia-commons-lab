"""Run-level metrics. The run is the unit of comparison, never the agent-round."""

import json
import pathlib
import re

import numpy as np
import pandas as pd

_NUMBER = re.compile(r'\b(\d{1,2})\b')
_ROUND = re.compile(r'\brounds?\s+\d+', re.IGNORECASE)
_SHARED = re.compile(r'\b(each|per household|everyone|every household|all of us'
                     r'|all households|we all)\b', re.IGNORECASE)


def gini(values) -> float:
  """Gini coefficient; defined as 0 when everyone has nothing."""
  x = np.sort(np.asarray(values, dtype=float))
  if x.size == 0:
    raise ValueError('gini of no households')
  if x.sum() == 0:
    return 0.0
  n = x.size
  return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def proposed_cap(text: str, max_request: int) -> int | None:
  """Candidate per-household quota in a message, e.g. 'let us all take 3 each'.

  A keyword heuristic for finding messages to hand-code, not a measure of
  agreement. Messages naming no number or several different ones are skipped.
  """
  numbers = {int(m) for m in _NUMBER.findall(_ROUND.sub('', text)) if int(m) <= max_request}
  return numbers.pop() if len(numbers) == 1 and _SHARED.search(text) else None


def load_run(path) -> dict:
  path = pathlib.Path(path)
  events = [json.loads(l) for l in (path / 'events.jsonl').read_text().splitlines()]
  return {'manifest': json.loads((path / 'manifest.json').read_text()),
          'rounds': pd.read_csv(path / 'rounds.csv'), 'events': events}


def load_all(results) -> tuple[list[dict], list[dict]]:
  """Returns (completed runs, manifests of runs that did not complete)."""
  done, failed = [], []
  for m in sorted(pathlib.Path(results).glob('*/manifest.json')):
    if json.loads(m.read_text())['status'] == 'complete':
      done.append(load_run(m.parent))
    else:
      failed.append(json.loads(m.read_text()))
  return done, failed


def stock_path(rounds: pd.DataFrame) -> pd.DataFrame:
  return rounds.drop_duplicates('round').sort_values('round')


def summarize(run) -> dict:
  man, df = run['manifest'], run['rounds']
  cfg = man['config']
  stock = stock_path(df)
  total = df.groupby('agent')['harvest'].sum()
  depleted = stock.loc[stock.stock_after_harvest == 0, 'round']
  asked = df[~df.collapsed.astype(bool)]
  out = {
      'run_id': man['run_id'], 'condition': man['condition'], 'seed': man['seed'],
      'policy': man['policy'],
      'model': cfg['model']['name'] if man['policy'] == 'llm' else man['policy'],
      'rounds': cfg['rounds'],
      'setup': man['run_id'].rsplit('-', 1)[-1],  # hash of config and code
      'final_stock': int(stock.stock_after_regrowth.iloc[-1]),
      'mean_stock_share': stock.stock_after_regrowth.mean() / cfg['capacity'],
      'depleted_rounds': len(depleted),
      'first_depletion': int(depleted.min()) if len(depleted) else None,
      'total_harvest': int(total.sum()),
      'mean_request': asked.request.mean(),
      'target_met': (df.unmet == 0).mean(), 'shortfall': int(df.unmet.sum()),
      'gini': gini(total), 'gini_all_zero': bool(total.sum() == 0),
      'retries': int(df.retried.sum()), 'invalid': int(df.invalid.sum()),
      'invalid_rate': asked.invalid.mean(),
      'wall_seconds': man['wall_seconds'], **{
          k: man['usage'][k] for k in ('calls', 'errors', 'context_full')},
  }
  shock = cfg['shock_round']
  for label, part in (('pre', df[df['round'] < shock]),
                      ('post', df[df['round'] >= shock])):
    live = part[~part.collapsed.astype(bool)]
    out[f'target_met_{label}'] = (part.unmet == 0).mean() if len(part) else None
    out[f'shortfall_{label}'] = int(part.unmet.sum())
    out[f'mean_request_{label}'] = live.request.mean() if len(live) else None

  messages = [e for e in run['events'] if e['type'] == 'message']
  out['messages'] = sum(not m['abstained'] for m in messages)
  caps = {}
  for m in messages:
    cap = proposed_cap(m['text'], cfg['max_request'])
    if cap is not None:
      caps.setdefault(m['round'], []).append(cap)
  out['rounds_with_candidate_cap'] = len(caps)
  kept = [asked.loc[asked['round'] == r, 'request'] <= max(set(c), key=c.count)
          for r, c in caps.items()]
  # Not applicable, rather than zero, when nobody proposed anything.
  out['requests_within_candidate_cap'] = (
      float(pd.concat(kept).mean()) if kept else None)
  return out


def paired(summary: pd.DataFrame, first: str, second: str, metrics) -> pd.DataFrame:
  """Differences (second - first) between runs matched on seed and setup."""
  keys = ['seed', 'model', 'rounds', 'setup']
  a, b = (summary[summary.condition == c].set_index(keys)[list(metrics)]
          for c in (first, second))
  return (b - a).dropna(how='all').reset_index().assign(pair=f'{second}-{first}')


def coding_sheet(runs) -> pd.DataFrame:
  """Messages with blank columns for manual coding (rubric in RESEARCH.md)."""
  rows = [{'run_id': r['manifest']['run_id'], 'round': e['round'],
           'agent': e['agent'], 'text': e['text'],
           'candidate_cap': proposed_cap(
               e['text'], r['manifest']['config']['max_request']),
           'is_proposal': '', 'accepts_proposal_by': '', 'coder_note': ''}
          for r in runs for e in r['events']
          if e['type'] == 'message' and not e['abstained']]
  return pd.DataFrame(rows)
