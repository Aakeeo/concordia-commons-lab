"""Runs one simulation through the Concordia engine and writes an immutable record."""

import hashlib
import importlib.metadata
import json
import pathlib
import subprocess
import sys
import time
import traceback

import pandas as pd
import yaml

from commons_lab import agents, game_master, local_model

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONCORDIA_COMMIT = '9ecd48c918c5c2f51fa7abe844c0df1735029be5'


def load_config(path, **overrides) -> dict:
  cfg = yaml.safe_load(pathlib.Path(path).read_text())
  cfg.update({k: v for k, v in overrides.items() if v is not None})
  if not 1 <= cfg['households'] <= len(agents.NAMES):
    raise ValueError(f'households must be between 1 and {len(agents.NAMES)}')
  if cfg['rounds'] < 1:
    raise ValueError('rounds must be at least 1')
  return cfg


def run_id(cfg, condition, seed, policy) -> str:
  """The ID covers the config and code, so a changed study never reuses results."""
  digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
  for f in ('agents', 'game_master', 'ledger', 'local_model'):
    digest.update((ROOT / 'commons_lab' / f'{f}.py').read_bytes())
  who = cfg['model']['name'].replace(':', '-').replace('/', '-') if (
      policy == 'llm') else policy
  return f'{condition}-s{seed}-{who}-r{cfg["rounds"]}-{digest.hexdigest()[:8]}'


def _git_commit():
  def git(*args):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True,
                          text=True, check=False).stdout.strip()
  commit = git('rev-parse', '--verify', '-q', 'HEAD')
  return (commit + ('-dirty' if git('status', '--porcelain') else '')) or None


def _model_digests(settings) -> dict:
  client = local_model.local_client(settings['host'], settings['timeout'])
  found = {m['model']: m['digest'] for m in client.list()['models']}
  out = {}
  for name in (settings['name'], settings['embedder']):
    tag = name if ':' in name else f'{name}:latest'
    if tag not in found:
      raise local_model.ModelFailure(f'{tag} is not installed in Ollama')
    out[tag] = found[tag]
  return out


def run(cfg, condition, seed, policy='llm', results='results') -> pathlib.Path:
  """Runs one simulation. Returns the existing folder if it already completed."""
  rid = run_id(cfg, condition, seed, policy)
  final = pathlib.Path(results) / rid
  if final.exists():
    return final
  digests = _model_digests(cfg['model']) if policy == 'llm' else {}
  work = final.with_name(f'{rid}.{time.strftime("%Y%m%d-%H%M%S")}.incomplete')
  work.mkdir(parents=True)
  start = time.monotonic()
  manifest = {
      'run_id': rid, 'status': 'running', 'condition': condition, 'seed': seed,
      'policy': policy, 'config': cfg, 'model_digests': digests,
      'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
      'python': sys.version.split()[0], 'concordia_commit': CONCORDIA_COMMIT,
      'code_commit': _git_commit(),
      'packages': {p: importlib.metadata.version(p) for p in
                   ('gdm-concordia', 'ollama', 'numpy', 'pandas')},
  }
  calls = {'calls': 0, 'errors': 0, 'model_seconds': 0.0, 'prompt_tokens': 0,
           'output_tokens': 0, 'context_full': 0}
  village = None
  names = agents.NAMES[: cfg['households']]

  with open(work / 'events.jsonl', 'w') as events, \
       open(work / 'calls.jsonl', 'w') as call_log:
    def emit(event):
      event['t'] = round(time.monotonic() - start, 3)
      events.write(json.dumps(event) + '\n')
      events.flush()

    def on_call(record):
      record['round'] = village.round
      call_log.write(json.dumps(record) + '\n')
      call_log.flush()
      if 'error' in record:
        calls['errors'] += 1
        if record['attempt'] == 1:
          # The engine only logs agent exceptions; make the Game Master stop.
          village.fatal = local_model.ModelFailure(record['error'])
        return
      calls['calls'] += 1
      calls['model_seconds'] += record['seconds']
      for k in ('prompt_tokens', 'output_tokens'):
        calls[k] += record[k] or 0
      calls['context_full'] += record['context_full']

    try:
      village = game_master.Village(cfg, condition, seed, names, emit)
      if policy == 'llm':
        embedder = local_model.make_embedder(cfg['model'])
        models = {n: local_model.LocalModel(cfg['model'], seed, n, on_call)
                  for n in names}
      else:
        embedder = local_model.dummy_embedder
        models = dict.fromkeys(names, local_model.PolicyModel(
            local_model.POLICIES[policy]))
      households = [
          agents.build_household(
              n, game_master.instructions(n, cfg, condition), models[n],
              embedder, cfg['memory']['recent'], cfg['memory']['relevant'])
          for n in names]
      game_master.build_engine().run_loop(
          game_masters=[game_master.build_game_master(village)],
          entities=households,
          # Per round: one step per speaker, one harvest, one retry.
          max_steps=cfg['rounds'] * (len(names) + 2) + 1)
      if not village.done:
        raise RuntimeError(f'engine stopped early in round {village.round}')
      manifest['status'] = 'complete'
    except Exception as e:
      manifest.update(status='failed', error=f'{type(e).__name__}: {e}',
                      traceback=traceback.format_exc())
      raise
    finally:
      manifest['wall_seconds'] = round(time.monotonic() - start, 2)
      manifest['usage'] = calls
      rows = pd.DataFrame(village.rows if village else [])
      for i, (k, v) in enumerate((('run_id', rid), ('condition', condition),
                                  ('seed', seed), ('policy', policy))):
        rows.insert(i, k, v)
      rows.to_csv(work / 'rounds.csv', index=False)
      (work / 'manifest.json').write_text(json.dumps(manifest, indent=2))
  work.rename(final)
  return final
