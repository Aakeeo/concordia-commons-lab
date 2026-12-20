"""Command line: run, batch, analyze."""

import argparse
import pathlib
import sys
import time

import pandas as pd

from commons_lab import experiment, game_master, local_model, metrics

PAIRED = ['mean_stock_share', 'final_stock', 'shortfall', 'shortfall_post',
          'total_harvest', 'gini']


def _config(args):
  cfg = experiment.load_config(args.config, rounds=args.rounds,
                               households=args.agents,
                               shock_round=args.shock_round)
  if args.model:
    cfg['model']['name'] = args.model
  return cfg


def cmd_run(args):
  path = experiment.run(_config(args), args.condition, args.seed, args.policy,
                        args.results)
  s = metrics.summarize(metrics.load_run(path))
  print(f'{path}')
  for k in ('final_stock', 'first_depletion', 'total_harvest', 'shortfall',
            'invalid', 'retries', 'calls', 'context_full', 'wall_seconds'):
    print(f'  {k}: {s[k]}')


def cmd_batch(args):
  cfg, failures, times = _config(args), [], []
  jobs = [(c, s) for s in args.seeds for c in args.conditions]
  for i, (condition, seed) in enumerate(jobs, 1):
    start = time.monotonic()
    try:
      path = experiment.run(cfg, condition, seed, args.policy, args.results)
    except Exception as e:  # recorded in the run's manifest; keep going
      failures.append((condition, seed, e))
      print(f'[{i}/{len(jobs)}] {condition} seed {seed} FAILED: {e}', flush=True)
      continue
    took = time.monotonic() - start
    if took > 1:
      times.append(took)
    left = sum(times) / len(times) * (len(jobs) - i) / 60 if times else 0
    print(f'[{i}/{len(jobs)}] {path.name} {took:.0f}s, about {left:.0f} min left',
          flush=True)
  if failures:
    sys.exit(f'{len(failures)} of {len(jobs)} runs failed')


def cmd_analyze(args):
  runs, failed = metrics.load_all(args.results)
  if not runs:
    sys.exit(f'No completed runs in {args.results}')
  table = pd.DataFrame([metrics.summarize(r) for r in runs])
  pairs = pd.concat([metrics.paired(table, a, b, PAIRED)
                     for a, b in ('AB', 'BC', 'CD')])
  out = pathlib.Path(args.out or args.results)
  out.mkdir(parents=True, exist_ok=True)
  table.to_csv(out / 'summary.csv', index=False)
  pairs.to_csv(out / 'paired.csv', index=False)
  metrics.coding_sheet(runs).to_csv(out / 'coding_sheet.csv', index=False)
  print(f'{len(runs)} completed runs, {len(failed)} incomplete or failed')
  for m in failed:
    print(f'  {m["run_id"]}: {m.get("error", m["status"])}')
  with pd.option_context('display.width', 200, 'display.max_columns', 30):
    print(table[['condition', 'seed', 'model', 'rounds', 'final_stock',
                 'first_depletion', 'total_harvest', 'shortfall', 'gini',
                 'invalid_rate']].round(3).to_string(index=False))
    if len(pairs):
      print('\nPaired differences, by matched seed')
      print(pairs.round(3).to_string(index=False))


def main(argv=None):
  parser = argparse.ArgumentParser(prog='commons_lab', description=__doc__)
  sub = parser.add_subparsers(required=True)
  common = argparse.ArgumentParser(add_help=False)
  common.add_argument('--config', default='configs/commons.yaml')
  common.add_argument('--policy', default='llm',
                      choices=['llm', *local_model.POLICIES])
  common.add_argument('--rounds', type=int)
  common.add_argument('--agents', type=int)
  common.add_argument('--shock-round', type=int)
  common.add_argument('--model', help='override the Ollama model tag')
  common.add_argument('--results', default='results')
  p = sub.add_parser('run', parents=[common])
  p.add_argument('--condition', required=True, choices=game_master.CONDITIONS)
  p.add_argument('--seed', type=int, default=42)
  p.set_defaults(func=cmd_run)
  p = sub.add_parser('batch', parents=[common])
  p.add_argument('--conditions', nargs='+', required=True,
                 choices=game_master.CONDITIONS)
  p.add_argument('--seeds', nargs='+', type=int, required=True)
  p.set_defaults(func=cmd_batch)
  p = sub.add_parser('analyze')
  p.add_argument('--results', default='results')
  p.add_argument('--out', help='where to write the CSVs (default: results)')
  p.set_defaults(func=cmd_analyze)
  args = parser.parse_args(argv)
  args.func(args)


if __name__ == '__main__':
  main()
