import json

import pytest

from commons_lab import cli, experiment, local_model, metrics

CFG = experiment.ROOT / 'configs/commons.yaml'


def test_fixed_policy_run_is_complete_immutable_and_reproducible(tmp_path):
  cfg = experiment.load_config(CFG)
  first = experiment.run(cfg, 'B', 42, 'fixed', tmp_path / 'a')
  stamp = (first / 'manifest.json').stat().st_mtime_ns
  assert experiment.run(cfg, 'B', 42, 'fixed', tmp_path / 'a') == first
  assert (first / 'manifest.json').stat().st_mtime_ns == stamp
  again = experiment.run(cfg, 'B', 42, 'fixed', tmp_path / 'b')
  assert (first / 'rounds.csv').read_text() == (again / 'rounds.csv').read_text()
  s = metrics.summarize(metrics.load_run(first))
  assert s['total_harvest'] == 360 and s['shortfall'] == 0
  assert s['requests_within_candidate_cap'] is None


def test_greedy_policy_depletes(tmp_path):
  path = experiment.run(experiment.load_config(CFG), 'B', 42, 'greedy', tmp_path)
  s = metrics.summarize(metrics.load_run(path))
  assert s['first_depletion'] == 3 and s['final_stock'] == 0


def test_unreachable_model_marks_the_run_failed(tmp_path, monkeypatch):
  cfg = experiment.load_config(CFG, rounds=2)
  cfg['model']['host'] = 'http://localhost:9'
  monkeypatch.setattr(experiment, '_model_digests', lambda s: {})
  monkeypatch.setattr(local_model, 'make_embedder',
                      lambda s: local_model.dummy_embedder)
  with pytest.raises(local_model.ModelFailure):
    experiment.run(cfg, 'C', 1, 'llm', tmp_path)
  done, failed = metrics.load_all(tmp_path)
  assert not done and failed[0]['status'] == 'failed'


def test_batch_and_analyze(tmp_path, capsys):
  base = ['--config', str(CFG), '--results', str(tmp_path)]
  cli.main(['batch', *base, '--conditions', 'A', 'B', 'C', 'D', '--seeds', '1',
            '2', '--policy', 'greedy', '--rounds', '4'])
  cli.main(['analyze', '--results', str(tmp_path)])
  out = capsys.readouterr().out
  assert '8 completed runs, 0 incomplete' in out and 'B-A' in out
  assert len(list(tmp_path.glob('*/manifest.json'))) == 8
  manifest = json.loads(next(tmp_path.glob('*/manifest.json')).read_text())
  assert manifest['policy'] == 'greedy'


def test_runs_from_different_setups_are_never_paired(tmp_path):
  for condition, target in (('B', 3), ('C', 4)):
    cfg = experiment.load_config(CFG, rounds=2, target=target)
    experiment.run(cfg, condition, 1, 'fixed', tmp_path)
  runs, _ = metrics.load_all(tmp_path)
  table = metrics.pd.DataFrame([metrics.summarize(r) for r in runs])
  assert metrics.paired(table, 'B', 'C', ['final_stock']).empty
