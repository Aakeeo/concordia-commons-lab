from streamlit.testing.v1 import AppTest

from commons_lab import experiment


def test_dashboard_renders_runs_and_empty_folder(tmp_path, monkeypatch):
  app = str(experiment.ROOT / 'commons_lab/dashboard.py')
  monkeypatch.setattr('sys.argv', ['dashboard', str(tmp_path)])
  assert 'No completed runs' in AppTest.from_file(app).run(timeout=30).info[0].value
  cfg = experiment.load_config(experiment.ROOT / 'configs/commons.yaml', rounds=4)
  for c in 'ABCD':
    experiment.run(cfg, c, 1, 'greedy', tmp_path)
  at = AppTest.from_file(app).run(timeout=30)
  assert not at.exception
  assert 'scripted' in at.selectbox[0].value
  at.multiselect[0].set_value([]).run(timeout=30)
  assert not at.exception and at.info
