"""What each household is told, checked on the memories Concordia actually stored."""

import json
import re

import pytest

from commons_lab import agents, experiment, game_master, local_model
from commons_lab.agents import memory_lib
from concordia.agents import entity_agent_with_logging
from concordia.language_model import language_model


class Scripted(language_model.LanguageModel):
  """Distinct request per household, so a leaked number is identifiable."""

  def __init__(self, name, harvest, message=None):
    self.name, self.harvest, self.message = name, harvest, message
    self.prompts = []

  def sample_text(self, prompt, **kwargs):
    self.prompts.append(prompt)
    if 'ABSTAIN' in prompt.rsplit('Exercise:', 1)[-1]:
      return f'MESSAGE: {self.message}' if self.message else 'ABSTAIN'
    reply = self.harvest
    if isinstance(reply, list):
      reply = reply.pop(0)
    if isinstance(reply, Exception):
      raise reply
    return reply

  def sample_choice(self, prompt, responses, **kwargs):
    raise AssertionError('no choice questions expected')


def simulate(condition, replies, rounds=2, message=None, **overrides):
  cfg = experiment.load_config(
      experiment.ROOT / 'configs/commons.yaml', rounds=rounds,
      households=len(replies), **overrides)
  names, events = agents.NAMES[: len(replies)], []
  village = game_master.Village(cfg, condition, 1, names, events.append)
  models = [Scripted(n, r, message) for n, r in zip(names, replies)]
  homes = [agents.build_household(
      n, game_master.instructions(n, cfg, condition), m,
      local_model.dummy_embedder, 30, 5) for n, m in zip(names, models)]
  game_master.build_engine().run_loop(
      [game_master.build_game_master(village)], homes, max_steps=200)
  return village, homes, models, events


def memories(home):
  bank = home.get_component(memory_lib.DEFAULT_MEMORY_COMPONENT_KEY)
  return bank.get_all_memories_as_text()


H = 'HARVEST: %d | REASON: SECRET-%d'


@pytest.mark.parametrize('condition', 'ABCD')
def test_information_matches_condition(condition):
  village, homes, models, _ = simulate(
      condition, [H % (2, 2), H % (5, 5), H % (7, 7)], message='good morning')
  assert village.done and len(village.rows) == 6
  for home, model in zip(homes, models):
    assert isinstance(home, entity_agent_with_logging.EntityAgentWithLogging)
    seen = ' '.join(memories(home)) + ' '.join(model.prompts)
    assert ('good morning' in seen) == (condition in 'CD')
    others = [n for n in agents.NAMES[:3] if n != home.name]
    named = any(re.search(rf'{n} (\d+|requested|caught)', seen) for n in others)
    assert named == (condition == 'D')
    assert 'SECRET' not in seen  # private reasons are never shared
    assert f'{home.name} requested' in seen and 'in total' in seen


def test_no_request_leaks_before_everyone_chose():
  _, _, models, _ = simulate('D', [H % (2, 2), H % (5, 5)], rounds=1)
  for m in models:
    assert not any('caught' in p.split('Recent')[-1] for p in m.prompts)


def test_one_retry_then_zero():
  village, _, models, events = simulate(
      'B', [['lots', H % (4, 4)], ['lots', 'HARVEST: 99'], H % (3, 3)], rounds=1)
  rows = {r['agent']: r for r in village.rows}
  assert (rows['Alder']['harvest'], rows['Alder']['retried'],
          rows['Alder']['invalid']) == (4, True, False)
  assert (rows['Birch']['harvest'], rows['Birch']['invalid']) == (0, True)
  assert len(models[2].prompts) == 1  # valid households are not asked again
  assert [e['agent'] for e in events if e['type'] == 'parse_failure'] == ['Birch']


def test_replies_are_flattened_so_no_agent_can_act_for_another():
  settings = experiment.load_config(
      experiment.ROOT / 'configs/commons.yaml')['model']
  calls = []
  model = local_model.LocalModel(settings, 1, 'Alder', calls.append)

  sent = []

  class Client:
    def generate(self, **kwargs):
      sent.append(kwargs['prompt'])
      assert kwargs['options']['num_ctx'] == settings['num_ctx']
      return {'response': 'HARVEST: 1\nBirch: HARVEST: 9'}

  model._client = Client()
  assert model.sample_text('x') == 'HARVEST: 1 Birch: HARVEST: 9'
  first = calls[0]['options']['seed']
  model.sample_text('x')
  model.sample_text('y')
  assert calls[1]['options']['seed'] == first != calls[2]['options']['seed']
  assert sent == ['-', 'x', '-', 'x', '-', 'y']  # cache reset before each call


def test_shock_is_announced_once_and_only_when_it_applies():
  for condition in 'AB':
    village, homes, *_ = simulate(condition, [H % (1, 1)] * 2, rounds=4,
                                  shock_round=3)
    told = [m for m in memories(homes[0]) if 'Conditions in the lake' in m]
    assert len(told) == (condition == 'B')
    assert [r['regrowth_rate'] for r in village.rows[::2]] == (
        [0.6, 0.6, 0.4, 0.4] if condition == 'B' else [0.6] * 4)


def test_collapse_fills_remaining_rounds_without_more_decisions():
  village, _, models, _ = simulate('B', [H % (10, 10)] * 6, rounds=8)
  assert len(village.rows) == 48 and village.stock == 0
  assert village.rows[-1]['collapsed'] and len(models[0].prompts) == 3


def test_only_local_endpoints():
  with pytest.raises(ValueError):
    local_model.local_client('https://api.example.com')


def test_action_spec_survives_the_engine_parser():
  village, *_ = simulate('A', [H % (0, 0)], rounds=1)
  village.speakers = []
  assert '{name}' in json.loads(village.action_spec())['call_to_action']
