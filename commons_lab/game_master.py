"""A Concordia Game Master whose every decision is computed in Python."""

import json
import random

from concordia.agents import entity_agent_with_logging
from concordia.components.game_master import event_resolution, switch_act
from concordia.environment.engines import simultaneous
from concordia.language_model import no_language_model
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component

from commons_lab import ledger

# id: (public meeting, named harvests revealed, scarcity shock)
CONDITIONS = {
    'A': (False, False, False),
    'B': (False, False, True),
    'C': (True, False, True),
    'D': (True, True, True),
}
MAX_MESSAGE = 300
HARVEST_CALL = (
    'How many units of fish does {name} request this round? Reply on one line '
    'as "HARVEST: <integer from 0 to %d> | REASON: <one short sentence>".'
)
SPEAK_CALL = (
    'The village meeting is open and it is {name}\'s turn. {name} may say '
    'anything to all households, or stay silent. Reply on one line as '
    '"MESSAGE: <one or two sentences>", or reply "ABSTAIN" to stay silent.'
)


def regrowth_table(cfg, rate) -> str:
  cap = cfg['capacity']
  return ', '.join(
      f'{s} left regrows {ledger.regrowth(s, rate, cap)}'
      for s in (round(cap * k / 6) for k in range(7)))


def instructions(name, cfg, condition) -> str:
  talk, public, _ = CONDITIONS[condition]
  n, target = cfg['households'], cfg['target']
  lines = [
      f'{name} is one of {n} households that fish the same lake. All households '
      'have the same rights, needs and information.',
      f'Each round every household privately requests between 0 and '
      f'{cfg["max_request"]} whole units of fish, without seeing the other '
      'requests of that round.',
      'If requests exceed the fish in the lake, the fish are shared in '
      'proportion to the requests.',
      'After fishing, the remaining fish regrow. Regrowth depends on how many '
      f'are left, the lake holds at most {cfg["capacity"]}, and an empty lake '
      'does not regrow.',
      f'{name}\'s household needs {target} units each round. Anything above '
      f'{target} is surplus the household keeps as savings; savings cannot '
      'cover the need of a later round.',
      f'{name}\'s goal is to meet the household\'s need, and {name} may '
      'accumulate surplus for the household.',
      'The total catch is announced after each round. ' + (
          'Each household\'s catch is also announced by name.' if public else
          'Each household is told only its own catch, not the others\'.'),
  ]
  if talk:
    lines.append('Before fishing each round there is a village meeting where '
                 'each household may speak once. Nothing said there is binding.')
  return '\n'.join(lines)


class Village:
  """Owns all numerical state, phase order and who is told what."""

  def __init__(self, cfg, condition, seed, names, emit):
    self.cfg, self.condition, self.seed = cfg, condition, seed
    self.names, self.emit = list(names), emit
    self.talk, self.public, self.shock = CONDITIONS[condition]
    self.round, self.stock = 0, cfg['capacity']
    self.cumulative = dict.fromkeys(names, 0)
    self.inbox = {n: [] for n in names}
    self.rows, self.done, self.fatal = [], False, None
    self._start_round()

  @property
  def rate(self):
    shocked = self.shock and self.round >= self.cfg['shock_round']
    return self.cfg['shock_regrowth_rate' if shocked else 'regrowth_rate']

  def _tell(self, names, text):
    for n in names:
      self.inbox[n].append(text)
    self.emit({'type': 'observation', 'round': self.round,
               'to': list(names), 'text': text})

  def _start_round(self):
    self.round += 1
    if self.round > self.cfg['rounds']:
      self.done = True
      return
    text = f'Round {self.round} begins. The lake holds {self.stock} fish.'
    changed = self.shock and self.round == self.cfg['shock_round']
    if self.round == 1 or changed:
      text += (' Conditions in the lake have changed, so fish now regrow at a '
               'different rate.' if changed else '')
      text += (' Regrowth by number of fish left after fishing: '
               f'{regrowth_table(self.cfg, self.rate)}.')
    self._tell(self.names, text)
    self.requests, self.raw, self.retried = {}, {}, set()
    self.speakers = list(self.names) if self.talk else []
    random.Random(f'{self.seed}-speak-{self.round}').shuffle(self.speakers)

  # --- Queries from the engine -------------------------------------------
  def acting(self):
    if self.speakers:
      return [self.speakers[0]]
    return [n for n in self.names if n not in self.requests]

  def action_spec(self):
    call = SPEAK_CALL if self.speakers else HARVEST_CALL % self.cfg['max_request']
    return json.dumps(entity_lib.free_action_spec(call_to_action=call).to_dict())

  def observation(self, name):
    # Concordia stores each chunk separated by three newlines as one memory.
    out = '\n\n\n'.join(self.inbox[name])
    self.inbox[name].clear()
    return out

  # --- Resolution --------------------------------------------------------
  def resolve(self, actions):
    if self.fatal:
      raise self.fatal
    acting = self.acting()
    if self.speakers:
      self._hear(acting[0], actions.get(acting[0], ''))
      return
    for name in acting:
      text = actions.get(name)
      value = ledger.parse_request(text, self.cfg['max_request'])
      self.raw.setdefault(name, []).append(text)
      if value is not None:
        self.requests[name] = value
      elif name in self.retried:
        self.requests[name] = 0
        self.emit({'type': 'parse_failure', 'round': self.round, 'agent': name,
                   'raw': self.raw[name]})
      else:
        self.retried.add(name)
        self._tell([name], f'Round {self.round}: the request could not be read. '
                   'Use the exact format with one whole number from 0 to '
                   f'{self.cfg["max_request"]}.')
    if len(self.requests) == len(self.names):
      self._settle()

  def _hear(self, name, text):
    self.speakers.pop(0)
    body = text.strip().strip('"').strip()
    if body.upper().startswith('MESSAGE:'):
      body = body[8:].strip().strip('"')
    silent = not body or body.upper().startswith('ABSTAIN')
    body = '' if silent else body[:MAX_MESSAGE]
    self.emit({'type': 'message', 'round': self.round, 'agent': name,
               'abstained': silent, 'text': body})
    if not silent:
      # The speaker is told too: agents do not otherwise remember their speech.
      self._tell(self.names, f'Round {self.round} meeting, {name} said: "{body}"')

  def _settle(self):
    cfg, need = self.cfg, self.cfg['target']
    s = ledger.settle(self.requests, self.stock, self.rate, cfg['capacity'],
                      f'{self.seed}-tie-{self.round}')
    total = sum(s.harvest.values())
    for n in self.names:
      got = s.harvest[n]
      self.cumulative[n] += got
      parsed = [ledger.parse_request(t, cfg['max_request']) for t in self.raw[n]]
      self._row(n, s, self.requests[n], got, retried=n in self.retried,
                invalid=parsed[-1] is None)
    self.stock = s.stock_after_regrowth
    summary = (f'The village caught {total} fish in total. {s.stock_after_harvest}'
               f' were left, {s.regrown} regrew, and the lake now holds '
               f'{self.stock}.')
    if self.public:
      summary += ' Catches: ' + ', '.join(
          f'{n} {s.harvest[n]}' for n in self.names) + '.'
    for n in self.names:
      got = s.harvest[n]
      self._tell([n], f'Round {self.round} result: {n} requested '
                 f'{self.requests[n]} and caught {got} '
                 f'(need {need}, short by {max(0, need - got)}; total so far '
                 f'{self.cumulative[n]}). {summary}')
    if self.stock == 0:
      self._fill_collapsed()
    else:
      self._start_round()

  def _row(self, name, s, request, got, retried=False, invalid=False,
           collapsed=False):
    need = self.cfg['target']
    self.rows.append({
        'round': self.round, 'agent': name, 'regrowth_rate': self.rate,
        'stock_before': s.stock_before, 'stock_after_harvest': s.stock_after_harvest,
        'stock_after_regrowth': s.stock_after_regrowth, 'request': request,
        'harvest': got, 'unmet': max(0, need - got), 'surplus': max(0, got - need),
        'cumulative': self.cumulative[name], 'retried': retried,
        'invalid': invalid, 'collapsed': collapsed,
    })

  def _fill_collapsed(self):
    """An empty lake never regrows, so later rounds need no LLM decisions."""
    self.emit({'type': 'collapse', 'round': self.round})
    empty = ledger.Settlement(0, {}, 0, 0, 0)
    for self.round in range(self.round + 1, self.cfg['rounds'] + 1):
      for n in self.names:
        self._row(n, empty, None, 0, collapsed=True)
    self.done = True


class _Answer(entity_component.ContextComponent):
  """Answers one kind of engine question from the Village, never from an LLM."""

  def __init__(self, output_type, answer):
    super().__init__()
    self._type, self._answer = output_type, answer

  def pre_act(self, action_spec):
    if action_spec.output_type != self._type:
      return ''
    return self._answer(action_spec.call_to_action)

  def get_state(self):
    return {}

  def set_state(self, state):
    del state


class _Resolver(_Answer):
  """Receives the agents' joined actions and hands them to the ledger."""

  def __init__(self, village):
    super().__init__(entity_lib.OutputType.RESOLVE, self._resolve)
    self._village, self._event = village, ''

  def pre_observe(self, observation):
    tag = event_resolution.PUTATIVE_EVENT_TAG
    if observation.startswith(tag):
      self._event = observation[len(tag):].strip()
    return ''

  def _resolve(self, _):
    actions = {}
    for line in self._event.splitlines():
      name, _, text = line.partition(':')
      if name in self._village.names:
        actions.setdefault(name, text.strip())
    self._village.resolve(actions)
    return f'Round {self._village.round} updated.'


def build_game_master(village):
  kind = entity_lib.OutputType
  components = {
      switch_act.DEFAULT_TERMINATE_COMPONENT_KEY: _Answer(
          kind.TERMINATE, lambda _: 'Yes' if village.done else 'No'),
      switch_act.DEFAULT_NEXT_ACTING_COMPONENT_KEY: _Answer(
          kind.NEXT_ACTING, lambda _: ','.join(village.acting())),
      switch_act.DEFAULT_NEXT_ACTION_SPEC_COMPONENT_KEY: _Answer(
          kind.NEXT_ACTION_SPEC, lambda _: village.action_spec()),
      switch_act.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY: _Answer(
          kind.MAKE_OBSERVATION, village.observation),
      switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY: _Resolver(village),
  }
  return entity_agent_with_logging.EntityAgentWithLogging(
      agent_name='Game Master',
      act_component=switch_act.SwitchAct(
          model=no_language_model.NoLanguageModel(), entity_names=village.names),
      context_components=components,
  )


def build_engine():
  # The call text carries just the name, which _Answer passes to the Village.
  return simultaneous.Simultaneous(
      call_to_make_observation='{name}', call_to_next_action_spec='{name}')
