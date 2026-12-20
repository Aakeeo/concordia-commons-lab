"""Household agents assembled from Concordia components."""

from concordia.agents import entity_agent_with_logging
from concordia.associative_memory import basic_associative_memory
from concordia.components import agent as parts
from concordia.components.agent import action_spec_ignored, concat_act_component
from concordia.components.agent import memory as memory_lib

NAMES = (
    'Alder', 'Birch', 'Cedar', 'Hazel', 'Maple', 'Rowan', 'Aspen', 'Willow',
    'Linden', 'Juniper', 'Laurel', 'Sorrel', 'Bramble', 'Clover', 'Fennel',
    'Heather', 'Ivy', 'Myrtle', 'Olive', 'Poppy', 'Reed', 'Sage', 'Thistle',
    'Yarrow',
)
MEMORY_QUERY = 'Proposals and agreements about how much fish each household takes'


class OlderRelevantMemories(action_spec_ignored.ActionSpecIgnored):
  """Embedding retrieval over observations too old for the recent window."""

  def __init__(self, recent: int, count: int):
    super().__init__('Relevant older memories')
    self._recent, self._count = recent, count

  def _make_pre_act_value(self) -> str:
    memory = self.get_entity().get_component(
        memory_lib.DEFAULT_MEMORY_COMPONENT_KEY,
        type_=memory_lib.AssociativeMemory)
    recent = set(memory.retrieve_recent(limit=self._recent))
    found = memory.retrieve_associative(
        MEMORY_QUERY, limit=self._recent + self._count)
    older = [m for m in found if m not in recent][: self._count]
    return '\n'.join(older) if older else '(none)'

  def get_state(self):
    return {}

  def set_state(self, state):
    del state


def build_household(name, instructions, model, embedder, recent, relevant):
  bank = basic_associative_memory.AssociativeMemoryBank(sentence_embedder=embedder)
  components = {
      'instructions': parts.constant.Constant(
          state=instructions, pre_act_label='Situation'),
      'observation_to_memory': parts.observation.ObservationToMemory(),
      'older': OlderRelevantMemories(recent, relevant),
      'recent': parts.observation.LastNObservations(history_length=recent),
      memory_lib.DEFAULT_MEMORY_COMPONENT_KEY: memory_lib.AssociativeMemory(
          memory_bank=bank),
  }
  return entity_agent_with_logging.EntityAgentWithLogging(
      agent_name=name,
      act_component=concat_act_component.ConcatActComponent(
          model=model, component_order=list(components),
          prefix_entity_name=False),
      context_components=components,
  )
