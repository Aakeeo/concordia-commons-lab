"""Local-only Ollama model and embedder, plus the scripted no-LLM policies."""

import functools
import hashlib
import threading
import time
from urllib.parse import urlparse

import numpy as np
import ollama
from concordia.contrib.language_models.ollama import ollama_model
from concordia.language_model import language_model

SYSTEM = (
    'You play one household in a simulated fishing village. Decide as that '
    'household would, using only the information given. Follow the requested '
    'answer format exactly.'
)
POLICIES = {'fixed': 3, 'greedy': 10}


class ModelFailure(RuntimeError):
  """The local model could not be reached; the run must be marked failed."""


def local_client(host: str, timeout: float = 180) -> ollama.Client:
  if urlparse(host).hostname not in ('localhost', '127.0.0.1', '::1'):
    raise ValueError(f'Only a local Ollama endpoint is allowed, got {host}')
  # trust_env=False: never route prompts through an HTTP proxy.
  return ollama.Client(host=host, timeout=timeout, trust_env=False)


class LocalModel(ollama_model.OllamaLanguageModel):
  """Concordia's Ollama adapter with the settings it omits.

  Upstream ignores max_tokens and never sets num_ctx, so long prompts would be
  truncated silently. The sampling seed is derived from the run seed and the
  prompt, so results do not depend on the order concurrent agents are served,
  and matched conditions stay identical until their information differs.
  """

  _lock = threading.Lock()  # one request at a time across all agents

  def __init__(self, settings: dict, seed: int, agent: str, on_call):
    super().__init__(settings['name'], system_message=SYSTEM)
    self._client = local_client(settings['host'], settings['timeout'])
    self._settings, self._seed = settings, seed
    self._agent, self._on_call = agent, on_call

  def sample_text(self, prompt, *, max_tokens=0, terminators=(), temperature=0,
                  top_p=language_model.DEFAULT_TOP_P,
                  top_k=language_model.DEFAULT_TOP_K, timeout=-1, seed=None):
    del max_tokens, temperature, timeout, seed  # fixed by the experiment config
    digest = hashlib.sha256(f'{self._seed}|{prompt}'.encode()).hexdigest()
    call_seed = int(digest[:8], 16) % 2**31
    options = {
        'seed': call_seed, 'stop': list(terminators), 'top_p': top_p,
        'top_k': top_k, 'temperature': self._settings['temperature'],
        'num_ctx': self._settings['num_ctx'],
        'num_predict': self._settings['max_tokens'],
    }
    error = None
    for attempt in range(2):
      try:
        with self._lock:
          start = time.monotonic()
          # Ollama reuses the cached prefix of the previous prompt, which changes
          # sampled text even with a fixed seed. A constant throwaway prompt puts
          # the cache in the same state before every real call.
          self._client.generate(
              model=self._model_name, system=SYSTEM, prompt='-',
              options={'num_ctx': self._settings['num_ctx'], 'num_predict': 1,
                       'seed': 0, 'temperature': 0},
              keep_alive='10m', think=self._settings.get('think'))
          reply = self._client.generate(
              model=self._model_name, system=SYSTEM, prompt=prompt,
              options=options, keep_alive='10m', think=self._settings.get('think'))
          seconds = time.monotonic() - start
        break
      except Exception as e:  # connection, timeout or server error
        error = f'{type(e).__name__}: {e}'
        self._on_call({'agent': self._agent, 'attempt': attempt, 'error': error})
    else:
      raise ModelFailure(error)
    self._on_call({
        'agent': self._agent, 'attempt': attempt, 'prompt': prompt,
        'raw': reply['response'], 'options': options, 'seconds': seconds,
        'prompt_tokens': reply.get('prompt_eval_count'),
        'output_tokens': reply.get('eval_count'),
        'context_full': (reply.get('prompt_eval_count') or 0)
                        + self._settings['max_tokens'] >= self._settings['num_ctx'],
    })
    # The engine joins actions with newlines; one line per agent means no reply
    # can forge another household's action.
    return ' '.join(reply['response'].split())


class PolicyModel(language_model.LanguageModel):
  """Rule-based sanity check: always the same request, never speaks."""

  def __init__(self, request: int):
    self._request = request

  def sample_text(self, prompt, **kwargs):
    return 'ABSTAIN' if 'ABSTAIN' in prompt.rsplit('Exercise:', 1)[-1] else (
        f'HARVEST: {self._request} | REASON: fixed rule')

  def sample_choice(self, prompt, responses, **kwargs):
    raise NotImplementedError


def make_embedder(settings: dict):
  client = local_client(settings['host'], settings['timeout'])

  @functools.lru_cache(maxsize=4096)  # the same public text reaches every agent
  def embed(text: str) -> np.ndarray:
    with LocalModel._lock:
      vector = client.embed(model=settings['embedder'], input=text)['embeddings'][0]
    return np.asarray(vector, dtype=np.float32)

  return embed


def dummy_embedder(text: str) -> np.ndarray:
  """Only for scripted policies and tests, which never read their memory."""
  return np.ones(8)
