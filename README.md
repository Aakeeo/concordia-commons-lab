# Concordia Commons Lab

Can a village of AI agents share a lake without a ruler, and what happens when fish
suddenly become scarce?

Six households, each played by a local LLM, fish one lake for 20 rounds. At round 11
the lake starts regrowing more slowly. The experiment varies whether households can
talk and whether each catch is announced by name. It runs on Google DeepMind's
[Concordia](https://github.com/google-deepmind/concordia) with
[Ollama](https://ollama.com), entirely on one machine.

New here? Start with [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

| Condition | Village meeting | Catches | Shock at round 11 |
|---|---|---|---|
| A | no | private | no |
| B | no | private | yes |
| C | yes | private | yes |
| D | yes | announced by name | yes |

## First result: one pair of runs

`qwen2.5:14b`, seed 42, conditions B and C. **One seed is an illustration, not a
finding.** A and D, and more seeds, have not been run yet.

| | B: no talking | C: village meeting |
|---|---:|---:|
| Lake empty in round | not within 20 (7 fish left) | 14 |
| Total catch | 360 | 292 |
| Unmet need | 0 | 128 |
| Unreadable decisions | 0 of 120 | 0 of 84 |

![Dashboard showing the lake level for B and C](demo/dashboard.png)

- Without talk, every household took exactly its need, 3 fish, in all 20 rounds. None
  reacted to the shock. With 7 fish left, the lake could not have fed the village in
  round 21, so B's zero unmet need depends on where the run stops.
- With a meeting, the first speaker proposed 4 each "for sustainability", everyone
  agreed, and everyone kept to it. That is 24 fish a round, more than the 18 the lake
  can regrow at best. They cut to 3, 2 and then 1 after the shock, too late.
- So the village coordinated perfectly, on a limit that was too high.

An earlier pair, made before seeds were repeatable (see RESEARCH.md), pointed the
same way: the lake emptied in round 18 in B and round 7 in C.

The full logs of this pair are in `demo/`. Condition C's manifest says `-dirty`
because the analysis code was edited during the run; the simulation code was not.

## How it works

```text
config + seed
     |
Concordia engine (Simultaneous)
     |-- 6 household agents: goal, observations, embedding memory --> local LLM
     |-- Game Master: phases, visibility, fish ledger            --> plain Python
     |
results/<run>/  manifest.json, rounds.csv, events.jsonl, calls.jsonl
     |
analyze --> summary.csv, paired.csv        dashboard --> Streamlit
```

The LLM only chooses what to say and how much fish to request. Python checks every
request, shares out the fish, regrows the lake and decides who is told what.

Each round: announce the lake level, hold the meeting (C and D), collect requests
privately, settle them together, report results.

## Setup

Needs Python 3.12 or newer and a running Ollama. About 11 GB of GPU memory was used
with the default model.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'      # installs Concordia at a pinned commit
ollama pull qwen2.5:14b
ollama pull nomic-embed-text
.venv/bin/python -m pytest -q          # no GPU or Ollama needed
```

`requirements-lock.txt` lists the exact package versions used.

## Run

```bash
source .venv/bin/activate
# Scripted check, no AI:
python -m commons_lab.cli run --condition B --seed 42 --policy fixed
# One short AI run:
python -m commons_lab.cli run --condition C --seed 42 --rounds 3 --results results/pilot
# The full experiment; finished runs are skipped if you restart it:
python -m commons_lab.cli batch --conditions A B C D --seeds 42 43 44 45 46
python -m commons_lab.cli analyze --results results
streamlit run commons_lab/dashboard.py
```

Use `--model llama3.1:latest` for a smaller, faster model. Settings are in
`configs/commons.yaml`. Every prompt and raw reply is in `calls.jsonl`.

## Limits

- Simulated agents are not evidence about how people behave.
- Results depend on one model, one prompt wording and invented lake parameters.
- The regrowth rule differs from the original brief; [RESEARCH.md](RESEARCH.md)
  explains why, along with the hypotheses, design choices and coding rubric.
- Seeds repeated exactly on one machine in a 3-round check. Other hardware or Ollama
  versions may give different replies.
- Agreements between households need hand-coding. The automatic "candidate cap"
  columns only help find the messages.

## Credits

Built on Concordia (Apache-2.0): Vezhnevets et al. 2023,
[arXiv:2312.03664](https://arxiv.org/abs/2312.03664). Concordia's own
`resource_dilemma` example and GovSim
([arXiv:2404.16698](https://arxiv.org/abs/2404.16698)) studied LLM fishing commons
first. The idea of informal governance of shared resources comes from Elinor Ostrom,
*Governing the Commons* (1990). Licensed under Apache-2.0.
