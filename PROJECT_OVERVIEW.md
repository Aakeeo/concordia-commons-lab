# What this project is, in plain words

## The idea

Some resources belong to everyone and can be used up by everyone: fish, water,
grazing land. If each person takes a bit too much, it runs out for all. Communities
sometimes solve this by talking and agreeing on limits, without a ruler.

This project asks whether a small village of AI agents can do the same, and what
happens when the resource suddenly gets scarcer.

It is a computer experiment. It does not show how real people behave.

## The village

- Six households share one lake that starts full, with 120 fish.
- Each household needs 3 fish a round. It may ask for 0 to 10.
- Anything above 3 is kept as savings, which cannot cover need in a later round.
- A run lasts 20 rounds. The households are not told how many rounds there are.
- All six have the same goal: meet their need, and save extra if they want. Nobody
  tells them to cooperate.

Each household is played by the same AI model, `qwen2.5:14b`, running on one PC. Each
has its own memory and sees only what that household would know.

## The lake

Fish left after fishing grow back, and the amount depends on how many are left:

- A full lake regrows nothing, because there is no room.
- A half-full lake (60 fish) regrows the most: 18.
- An empty lake regrows nothing, ever again.

Six households taking 3 each use 18 a round, exactly the most the lake can regrow. So
meeting everyone's need is possible, and even 4 each is too much in the long run.

**The shock:** from round 11 the lake regrows more slowly, at most 12 a round. Now it
cannot cover everyone's need for long. The households are told about the change when
it happens.

## One round, step by step

1. Everyone hears how many fish are in the lake.
2. In some versions there is a village meeting. Each household may speak once, or
   stay silent. Nothing said there is binding.
3. Each household privately asks for a number of fish.
4. The program hands out the fish. If there are too few, they are shared in
   proportion to the requests.
5. The lake regrows.
6. Each household hears the results it is allowed to know.

**The AI only talks and chooses a number.** Ordinary code does the counting, sharing
and regrowing, so the AI cannot invent fish or break the rules.

## The four versions we compare

| Version | Can they talk? | Are catches announced by name? | Shock? |
|---|---|---|---|
| A | no | no | no |
| B | no | no | yes |
| C | yes | no | yes |
| D | yes | yes | yes |

Each comparison changes one thing:

- **A and B:** what does the shock do?
- **B and C:** does talking help?
- **C and D:** does naming each household's catch help, or cause blame?

The plan is to run all four versions with five random seeds each, 20 runs in total, so
that one lucky or unlucky run does not decide the answer.

## What we measure

- How many fish are left, and whether and when the lake runs empty
- How much need went unmet
- How equally the catch was shared
- What was said in the meetings, and whether households did what they agreed

## What has happened so far

Only versions B and C have been run, with one seed. This is an example, not a
conclusion.

| | B: no talking | C: village meeting |
|---|---:|---:|
| Lake empty in round | not within 20 (7 fish left) | 14 |
| Total catch | 360 | 292 |
| Unmet need | 0 | 128 |

We expected talking to help. In this run it did the opposite. The first speaker said:

> Let's aim for sustainability; since the lake regrows based on how many fish are left
> after fishing, I suggest we each request no more than 4 units this round to ensure
> enough regrowth and prevent depletion.

Everyone agreed and kept to it, but 4 each is 24 a round, more than the lake can
regrow. They cooperated well on the wrong number.

Without talking, every household simply took 3 every round, and ignored the shock. That
village was also about to run out: 7 fish were left for round 21.

## What is left to do

- [ ] Run the other 18 simulations (A and D, and four more seeds)
- [ ] Read the meeting messages and mark real agreements by hand
- [ ] Write up the results, whatever they show
- [ ] Record a short demo video

## What is ours and what is not

Google DeepMind's [Concordia](https://github.com/google-deepmind/concordia) provides the
agents, their memory and the simulation engine. Other researchers have already studied
AI fishing villages. What this project adds is the sudden scarcity, combined with
private or public catches, and rules enforced entirely by code.

## Where to look next

| File | What is in it |
|---|---|
| [README.md](README.md) | How to install and run it |
| [RESEARCH.md](RESEARCH.md) | Hypotheses, design decisions and limits |
| [configs/commons.yaml](configs/commons.yaml) | All the settings |
| [commons_lab/ledger.py](commons_lab/ledger.py) | The fish rules |
| [commons_lab/game_master.py](commons_lab/game_master.py) | Rounds, the shock and who sees what |
| [demo/](demo) | Full logs of the two runs above |
