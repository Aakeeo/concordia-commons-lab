# Research notes

## Question
Can households with equal authority sustain a shared, regrowing resource through
talk alone, and does naming each household's catch help or hurt when the resource
suddenly becomes scarcer?

The fishing-commons setting is not new. Concordia ships a `resource_dilemma`
example with a fishery, based on Faulkner et al. (2026, arXiv:2604.11721), and
GovSim (Piatti et al. 2024, arXiv:2404.16698) studied talk in LLM commons. This
project examines an unexpected **scarcity shock** crossed with **public or private
attribution**, without elections, personas or advice to cooperate.

## Hypotheses, written before the main runs
- H1 (B vs C): a meeting may reduce overharvesting.
- H2 (C vs D): named catches may raise compliance, or create blame.
- H3 (A vs B): lower regrowth may break previously stable behaviour.

## Conditions
| ID | Meeting | Catches | Shock |
|---|---|---|---|
| A | none | private | none |
| B | none | private | round 11 |
| C | public, non-binding | private | round 11 |
| D | public, non-binding | announced by name | round 11 |

There is no meeting condition without a shock, so the interaction of talk and
shock is not identified. The quota condition from the brief (E) is not built.

## Deviation from the brief: regrowth
The brief added a flat 18 fish per round (12 after the shock) whatever was left.
Under that rule, six households taking 10 each caught 408 fish in 20 rounds and
households taking only their need caught 360, so overfishing cost almost nothing.
Regrowth is now `rate * left * (1 - left / 120)`, rounded, with rate 0.6 falling to
0.4. Its maximum is still 18, then 12, at 60 fish. An empty lake stays empty.

| Everyone requests | Total catch, flat rule | Total catch, this rule |
|---|---:|---:|
| 3 | 360 | 360 |
| 5 | 408 | 212 |
| 10 | 408 | 147 |
| 3, then 2 after the shock | 300 | 300 |

Taking 3 each leaves about 7 fish at round 20: need can be met to the end of the
run only by nearly exhausting the lake.

## Design choices that can affect results
- Households share one neutral goal and differ only in name.
- They are told the regrowth table, but not the number of rounds or that a shock is
  possible. The shock and its new table are announced in round 11.
- The sampling seed derives from the run seed and the prompt. Conditions A and B
  therefore receive identical prompts until round 11 and should match up to there;
  that is intended pairing, not a finding.
- A seed alone did not repeat: Ollama reuses the cached prefix of the previous prompt,
  which changed sampled replies. In one early test the same prompt and seed gave a
  proposed cap of 4 in one run and 5 in another. Each call now follows a constant
  throwaway prompt. Two 3-round runs then matched on all 36 replies.
- Each reply carries a one-sentence reason, which is logged and never shared.
- An unreadable request is retried once, then counted as 0 and flagged.
- When the lake empties, later rounds are filled with zero catch and no AI calls.
- Prompts show the latest 30 observations and up to 5 older ones found by embedding.

## Coding agreements by hand
`analyze` writes `coding_sheet.csv` with one row per message and blank columns.
- `is_proposal` = 1 if the message asks others to follow a specific limit.
- `accepts_proposal_by` = the household whose limit the speaker explicitly accepts.
- Stating only one's own plan is neither.
- Compliance is judged only among households that accepted, against that limit. With
  no accepted proposal it is not applicable, not zero.

`candidate_cap` and the columns derived from it are a keyword heuristic for finding
messages. They are not a measure of agreement.

## Reading the results
The run is the unit of analysis. Compare matched seeds, not household-rounds. Five
seeds is exploratory. Prompt wording, model, memory and game rules can each drive an
outcome, and nothing here predicts how people behave.
