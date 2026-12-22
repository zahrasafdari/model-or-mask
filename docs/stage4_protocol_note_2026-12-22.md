# Stage 4 protocol: dated note (2026-12-22)

**This note changes no analysis, threshold or answer.** It corrects a description in
`docs/stage4_protocol.md`. That file is frozen and hashed in `configs/stage4.frozen.json`, so it is left
unchanged.

## What the protocol says, and what the code does

- **The protocol** (section "Data") describes the evaluation people as those "in that seed's test split who
  were **never used** in any Stage 3 / 3b test evaluation".
- **The code** (`scripts/run_stage4.py`, `choose_eval_images`) excludes only the people of **that seed's own**
  Stage 3 / 3b test subset.
- **Why this matters:** the identity splits differ across seeds. A person can therefore be in several seeds'
  Stage 4 sets, and can have been tested in Stage 3 / 3b under another seed's models.

For each seed's models the evaluation people are still new. They were never in that seed's training,
gate-fitting or validation data (they belong to its test split), and never in its Stage 3 / 3b test evaluation.
Across seeds, however, "never used" is too strong.

## Counts

Computed by `scripts/posthoc_stage4_overlap.py` → `results/posthoc_stage4_overlap.json`. The subsets are
checked against the frozen hashes.

| quantity | value |
|---|---|
| image–seed pairs | 10,326 |
| distinct images | 9,020 |
| person–seed pairs (the "2,419 people" of earlier write-ups) | 2,419 |
| distinct people | 1,965 |
| people tested in Stage 3 / 3b under another seed's models | 907 |
| image–seed pairs already scored in another seed's Stage 3 / 3b test | 979 |
| people never in any seed's Stage 3 / 3b test | 1,058 |

## Sensitivity re-analysis (exploratory)

The frozen analysis (`scripts/analyze_stage4.py`, same bootstrap streams) was re-run restricted to the 1,058
people never in any seed's Stage 3 / 3b test set.

| seed | people / images | H1 gap [95% CI] | H2 share | H3 share [95% CI] |
|---|---|---|---|---|
| 1 | 219 / 899 | +11.0 [+8.5, +15.0] YES | 0.14 NO | 0.66 [0.604, 0.739] YES |
| 2 | 236 / 927 | +15.4 [+12.4, +18.6] YES | 0.23 NO | 0.54 [0.490, 0.606] NO |
| 3 | 237 / 933 | +11.2 [+6.6, +12.9] YES | 0.34 NO | 0.62 [0.559, 0.687] YES |
| 4 | 233 / 930 | +16.0 [+14.4, +18.0] YES | 0.31 NO | 0.33 [0.304, 0.358] NO |
| 5 | 232 / 931 | +12.1 [+9.6, +15.9] YES | 0.30 NO | 0.39 [0.366, 0.423] NO |
| 6 | 215 / 846 | +18.5 [+14.0, +19.7] YES | 0.28 NO | 0.44 [0.405, 0.478] NO |

Every H1–H3 answer matches the confirmatory one: H1 YES in all seeds, H2 NO in all seeds, and H3 YES only in
seeds 1 and 3.

## Wording used from now on

- "People on whom the tested models had never been evaluated."
- "2,419 person–seed pairs (1,965 distinct people)."
- Not "never-used people".
