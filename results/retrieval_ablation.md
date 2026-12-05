# Retrieval ablation (family-level Hit@3, zero provider calls)

## eval set (40 queries)

| config | en | ne_deva | ne_latin | mixed | Hit@3 | MRR |
|---|---|---|---|---|---|---|
| A. raw words (baseline-style) | 13/15 | 6/12 | 6/10 | 3/3 | 70.0% | 0.672 |
| B. + phonetic keys (cross-script) | 13/15 | 8/12 | 7/10 | 3/3 | 77.5% | 0.717 |
| C. + concept lexicon | 15/15 | 12/12 | 10/10 | 3/3 | 100.0% | 0.863 |
| D. + title boost (shipped) | 15/15 | 12/12 | 10/10 | 3/3 | 100.0% | 0.875 |

Misses with the shipped config:

- none

## held-out (32 queries)

| config | en | ne_deva | ne_latin | mixed | Hit@3 | MRR |
|---|---|---|---|---|---|---|
| A. raw words (baseline-style) | 5/6 | 4/9 | 9/15 | 1/2 | 59.4% | 0.565 |
| B. + phonetic keys (cross-script) | 5/6 | 7/9 | 10/15 | 1/2 | 71.9% | 0.710 |
| C. + concept lexicon | 6/6 | 9/9 | 15/15 | 2/2 | 100.0% | 0.865 |
| D. + title boost (shipped) | 6/6 | 9/9 | 15/15 | 2/2 | 100.0% | 0.880 |

Misses with the shipped config:

- none

