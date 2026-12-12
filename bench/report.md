# Plagiarism checker benchmark

Corpus: 336 documents (6 languages). Word-level precision/recall/F1 over all documents; a document counts as detected when at least half of the pasted passage is marked; FNR = 1 - detected; FPR = Denwix-only documents with any match (and with 5% or more).

## Overall

| Engine | Docs | Errors | Precision | Recall | F1 | Detected | FNR | Right source (top 3) | FPR any | FPR ≥5% | Median ms (cached) | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old | 336 | 0 | 99.9 | 41.6 | 58.7 | 46.9 | 53.1 | 61.5 | 0.0 | 0.0 | 143 | 202 |
| a | 334 | 2 | 99.9 | 76.6 | 86.7 | 77.7 | 22.3 | 72.8 | 0.0 | 0.0 | 150 | 178 |
| new | 336 | 0 | 99.9 | 77.1 | 87.0 | 78.1 | 21.9 | 73.3 | 0.0 | 0.0 | 253 | 241 |

## Recall by disguise (word level, %)

| Engine | exact | hidden | look | swap | insert | delete |
|---|---|---|---|---|---|---|
| old | 81.3 | 28.2 | 3.1 | 35.3 | 52.8 | 50.6 |
| a | 83.3 | 80.7 | 73.1 | 67.5 | 79.3 | 74.5 |
| new | 83.3 | 80.7 | 83.3 | 65.3 | 77.1 | 71.4 |

## By language (F1 / detected / FPR any, %)

| Engine | en | es | de | fr | it | ar |
|---|---|---|---|---|---|---|
| old | 61.9 / 43.8 / 0.0 | 66.8 / 54.2 / 0.0 | 62.1 / 54.2 / 0.0 | 59.3 / 50.0 / 0.0 | 38.3 / 29.2 / 0.0 | 58.5 / 50.0 / 0.0 |
| a | 92.8 / 89.6 / 0.0 | 98.0 / 95.8 / 0.0 | 89.2 / 85.4 / 0.0 | 84.6 / 72.9 / 0.0 | 60.2 / 45.8 / 0.0 | 85.2 / 76.6 / 0.0 |
| new | 92.8 / 89.6 / 0.0 | 97.2 / 93.8 / 0.0 | 89.5 / 85.4 / 0.0 | 84.6 / 72.9 / 0.0 | 60.2 / 45.8 / 0.0 | 87.9 / 81.3 / 0.0 |
