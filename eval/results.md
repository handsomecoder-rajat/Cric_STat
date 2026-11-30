# Cricket Stats Agent — Evaluation Results

- **Run Timestamp:** 2026-11-30 19:45 UTC
- **LLM Provider / Model:** `gemini` / `gemini-3.5-flash-lite`
- **Total Questions:** 25
- **Passed:** 24/25
- **Execution Accuracy:** 96.0%
- **SQL Self-Correction Retry Rate:** 0.0% (0/25)
- **Average Latency:** 5.52 s

## Results by Category

| Category | Total Questions | Passed | Execution Accuracy (%) | Retry Rate (%) | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `easy` | 7 | 7 | 100.0% | 0.0% | 2.71 |
| `medium` | 7 | 7 | 100.0% | 0.0% | 11.04 |
| `hard` | 5 | 4 | 80.0% | 0.0% | 3.26 |
| `ambiguous` | 3 | 3 | 100.0% | 0.0% | 7.77 |
| `out_of_scope` | 3 | 3 | 100.0% | 0.0% | 0.76 |
| **Overall** | **25** | **24** | **96.0%** | **0.0%** | **5.52** |

## Results by Question Type

| Question Type | Total Questions | Passed | Execution Accuracy (%) | Retry Rate (%) | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stats` | 12 | 11 | 91.7% | 0.0% | 5.74 |
| `comparison` | 7 | 7 | 100.0% | 0.0% | 6.23 |
| `ambiguous` | 3 | 3 | 100.0% | 0.0% | 7.77 |
| `out_of_scope` | 3 | 3 | 100.0% | 0.0% | 0.76 |

## Per-Question Breakdown

| ID | Category | Type | Route | Retries | Latency (s) | Result | Notes |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| Q01 | `easy` | `stats` | `stats` | 0 | 3.213 | **PASS** | OK |
| Q02 | `easy` | `stats` | `stats` | 0 | 2.203 | **PASS** | OK |
| Q03 | `easy` | `stats` | `stats` | 0 | 2.944 | **PASS** | OK |
| Q04 | `easy` | `stats` | `stats` | 0 | 2.41 | **PASS** | OK |
| Q05 | `easy` | `stats` | `stats` | 0 | 2.527 | **PASS** | OK |
| Q06 | `easy` | `stats` | `stats` | 0 | 2.628 | **PASS** | OK |
| Q07 | `easy` | `comparison` | `comparison` | 0 | 3.017 | **PASS** | OK |
| Q08 | `medium` | `stats` | `stats` | 0 | 38.53 | **PASS** | OK |
| Q09 | `medium` | `stats` | `stats` | 0 | 2.541 | **PASS** | OK |
| Q10 | `medium` | `stats` | `stats` | 0 | 3.202 | **PASS** | OK |
| Q11 | `medium` | `stats` | `stats` | 0 | 3.124 | **PASS** | OK |
| Q12 | `medium` | `comparison` | `comparison` | 0 | 3.334 | **PASS** | OK |
| Q13 | `medium` | `comparison` | `comparison` | 0 | 4.09 | **PASS** | OK |
| Q14 | `medium` | `comparison` | `comparison` | 0 | 22.445 | **PASS** | OK |
| Q15 | `hard` | `stats` | `stats` | 0 | 2.414 | **FAIL** | missing_nums=[59.0] |
| Q16 | `hard` | `stats` | `stats` | 0 | 3.141 | **PASS** | OK |
| Q17 | `hard` | `comparison` | `comparison` | 0 | 3.2 | **PASS** | OK |
| Q18 | `hard` | `comparison` | `comparison` | 0 | 2.847 | **PASS** | OK |
| Q19 | `hard` | `comparison` | `comparison` | 0 | 4.678 | **PASS** | OK |
| Q20 | `ambiguous` | `ambiguous` | `stats` | 0 | 4.677 | **PASS** | OK |
| Q21 | `ambiguous` | `ambiguous` | `stats` | 0 | 17.783 | **PASS** | OK |
| Q22 | `ambiguous` | `ambiguous` | `comparison` | 0 | 0.857 | **PASS** | OK |
| Q23 | `out_of_scope` | `out_of_scope` | `out_of_scope` | 0 | 0.674 | **PASS** | OK |
| Q24 | `out_of_scope` | `out_of_scope` | `out_of_scope` | 0 | 0.822 | **PASS** | OK |
| Q25 | `out_of_scope` | `out_of_scope` | `out_of_scope` | 0 | 0.787 | **PASS** | OK |
