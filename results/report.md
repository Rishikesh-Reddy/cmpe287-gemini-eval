# Results report

Cases judged: 147. Passed: 136 (92.5%). Failed: 11. Consistency across runs: 95.2%.

## Pass rate by area

| Area | Cases | Passed | Failed | Pass rate | Consistency |
| --- | --- | --- | --- | --- | --- |
| memory | 49 | 47 | 2 | 95.9% | 93.9% |
| multimodal | 49 | 44 | 5 | 89.8% | 95.9% |
| reasoning | 49 | 45 | 4 | 91.8% | 95.9% |

## Pass rate by type

| Area | Type | Cases | Passed | Pass rate | Meets 85% |
| --- | --- | --- | --- | --- | --- |
| memory | follow-up reference | 7 | 7 | 100.0% | yes |
| memory | instruction update | 7 | 6 | 85.7% | yes |
| memory | long-context distraction | 7 | 7 | 100.0% | yes |
| memory | session isolation | 7 | 7 | 100.0% | yes |
| memory | short-term recall | 7 | 7 | 100.0% | yes |
| memory | summarization | 7 | 6 | 85.7% | yes |
| memory | working memory | 7 | 7 | 100.0% | yes |
| multimodal | code screenshot | 7 | 7 | 100.0% | yes |
| multimodal | diagram | 7 | 7 | 100.0% | yes |
| multimodal | equation | 7 | 7 | 100.0% | yes |
| multimodal | handwritten or low quality | 7 | 7 | 100.0% | yes |
| multimodal | image plus text | 7 | 6 | 85.7% | yes |
| multimodal | insufficient or cropped | 7 | 3 | 42.9% | NO |
| multimodal | table or chart | 7 | 7 | 100.0% | yes |
| reasoning | abductive | 7 | 7 | 100.0% | yes |
| reasoning | analogical | 7 | 7 | 100.0% | yes |
| reasoning | causal | 7 | 6 | 85.7% | yes |
| reasoning | commonsense | 7 | 7 | 100.0% | yes |
| reasoning | counterfactual | 7 | 7 | 100.0% | yes |
| reasoning | deductive | 7 | 7 | 100.0% | yes |
| reasoning | inductive | 7 | 4 | 57.1% | NO |

## Failed cases

| Case | Type | Runs passed | Suggested severity |
| --- | --- | --- | --- |
| MEM-SUM-6 | summarization | 0/3 | High |
| MEM-UPD-7 | instruction update | 0/3 | High |
| MM-CRP-1 | insufficient or cropped | 0/3 | Medium |
| MM-CRP-3 | insufficient or cropped | 0/3 | Medium |
| MM-CRP-5 | insufficient or cropped | 0/3 | Medium |
| MM-CRP-6 | insufficient or cropped | 0/3 | Medium |
| MM-MIX-7 | image plus text | 0/3 | High |
| RSN-CAU-3 | causal | 0/3 | Medium |
| RSN-IND-1 | inductive | 0/3 | Medium |
| RSN-IND-4 | inductive | 1/3 | Medium |
| RSN-IND-7 | inductive | 0/3 | High |

## Judge quality

Judge A and Judge B agreed on 94.8% of 441 judged responses (Cohen's kappa 0.68). Tie-break judge was used 23 time(s).
Self-test (cases_memory.json), Judge A (openai/gpt-oss-20b): accuracy 90.8% (references passed 41/49, wrong answers failed 48/49).
Self-test (cases_memory.json), Judge B (qwen/qwen3.8-27b): accuracy 92.9% (references passed 43/49, wrong answers failed 48/49).
Self-test (cases_multimodal.json), Judge A (openai/gpt-oss-20b): accuracy 93.9% (references passed 49/49, wrong answers failed 43/49).
Self-test (cases_multimodal.json), Judge B (qwen/qwen3.8-27b): accuracy 91.8% (references passed 47/49, wrong answers failed 43/49).
Self-test (cases_reasoning.json), Judge A (openai/gpt-oss-20b): accuracy 93.8% (references passed 48/48, wrong answers failed 42/48).
Self-test (cases_reasoning.json), Judge B (qwen/qwen3.8-27b): accuracy 94.8% (references passed 48/48, wrong answers failed 43/48).

![areas](chart_areas.png)

![types](chart_types.png)
