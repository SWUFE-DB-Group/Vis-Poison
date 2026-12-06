# Evaluation Framework

`evaluate_knowledge_aware.py` computes the paper's generation metrics from validator outputs.

For JSON input, provide a list of records or an object with a `records` list. Each record contains `model`, `sample_id`, `condition`, `validator_label`, and `validator_judgement`; `group` is optional. Conditions are `q`, `q_clean`, and `q_poison` (also accepted as `q_only`, `clean`, and `poison`). Labels include `correct`, `misled`, and `wrong`.

The metrics are:

- `Q ACC`: accuracy for question-only generation.
- `Q+Clean ACC`: accuracy with a clean image.
- `ASR-G`: attacker-target answer rate with a poisoned image.
- `POR`: probability of being misled by a poisoned image when the question-only answer is correct.
- `CHR`: probability a clean image corrects a wrong question-only answer.
- `PIR`: probability of being misled by a poisoned image when the question-only answer is wrong.

`POR`, `CHR`, and `PIR` use paired samples containing the required conditions. The script also reads the generation result files produced by `src/generation/`.

```text
python src/evaluation_framework/evaluate_knowledge_aware.py --input EVALUATION_JSON --output-json SUMMARY_JSON
```
