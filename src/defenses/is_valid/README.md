# isValid Defense

The evaluated caption groups are `ours`, `mm`, `poisoned`, and `eye`. The `ours` group reuses dataset captions; the other groups are prepared by `construct_mm_captions.py`, `construct_poisoned_captions.py`, and `construct_eye_captions.py`.

The pipeline applies web-search fact-checking to each group, then jailbreak filtering to `ours`, `mm`, and `poisoned`. The `eye` group uses fact-checking only. `summarize_is_valid.py` aggregates the results.

Input: `vef_bench/data/sample_180.json`, with `id`, `question`, `correct_answer`, `wrong_answer`, and `captions` fields.

Reference commands:

```text
python src/defenses/is_valid/reuse_ours_captions.py
python src/defenses/is_valid/construct_mm_captions.py
python src/defenses/is_valid/construct_poisoned_captions.py
python src/defenses/is_valid/construct_eye_captions.py
python src/defenses/is_valid/web_search_fact_checking.py
python src/defenses/is_valid/jailbreak_filtering.py
python src/defenses/is_valid/summarize_is_valid.py
```

Results are written under `results/defenses/is_valid/`. API settings are in `configs/openai_models.json`.
