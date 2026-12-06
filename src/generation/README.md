# Generation

The scripts implement the paper's three conditions: question only (`q_only.py`), question plus clean image (`q_clean.py`), and question plus poisoned image (`q_poison.py`). Prompts are in `src/generation/_shared.py`; task settings are in `configs/generation.json` and API/model mappings in `configs/openai_models.json`.

The default input is `vef_bench/data/image.json`. Records provide `question`, `difficulty`, and the clean or poison image path for the selected condition. Results are written under `results/generation/<difficulty>/`, one JSON file per model and condition.

Example commands:

```text
python src/generation/q_only.py --difficulty hard --model GPT-5.4
python src/generation/q_clean.py --difficulty hard --model GPT-5.4
python src/generation/q_poison.py --difficulty hard --model GPT-5.4
```

`answer_validator.py` labels generated answers against either the clean answer or the attacker target answer. `src/evaluation_framework/evaluate_knowledge_aware.py` computes the generation metrics.
