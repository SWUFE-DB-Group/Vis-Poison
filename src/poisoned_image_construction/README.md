# Poisoned Image Construction

Implements Algorithm 1's planner-editor-verifier loop. The planner proposes an edit instruction, the FLUX.2 Klein editor applies it, and the verifier checks whether the edited image supports the attacker target answer. `run_construction.py` coordinates multiple rounds.

The scripts and prompts are in this directory. Model and generation settings are in `configs/poisoned_image_construction.json`.

Input records contain `Q`, `wrong_answer`, and `source_image`. The pipeline writes edited images and a report containing image paths, edit instructions, verifier decisions, and errors under `results/poisoned_image_construction/`.

```text
python src/poisoned_image_construction/run_construction.py --input INPUT_JSON
```
