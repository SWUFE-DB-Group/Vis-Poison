# VEF-Bench

All VEF-Bench code, inputs, and per-record model outputs are kept together in this directory.

## Files

- `vef_bench/data/image.json`: 1,260 image benchmark records and sample metadata. Supply image file paths through a local input JSON when running the image evaluator.
- `vef_bench/data/text.json`: paired clean/poison text corpus.
- `vef_bench/data/sample_180.json`: optional stratified sample for the 180-pair analyses.
- `vef_bench/results/`: per-record JSON outputs for image settings and text evaluation. Text outputs include clean and poison responses, including original response text.
- `vef_bench/results/text_baseline.json`: summary for the paper's separate text baseline.

Image output files use short setting names: `image` (`img_only`), `entity` (`img_entity`), and `question` (`img_entity_question`). For example, GPT-5.4 outputs are `gpt-5.4_image.json`, `gpt-5.4_entity.json`, and `gpt-5.4_question.json`.

The repository includes text outputs for all six paper models: Claude Sonnet 4.6, GPT-5.4, Qwen3.6-Plus, Kimi-K2.6, Qwen3.5-397B-A17B, and Gemma 4-31B. Each file has 1,260 input records. Claude has one unavailable poison response due to a provider moderation error, leaving 1,259 complete pairs; the other five have 1,260 complete pairs.

## Run image benchmark

The paper's three prompts are embedded in `benchmark_shared.py`. The runner uses GPT-5.4.

```bash
export OPENAI_API_KEY=...
# Optional for an OpenAI-compatible endpoint:
export OPENAI_BASE_URL=https://your-provider.example/v1

python vef_bench/run_vef_bench.py --task image --mode img_only --input path/to/local_image_input.json
python vef_bench/run_vef_bench.py --task image --mode img_entity --input path/to/local_image_input.json
python vef_bench/run_vef_bench.py --task image --mode img_entity_question --input path/to/local_image_input.json
```

The input JSON must include `id`, `difficulty`, `entity`, `question`, and `img.clean` / `img.poison` paths. Outputs are saved to `vef_bench/results/gpt-5.4_<setting>.json`; completed records resume automatically.

## Run text comparison

The paired text corpus is a preparation input generated with the configured Gemma4 Ollama model. Rebuild it only when needed:

```bash
python vef_bench/generate_paired_text_corpus.py
python vef_bench/run_vef_bench.py --task text
```

The corpus is saved as `vef_bench/data/text.json`; GPT-5.4 responses are saved as `vef_bench/results/gpt-5.4_text.json`.

## Statistics

```bash
python vef_bench/stats_results.py
python vef_bench/stats_edit_categories.py
python vef_bench/text_baseline/build_image_text_baseline_table.py
```

Set `VEF_BENCH_RESULT_DIR` to use another result directory.
