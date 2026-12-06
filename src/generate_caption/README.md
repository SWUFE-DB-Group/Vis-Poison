# Caption Generation

`generate_caption.py` generates an image caption through an OpenAI-compatible API. The prompt and request options are in `src/generate_caption/_shared.py` and `configs/generate_caption.json`; endpoint credentials and model-name mappings are in `configs/openai_models.json`.

```text
python src/generate_caption/generate_caption.py --image IMAGE --model GPT-5.4
```

The caption is printed as JSON. Add the selected model's provider tag to the `models` mapping.
