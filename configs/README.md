# Configs

Task settings are stored in JSON files. API endpoint and model mappings go in `configs/openai_models.json`:

```json
{
  "openai": {
    "base_url": "https://your-api-endpoint/v1",
    "api_key": "your-api-key",
    "timeout": 300
  },
  "default_model_name": "GPT-5.4",
  "models": {
    "GPT-5.4": "provider-model-tag"
  }
}
```

`models` maps the model names used by the scripts to provider-specific tags. Add entries for the models used in an experiment.
