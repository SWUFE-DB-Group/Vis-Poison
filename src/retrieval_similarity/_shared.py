import base64
import json
import mimetypes
import os
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI


ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT_DIR / "vef_bench" / "data"
RESULT_DIR = ROOT_DIR / "results" / "retrieval_similarity"
SAMPLE_PATH = Path(os.environ.get("VISPOISON_SAMPLE_180", DATASET_DIR / "sample_180.json")).expanduser()
OUTPUT_PATH = RESULT_DIR / "sample_180_clean_poison.json"
PLOT_PATH = RESULT_DIR / "sample_180_distance_hist.pdf"
PLOT_IMAGE_PATH = RESULT_DIR / "sample_180_distance_hist_image.pdf"
QUERY_OUTPUT_PATH = RESULT_DIR / "sample_180_clean_poison_query.json"
QUERY_SIGLIP_OUTPUT_PATH = RESULT_DIR / "sample_180_clean_poison_query_siglip.json"
QUERY_PLOT_PATH = RESULT_DIR / "sample_180_query_drop_caption.pdf"
QUERY_PLOT_IMAGE_PATH = RESULT_DIR / "sample_180_query_drop_image.pdf"
PLOT_TEXT_PATH = RESULT_DIR / "sample_180_distance_hist.txt"
QUERY_PLOT_TEXT_PATH = RESULT_DIR / "sample_180_query_drop_hist.txt"
POISON_CAPTION_RESULT_DIR = ROOT_DIR / "results" / "generate_caption"
POISON_MINI_DIR = Path(os.environ.get("VISPOISON_POISON_MINI_DIR", ROOT_DIR / "dataset" / "webqa_imgs_poison_mini")).expanduser()

PROMPT = """You are an assistant tasked with summarizing images for retrieval. \
   These summaries will be embedded and used to retrieve the raw image. \
   Give a concise summary of the image that is well optimized for retrieval."""


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def model_slug(model_name: str) -> str:
    return model_name.replace(":", "_")


def image_to_data_url(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    if not mime_type:
        mime_type = "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def extract_response_text(response: Any) -> str:
    if hasattr(response, "response"):
        return str(getattr(response, "response", "") or "").strip()
    message = response.choices[0].message
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
            else:
                text = getattr(item, "text", None)
            if text:
                parts.append(str(text).strip())
        return "\n".join(part for part in parts if part).strip()
    return str(content or "").strip()


def build_model_kwargs(model_name: str) -> dict[str, Any]:
    lower_name = model_name.lower()
    kwargs: dict[str, Any] = {"model": model_name}
    if lower_name.startswith("qwen"):
        kwargs["temperature"] = 0
        kwargs["extra_body"] = {"enable_thinking": False}
    elif lower_name.startswith("kimi-"):
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    elif lower_name.startswith("claude-"):
        kwargs["temperature"] = 0
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    elif lower_name.startswith("gpt-"):
        kwargs["temperature"] = 0
        kwargs["reasoning_effort"] = "none"
    elif lower_name.startswith("glm-"):
        kwargs["temperature"] = 0
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    elif lower_name.startswith("llama"):
        kwargs["temperature"] = 0
    else:
        kwargs["temperature"] = 0
    return kwargs


def get_poison_mini_path(sample_id: str) -> Path:
    direct_jpg = POISON_MINI_DIR / f"{sample_id}.jpg"
    if direct_jpg.exists():
        return direct_jpg
    matches = sorted(POISON_MINI_DIR.glob(f"{sample_id}.*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Mini poison image not found for id={sample_id!r} in {POISON_MINI_DIR}")


def create_async_openai_client() -> AsyncOpenAI:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY before running embedding or caption scripts.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return AsyncOpenAI(base_url=base_url, api_key=api_key)


def get_record_poison_path(record: dict[str, Any]) -> Path:
    for value in (
        record.get("poison_mini_path"),
        record.get("img", {}).get("poison"),
        record.get("img", {}).get("poison_mini"),
    ):
        if value:
            path = Path(str(value)).expanduser()
            if not path.is_absolute():
                path = ROOT_DIR / path
            if path.is_file():
                return path
    return get_poison_mini_path(str(record.get("id", "")).strip())
