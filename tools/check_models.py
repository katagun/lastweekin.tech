"""Check each publication model chain against the catalogue it actually uses."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import requests

from lastweekintech.config import Config, get_config
from lastweekintech.evidence import MAX_EDITORIAL_ATTEMPTS
from lastweekintech.summarizer import HUGGINGFACE_BASE_URL, OPENROUTER_BASE_URL

CATALOGUE_URLS = {
    "OpenRouter": f"{OPENROUTER_BASE_URL}/models",
    "Hugging Face": f"{HUGGINGFACE_BASE_URL}/models",
}
TIMEOUT = 15


def available_model_ids(provider: str) -> set[str]:
    """Read the public chat model catalogue, including Hugging Face routing aliases."""
    response = requests.get(CATALOGUE_URLS[provider], timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list) or not models:
        raise ValueError("Unexpected model catalogue response")
    ids = set()
    for entry in models:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise ValueError("Unexpected model catalogue entry")
        model = entry["id"]
        ids.add(model)
        if provider == "Hugging Face":
            ids.update(f"{model}:{mode}" for mode in ("fastest", "cheapest"))
            ids.update(
                f"{model}:{route['provider']}"
                for route in entry.get("providers") or []
                if isinstance(route, dict)
                and route.get("status") == "live"
                and isinstance(route.get("provider"), str)
            )
    return ids


def configured_chains(config: Config) -> dict[str, list[tuple[str, str]]]:
    """Return the model and actual provider for each enabled publishing stage."""
    summarizer = config.summarizer
    hf_models = set(summarizer.huggingface_models)
    chains = {
        "Weekly summarizer": [
            ("Hugging Face" if model in hf_models else "OpenRouter", model)
            for model in [summarizer.model_name, *summarizer.fallback_models]
        ],
    }
    for name, settings in (
        ("Weekly editor", config.editor),
        ("AI Daily briefer", config.ai_daily.briefing),
    ):
        enabled = config.editor.enabled if name == "Weekly editor" else config.ai_daily.enabled
        if enabled:
            chains[name] = [
                ("OpenRouter", model) for model in [settings.model_name, *settings.fallback_models]
            ]
            if settings.repair_models:
                models = dict.fromkeys(settings.repair_models)
                chains[f"{name} repair"] = [
                    ("OpenRouter", model) for model in list(models)[:MAX_EDITORIAL_ATTEMPTS]
                ]
    if config.editor.enabled and config.editor.review_model:
        chains["Weekly review"] = [("OpenRouter", config.editor.review_model)]
    if config.ai_daily.enabled and config.ai_daily.briefing.review_model:
        chains["AI Daily review"] = [("OpenRouter", config.ai_daily.briefing.review_model)]
    return chains


def check(config: Config) -> int:
    chains = configured_chains(config)
    providers = {provider for chain in chains.values() for provider, _ in chain}
    catalogues: dict[str, set[str] | None] = {}
    for provider in sorted(providers):
        try:
            catalogues[provider] = available_model_ids(provider)
        except (OSError, TypeError, ValueError) as exc:
            print(f"{provider} catalogue unavailable ({type(exc).__name__})", file=sys.stderr)
            catalogues[provider] = None

    missing = broken = unknown = False
    for name, chain in chains.items():
        print(name)
        running = unresolved = False
        for provider, model in chain:
            catalogue = catalogues[provider]
            if provider == "Hugging Face" and not config.summarizer.hf_token:
                status = "disabled (HF_TOKEN missing)"
                missing = True
            elif catalogue is None:
                unresolved = True
                unknown = True
                status = "unknown"
            elif model not in catalogue:
                status = "missing"
                missing = True
            else:
                status = "available"
                running = True
            print(f"  {status}: {provider} / {model}")
        if not running and not unresolved:
            print(f"  {name} has no runnable model.")
            broken = True
    if broken:
        return 3
    if unknown:
        return 2
    return int(missing)


def main() -> int:
    return check(get_config())


if __name__ == "__main__":
    raise SystemExit(main())
