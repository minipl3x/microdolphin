import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"Failed to load config from {config_path}: {e}")
        return {}


def get_cot_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    config = load_config(config_path)
    return config.get("cot_generation", {})


def get_ai_provider_config(
    provider: Optional[str] = None, config_path: str = "config.yaml"
) -> Dict[str, Any]:
    cot_config = get_cot_config(config_path)
    ai_config = cot_config.get("ai_provider", {})

    if provider is None:
        provider = ai_config.get("default", "ollama")

    provider_config = ai_config.get(provider, {})

    if "api_key_env" in provider_config:
        api_key_env = provider_config["api_key_env"]
        api_key = os.getenv(api_key_env)
        if api_key:
            provider_config["api_key"] = api_key

    return provider_config


def get_generation_params(config_path: str = "config.yaml") -> Dict[str, Any]:
    cot_config = get_cot_config(config_path)
    return cot_config.get("generation", {})


def get_web_scraping_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    cot_config = get_cot_config(config_path)
    return cot_config.get("web_scraping", {})


def get_topics(
    domain: Optional[str] = None, config_path: str = "config.yaml"
) -> List[str]:
    cot_config = get_cot_config(config_path)
    topics_config = cot_config.get("topics", {})

    if domain is None:
        all_topics = []
        for domain_topics in topics_config.values():
            if isinstance(domain_topics, list):
                all_topics.extend(domain_topics)
        return all_topics

    return topics_config.get(domain, [])


def get_wikipedia_articles(config_path: str = "config.yaml") -> List[str]:
    cot_config = get_cot_config(config_path)
    return cot_config.get("wikipedia_articles", [])


def get_documentation_urls(config_path: str = "config.yaml") -> Dict[str, str]:
    cot_config = get_cot_config(config_path)
    return cot_config.get("documentation_urls", {})


def get_github_repos(config_path: str = "config.yaml") -> List[Dict[str, Any]]:
    cot_config = get_cot_config(config_path)
    return cot_config.get("github_repos", [])


def get_output_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    cot_config = get_cot_config(config_path)
    output_config = cot_config.get("output", {})

    output_dir = output_config.get("directory", "output/cot_generated/")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    return output_config


def get_batch_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    cot_config = get_cot_config(config_path)
    return cot_config.get("batch", {})


def build_output_filename(
    domain: str, provider: str = "ollama", config_path: str = "config.yaml"
) -> str:
    from datetime import datetime

    output_config = get_output_config(config_path)
    pattern = output_config.get("naming_pattern", "{domain}_{timestamp}_cot.yaml")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = pattern.format(
        domain=domain.replace(" ", "_").replace("/", "_"),
        timestamp=timestamp,
        provider=provider,
    )

    output_dir = output_config.get("directory", "output/cot_generated/")
    return os.path.join(output_dir, filename)


def create_ai_generator_from_config(
    provider: Optional[str] = None, config_path: str = "config.yaml"
):
    from ai_generator import AICoTGenerator

    provider_config = get_ai_provider_config(provider, config_path)
    cot_config = get_cot_config(config_path)
    default_provider = cot_config.get("ai_provider", {}).get("default", "ollama")

    if provider is None:
        provider = default_provider

    gen_params = get_generation_params(config_path)

    kwargs = {
        "provider": provider,
        "temperature": gen_params.get("temperature", 0.7),
        "max_tokens": gen_params.get("max_tokens", 2000),
    }

    if "model" in provider_config:
        kwargs["model"] = provider_config["model"]

    if "api_key" in provider_config:
        kwargs["api_key"] = provider_config["api_key"]

    return AICoTGenerator(**kwargs)


def create_web_scraper_from_config(
    provider: Optional[str] = None, config_path: str = "config.yaml"
):
    from web_scraper import WebScraperCoTGenerator

    provider_config = get_ai_provider_config(provider, config_path)
    cot_config = get_cot_config(config_path)
    default_provider = cot_config.get("ai_provider", {}).get("default", "ollama")

    if provider is None:
        provider = default_provider

    web_config = get_web_scraping_config(config_path)

    kwargs = {
        "ai_provider": provider,
        "user_agent": web_config.get("user_agent", "Mozilla/5.0"),
    }

    if "model" in provider_config:
        kwargs["ai_model"] = provider_config["model"]

    return WebScraperCoTGenerator(**kwargs)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    config_path = "../config.yaml"

    print("=== CoT Configuration ===")
    cot_config = get_cot_config(config_path)
    print(f"Default provider: {cot_config.get('ai_provider', {}).get('default')}")

    print("\n=== Topics ===")
    math_topics = get_topics("mathematics", config_path)
    print(f"Mathematics: {math_topics}")

    print("\n=== Wikipedia Articles ===")
    articles = get_wikipedia_articles(config_path)
    print(f"Articles: {articles[:3]}...")

    print("\n=== Creating Generators ===")
    generator = create_ai_generator_from_config(config_path=config_path)
    print(f"Created AI Generator: {generator.provider}/{generator.model}")

    scraper = create_web_scraper_from_config(config_path=config_path)
    print(f"Created Web Scraper")

    print("\n=== Output Filename ===")
    filename = build_output_filename("mathematics", "ollama", config_path)
    print(f"Output: {filename}")
