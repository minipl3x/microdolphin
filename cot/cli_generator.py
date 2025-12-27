import argparse
import logging
import sys
from pathlib import Path

from config_loader import (
    create_ai_generator_from_config,
    create_web_scraper_from_config,
    get_topics,
    get_wikipedia_articles,
    get_github_repos,
    build_output_filename,
    get_generation_params,
)

from ai_generator import AICoTGenerator
from web_scraper import WikipediaCoTGenerator, GitHubDocsCoTGenerator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def generate_ai(args):
    config_path = args.config

    generator = create_ai_generator_from_config(
        provider=args.provider if args.provider else None, config_path=config_path
    )

    if args.model:
        generator.model = args.model
    if args.temperature is not None:
        generator.temperature = args.temperature

    gen_params = get_generation_params(config_path)
    num_steps = args.num_steps if args.num_steps else gen_params.get("num_steps", 3)

    examples = []

    if args.topics:
        if "," in args.topics:
            topics = [t.strip() for t in args.topics.split(",")]
        else:
            config_topics = get_topics(args.topics, config_path)
            if config_topics:
                topics = config_topics
                logger.info(
                    f"Using {len(topics)} topics from config domain '{args.topics}'"
                )
            else:
                topics = [args.topics]

        logger.info(f"Generating from topics: {topics}")
        examples = generator.generate_from_topics(
            topics,
            questions_per_topic=args.questions_per_topic,
            num_steps=num_steps,
        )
    elif args.questions:
        questions = [q.strip() for q in args.questions.split("|")]
        logger.info(f"Generating from {len(questions)} questions")
        examples = generator.generate_batch(
            questions,
            num_steps=num_steps,
        )
    else:
        logger.error("Must provide either --topics or --questions")
        return 1

    if args.output:
        output_path = args.output
    else:
        domain = topics[0] if args.topics else "general"
        output_path = build_output_filename(domain, generator.provider, config_path)

    generator.save_to_yaml(examples, output_path)
    logger.info(f"Successfully generated {len(examples)} examples -> {output_path}")

    return 0


def generate_web(args):
    config_path = args.config

    provider_config = get_ai_provider_config(
        args.provider if args.provider else None, config_path
    )
    cot_config = get_cot_config(config_path)
    default_provider = cot_config.get("ai_provider", {}).get("default", "ollama")

    if args.provider is None:
        provider = default_provider
    else:
        provider = args.provider

    scraper = create_web_scraper_from_config(
        provider=args.provider if args.provider else None, config_path=config_path
    )

    gen_params = get_generation_params(config_path)
    questions_per_url = (
        args.questions_per_url
        if args.questions_per_url
        else gen_params.get("questions_per_url", 3)
    )

    examples = []

    if args.urls:
        urls = [u.strip() for u in args.urls.split(",")]
        logger.info(f"Scraping {len(urls)} URLs")
        examples = scraper.generate_from_urls(
            urls,
            questions_per_url=questions_per_url,
        )
    else:
        logger.error("Must provide --urls")
        return 1

    if args.output:
        output_path = args.output
    else:
        output_path = build_output_filename("web_scraped", provider, config_path)

    scraper.save_to_yaml(examples, output_path)
    logger.info(f"Successfully generated {len(examples)} examples -> {output_path}")

    return 0


def generate_wikipedia(args):
    config_path = args.config

    from config_loader import (
        get_ai_provider_config,
        get_web_scraping_config,
        get_cot_config,
    )

    provider_config = get_ai_provider_config(
        args.provider if args.provider else None, config_path
    )
    cot_config = get_cot_config(config_path)
    default_provider = cot_config.get("ai_provider", {}).get("default", "ollama")

    if args.provider is None:
        provider = default_provider
    else:
        provider = args.provider

    web_config = get_web_scraping_config(config_path)

    wiki = WikipediaCoTGenerator(
        ai_provider=provider,
        ai_model=provider_config.get("model"),
        user_agent=web_config.get("user_agent", "Mozilla/5.0"),
    )

    if args.articles:
        articles = [a.strip() for a in args.articles.split(",")]
    else:
        articles = get_wikipedia_articles(config_path)
        if not articles:
            logger.error("No Wikipedia articles specified and none found in config")
            return 1

    gen_params = get_generation_params(config_path)
    questions_per_article = (
        args.questions_per_article
        if args.questions_per_article
        else gen_params.get("questions_per_article", 5)
    )

    logger.info(f"Processing {len(articles)} Wikipedia articles")

    all_examples = []
    for article in articles:
        examples = wiki.generate_from_article(
            article, num_questions=questions_per_article
        )
        all_examples.extend(examples)

    if args.output:
        output_path = args.output
    else:
        output_path = build_output_filename("wikipedia", wiki.ai_provider, config_path)

    wiki.save_to_yaml(all_examples, output_path)
    logger.info(f"Successfully generated {len(all_examples)} examples -> {output_path}")

    return 0


def generate_github(args):
    config_path = args.config

    from config_loader import (
        get_ai_provider_config,
        get_web_scraping_config,
        get_cot_config,
    )

    provider_config = get_ai_provider_config(
        args.provider if args.provider else None, config_path
    )
    cot_config = get_cot_config(config_path)
    default_provider = cot_config.get("ai_provider", {}).get("default", "ollama")

    if args.provider is None:
        provider = default_provider
    else:
        provider = args.provider

    web_config = get_web_scraping_config(config_path)

    github = GitHubDocsCoTGenerator(
        ai_provider=provider,
        ai_model=provider_config.get("model"),
        user_agent=web_config.get("user_agent", "Mozilla/5.0"),
    )

    if args.repo_url:
        repos = [
            {
                "url": args.repo_url,
                "doc_paths": [d.strip() for d in args.doc_paths.split(",")]
                if args.doc_paths
                else [],
            }
        ]
    else:
        repos = get_github_repos(config_path)
        if not repos:
            logger.error("No GitHub repos specified and none found in config")
            return 1

    gen_params = get_generation_params(config_path)
    questions_per_doc = (
        args.questions_per_doc
        if args.questions_per_doc
        else gen_params.get("questions_per_doc", 3)
    )

    all_examples = []
    for repo in repos:
        repo_url = repo.get("url") or repo.get("repo")
        doc_paths = repo.get("doc_paths", [])

        logger.info(f"Processing GitHub repo: {repo_url}")
        examples = github.generate_from_repo_docs(
            repo_url,
            doc_paths=doc_paths,
            questions_per_doc=questions_per_doc,
        )
        all_examples.extend(examples)

    if args.output:
        output_path = args.output
    else:
        output_path = build_output_filename("github", github.ai_provider, config_path)

    github.save_to_yaml(all_examples, output_path)
    logger.info(f"Successfully generated {len(all_examples)} examples -> {output_path}")

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Generate Chain-of-Thought reasoning examples from AI and web sources"
    )

    parser.add_argument(
        "--config", default="../config.yaml", help="Path to config.yaml file"
    )

    subparsers = parser.add_subparsers(dest="command", help="Generation method")

    ai_parser = subparsers.add_parser("ai", help="Generate using AI models")
    ai_parser.add_argument(
        "--provider",
        help="AI provider (openai/anthropic/ollama). Uses default from config if not specified.",
    )
    ai_parser.add_argument(
        "--model", help="Model name. Uses default from config if not specified."
    )
    ai_parser.add_argument(
        "--topics",
        help='Comma-separated topics OR domain name from config (e.g., "mathematics")',
    )
    ai_parser.add_argument("--questions", help="Pipe-separated questions")
    ai_parser.add_argument(
        "--questions-per-topic", type=int, default=5, help="Questions per topic"
    )
    ai_parser.add_argument(
        "--num-steps",
        type=int,
        help="Target number of reasoning steps. Uses config value if not specified.",
    )
    ai_parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature. Uses config value if not specified.",
    )
    ai_parser.add_argument(
        "--output", help="Output YAML file. Auto-generated if not specified."
    )
    ai_parser.set_defaults(func=generate_ai)

    web_parser = subparsers.add_parser("web", help="Generate from web pages")
    web_parser.add_argument(
        "--provider",
        help="AI provider for question generation. Uses default from config if not specified.",
    )
    web_parser.add_argument("--urls", required=True, help="Comma-separated URLs")
    web_parser.add_argument(
        "--questions-per-url",
        type=int,
        help="Questions per URL. Uses config value if not specified.",
    )
    web_parser.add_argument(
        "--output", help="Output YAML file. Auto-generated if not specified."
    )
    web_parser.set_defaults(func=generate_web)

    wiki_parser = subparsers.add_parser(
        "wikipedia", help="Generate from Wikipedia articles"
    )
    wiki_parser.add_argument(
        "--provider", help="AI provider. Uses default from config if not specified."
    )
    wiki_parser.add_argument(
        "--articles",
        help="Comma-separated article titles. Uses articles from config if not specified.",
    )
    wiki_parser.add_argument(
        "--questions-per-article",
        type=int,
        help="Questions per article. Uses config value if not specified.",
    )
    wiki_parser.add_argument(
        "--output", help="Output YAML file. Auto-generated if not specified."
    )
    wiki_parser.set_defaults(func=generate_wikipedia)

    github_parser = subparsers.add_parser(
        "github", help="Generate from GitHub documentation"
    )
    github_parser.add_argument(
        "--provider", help="AI provider. Uses default from config if not specified."
    )
    github_parser.add_argument(
        "--repo-url",
        help="GitHub repository URL. Uses repos from config if not specified.",
    )
    github_parser.add_argument(
        "--doc-paths", help="Comma-separated documentation file paths"
    )
    github_parser.add_argument(
        "--questions-per-doc",
        type=int,
        help="Questions per document. Uses config value if not specified.",
    )
    github_parser.add_argument(
        "--output", help="Output YAML file. Auto-generated if not specified."
    )
    github_parser.set_defaults(func=generate_github)

    args = parser.parse_args()

    if not hasattr(args, "func"):
        parser.print_help()
        return 1

    try:
        return args.func(args)
    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
