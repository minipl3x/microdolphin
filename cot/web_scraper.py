import logging
import re
import yaml
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup

from config import USER_AGENT, REQUEST_TIMEOUT, MAX_CONTENT_LENGTH
from ai_generator import AICoTGenerator

logger = logging.getLogger(__name__)


class WebScraperCoTGenerator:
    def __init__(
        self,
        ai_provider: str = "ollama",
        ai_model: Optional[str] = None,
        user_agent: str = USER_AGENT,
    ):
        self.ai_provider = ai_provider
        self.ai_model = ai_model
        self.user_agent = user_agent
        self.ai_generator = AICoTGenerator(provider=ai_provider, model=ai_model)

        logger.info("Initialized WebScraperCoTGenerator")

    def scrape_url(self, url: str) -> Dict[str, Any]:
        logger.info(f"Scraping URL: {url}")

        headers = {"User-Agent": self.user_agent}

        try:
            response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, "html.parser")

            title = soup.find("title")
            title_text = title.get_text().strip() if title else "No title"

            for script in soup(["script", "style", "nav", "header", "footer"]):
                script.decompose()

            text = soup.get_text()

            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = " ".join(chunk for chunk in chunks if chunk)

            if len(text) > MAX_CONTENT_LENGTH:
                text = text[:MAX_CONTENT_LENGTH] + "..."

            logger.info(f"Scraped {len(text)} characters from {url}")

            return {"url": url, "title": title_text, "content": text}

        except Exception as e:
            logger.error(f"Failed to scrape {url}: {e}")
            raise

    def generate_from_url(
        self,
        url: str,
        num_questions: int = 5,
        question_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        scraped = self.scrape_url(url)

        questions = self._extract_questions_from_content(
            scraped["content"], scraped["title"], num_questions, question_types
        )

        examples = []
        for question in questions:
            try:
                example = self.ai_generator.generate_cot_example(
                    question, domain=scraped["title"]
                )
                example["source_url"] = url
                examples.append(example)
            except Exception as e:
                logger.error(f"Failed to generate CoT for question '{question}': {e}")

        return examples

    def generate_from_urls(
        self,
        urls: List[str],
        questions_per_url: int = 3,
    ) -> List[Dict[str, Any]]:
        all_examples = []

        for url in urls:
            logger.info(f"Processing URL: {url}")
            try:
                examples = self.generate_from_url(url, num_questions=questions_per_url)
                all_examples.extend(examples)
            except Exception as e:
                logger.error(f"Failed to process {url}: {e}")

        return all_examples

    def generate_from_documentation(
        self,
        doc_url: str,
        sections: Optional[List[str]] = None,
        questions_per_section: int = 2,
    ) -> List[Dict[str, Any]]:
        if sections:
            base_url = doc_url.rstrip("/")
            urls = [f"{base_url}/{section}" for section in sections]
        else:
            urls = [doc_url]

        return self.generate_from_urls(urls, questions_per_url=questions_per_section)

    def generate_from_tutorial(
        self,
        tutorial_url: str,
        num_questions: int = 10,
    ) -> List[Dict[str, Any]]:
        return self.generate_from_url(
            tutorial_url,
            num_questions=num_questions,
            question_types=["procedural", "analytical"],
        )

    def save_to_yaml(self, examples: List[Dict[str, Any]], output_path: str):
        clean_examples = []
        for ex in examples:
            clean_ex = {k: v for k, v in ex.items() if k != "source_url"}
            clean_examples.append(clean_ex)

        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(
                clean_examples,
                f,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )

        logger.info(f"Saved {len(examples)} examples to {output_path}")

    def _extract_questions_from_content(
        self,
        content: str,
        title: str,
        num_questions: int,
        question_types: Optional[List[str]] = None,
    ) -> List[str]:
        if question_types is None:
            question_types = ["factual", "analytical", "procedural"]

        types_str = ", ".join(question_types)

        content_summary = content[:3000] + "..." if len(content) > 3000 else content

        prompt = f"""Based on the following content from "{title}", generate {num_questions} diverse questions.

Content:
{content_summary}

Generate questions that are:
- {types_str}
- Clear and specific
- Answerable based on the content
- Suitable for detailed chain-of-thought reasoning
- Educational and insightful

Format: Return only the questions, one per line, numbered.

Generate the questions:"""

        response = self.ai_generator._call_api(prompt)

        questions = []
        for line in response.strip().split("\n"):
            line = line.strip()
            if line:
                question = re.sub(r"^\d+[\.\)]\s*", "", line)
                if question and len(question) > 10 and question.endswith("?"):
                    questions.append(question)

        return questions[:num_questions]


class WikipediaCoTGenerator(WebScraperCoTGenerator):
    def generate_from_article(
        self, article_title: str, num_questions: int = 5
    ) -> List[Dict[str, Any]]:
        if article_title.startswith("http"):
            url = article_title
        else:
            formatted_title = article_title.replace(" ", "_")
            url = f"https://en.wikipedia.org/wiki/{formatted_title}"

        return self.generate_from_url(url, num_questions=num_questions)


class GitHubDocsCoTGenerator(WebScraperCoTGenerator):
    def generate_from_repo_docs(
        self,
        repo_url: str,
        doc_paths: Optional[List[str]] = None,
        questions_per_doc: int = 3,
    ) -> List[Dict[str, Any]]:
        if doc_paths is None:
            doc_paths = ["README.md"]

        parsed = urlparse(repo_url)
        path_parts = parsed.path.strip("/").split("/")

        if len(path_parts) >= 2:
            owner, repo = path_parts[0], path_parts[1]

            urls = []
            for doc_path in doc_paths:
                raw_url = (
                    f"https://raw.githubusercontent.com/{owner}/{repo}/main/{doc_path}"
                )
                urls.append(raw_url)

            return self.generate_from_urls(urls, questions_per_url=questions_per_doc)

        raise ValueError(f"Invalid GitHub URL: {repo_url}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    scraper = WebScraperCoTGenerator(ai_provider="ollama")

    examples = scraper.generate_from_url(
        "https://en.wikipedia.org/wiki/Machine_learning", num_questions=3
    )

    print(yaml.dump(examples, default_flow_style=False))

    scraper.save_to_yaml(examples, "web_scraped_cot.yaml")
