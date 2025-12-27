import json
import logging
import yaml
from typing import List, Dict, Any, Optional
import requests

from config import (
    OPENAI_API_KEY,
    ANTHROPIC_API_KEY,
    OLLAMA_URL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_NUM_STEPS,
)

logger = logging.getLogger(__name__)


class AICoTGenerator:
    def __init__(
        self,
        provider: str = "ollama",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        self.provider = provider.lower()
        self.temperature = temperature
        self.max_tokens = max_tokens

        if self.provider == "openai":
            self.model = model or DEFAULT_OPENAI_MODEL
            self.api_key = api_key or OPENAI_API_KEY
            if not self.api_key:
                raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var.")
        elif self.provider == "anthropic":
            self.model = model or DEFAULT_ANTHROPIC_MODEL
            self.api_key = api_key or ANTHROPIC_API_KEY
            if not self.api_key:
                raise ValueError(
                    "Anthropic API key required. Set ANTHROPIC_API_KEY env var."
                )
        elif self.provider == "ollama":
            self.model = model or DEFAULT_OLLAMA_MODEL
            self.ollama_url = OLLAMA_URL
            self.api_key = None
        else:
            raise ValueError(f"Unknown provider: {provider}")

        logger.info(f"Initialized AICoTGenerator with {provider}/{self.model}")

    def generate_cot_example(
        self,
        question: str,
        domain: Optional[str] = None,
        num_steps: int = DEFAULT_NUM_STEPS,
    ) -> Dict[str, Any]:
        prompt = self._build_prompt(question, domain, num_steps)

        response_text = self._call_api(prompt)

        cot_example = self._parse_response(response_text, question)

        return cot_example

    def generate_batch(
        self,
        questions: List[str],
        domain: Optional[str] = None,
        num_steps: int = DEFAULT_NUM_STEPS,
    ) -> List[Dict[str, Any]]:
        examples = []

        for i, question in enumerate(questions):
            logger.info(
                f"Generating CoT example {i + 1}/{len(questions)}: {question[:50]}..."
            )
            try:
                example = self.generate_cot_example(question, domain, num_steps)
                examples.append(example)
            except Exception as e:
                logger.error(f"Failed to generate example for '{question}': {e}")

        return examples

    def generate_from_topics(
        self,
        topics: List[str],
        questions_per_topic: int = 5,
        num_steps: int = DEFAULT_NUM_STEPS,
    ) -> List[Dict[str, Any]]:
        all_examples = []

        for topic in topics:
            logger.info(f"Generating questions for topic: {topic}")

            questions = self._generate_questions_for_topic(topic, questions_per_topic)

            examples = self.generate_batch(questions, domain=topic, num_steps=num_steps)
            all_examples.extend(examples)

        return all_examples

    def save_to_yaml(self, examples: List[Dict[str, Any]], output_path: str):
        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(
                examples,
                f,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )

        logger.info(f"Saved {len(examples)} examples to {output_path}")

    def _build_prompt(
        self, question: str, domain: Optional[str], num_steps: int
    ) -> str:
        domain_context = f" in the domain of {domain}" if domain else ""

        prompt = f"""Generate a detailed chain-of-thought reasoning for the following question{domain_context}.

Question: {question}

Provide your response in the following format:
1. Break down the reasoning into {num_steps} clear, logical steps
2. Each step should explain one part of the reasoning process
3. End with a concise final answer

Format your response as:
STEPS:
- [First reasoning step]
- [Second reasoning step]
...

ANSWER:
[Final concise answer]

Now generate the chain-of-thought reasoning:"""

        return prompt

    def _generate_questions_for_topic(self, topic: str, count: int) -> List[str]:
        prompt = f"""Generate {count} diverse, interesting questions about {topic}.

The questions should:
- Cover different aspects of {topic}
- Range from basic to advanced
- Be clear and specific
- Be suitable for detailed reasoning

Format: Return only the questions, one per line, numbered.

Generate the questions:"""

        response = self._call_api(prompt)

        questions = []
        for line in response.strip().split("\n"):
            line = line.strip()
            if line:
                import re

                question = re.sub(r"^\d+[\.\)]\s*", "", line)
                if question and len(question) > 10:
                    questions.append(question)

        return questions[:count]

    def _call_api(self, prompt: str) -> str:
        if self.provider == "openai":
            return self._call_openai(prompt)
        elif self.provider == "anthropic":
            return self._call_anthropic(prompt)
        elif self.provider == "ollama":
            return self._call_ollama(prompt)

    def _call_openai(self, prompt: str) -> str:
        try:
            import openai

            openai.api_key = self.api_key

            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            return response.choices[0].message.content
        except ImportError:
            logger.error(
                "openai package not installed. Install with: pip install openai"
            )
            raise

    def _call_anthropic(self, prompt: str) -> str:
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=self.api_key)

            response = client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
            )

            return response.content[0].text
        except ImportError:
            logger.error(
                "anthropic package not installed. Install with: pip install anthropic"
            )
            raise

    def _call_ollama(self, prompt: str) -> str:
        url = f"{self.ollama_url}/api/generate"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "temperature": self.temperature,
            "stream": False,
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()

            result = response.json()
            return result.get("response", "")
        except Exception as e:
            logger.error(f"Ollama API call failed: {e}")
            raise

    def _parse_response(
        self, response_text: str, original_question: str
    ) -> Dict[str, Any]:
        steps = []
        answer = ""

        parts = response_text.split("ANSWER:")

        if len(parts) == 2:
            steps_text = parts[0].replace("STEPS:", "").strip()
            answer = parts[1].strip()
        else:
            lines = response_text.strip().split("\n")
            in_answer = False

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                if line.lower().startswith("answer:") or in_answer:
                    in_answer = True
                    answer += (
                        line.replace("answer:", "").replace("ANSWER:", "").strip() + " "
                    )
                elif line.startswith("-") or line.startswith("•"):
                    step = line[1:].strip()
                    if step:
                        steps.append(step)
                elif line[0].isdigit() and (". " in line or ") " in line):
                    import re

                    step = re.sub(r"^\d+[\.\)]\s*", "", line)
                    if step:
                        steps.append(step)

        if not steps:
            for line in steps_text.split("\n"):
                line = line.strip()
                if line.startswith("-") or line.startswith("•"):
                    step = line[1:].strip()
                    if step:
                        steps.append(step)
                elif line[0].isdigit() if line else False:
                    import re

                    step = re.sub(r"^\d+[\.\)]\s*", "", line)
                    if step:
                        steps.append(step)

        answer = answer.strip()

        if not steps:
            steps = [
                "Analyzing the question",
                "Applying relevant knowledge",
                "Formulating answer",
            ]
        if not answer:
            answer = response_text.strip()[:200] + "..."

        return {"question": original_question, "steps": steps, "answer": answer}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    generator = AICoTGenerator(provider="ollama", model="mistral")

    example = generator.generate_cot_example(
        "What is the significance of the Pythagorean theorem?"
    )
    print(yaml.dump([example], default_flow_style=False))

    topics = ["mathematics", "programming", "physics"]
    examples = generator.generate_from_topics(topics, questions_per_topic=2)

    generator.save_to_yaml(examples, "generated_cot.yaml")
