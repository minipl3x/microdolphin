import logging
from typing import Optional, List, Dict, Any
import json

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import torch.nn.functional as F

from trainer import LLMTrainer

logger = logging.getLogger(__name__)


class ReasoningModelTrainer(LLMTrainer):
    def __init__(
        self,
        model_name: str,
        output_dir: str = "./output/reasoning_model",
        reasoning_token: str = "<reasoning>",
        answer_token: str = "<answer>",
        **trainer_kwargs,
    ):
        super().__init__(model_name, output_dir, **trainer_kwargs)

        self.reasoning_token = reasoning_token
        self.answer_token = answer_token
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

        self._add_special_tokens()

        logger.info(f"Initialized ReasoningModelTrainer")
        logger.info(f"Reasoning token: {reasoning_token}, Answer token: {answer_token}")

    def _add_special_tokens(self):
        special_tokens = {
            "additional_special_tokens": [
                self.reasoning_token,
                self.answer_token,
            ]
        }

        num_added = self.tokenizer.add_special_tokens(special_tokens)

        if num_added > 0:
            self.model.resize_token_embeddings(len(self.tokenizer))
            logger.info(f"Added {num_added} special tokens")

    def create_cot_dataset(
        self,
        examples: List[Dict[str, str]],
        question_key: str = "question",
        reasoning_key: str = "reasoning",
        answer_key: str = "answer",
    ) -> Dataset:
        formatted_texts = []

        for example in examples:
            question = example.get(question_key, "")
            reasoning = example.get(reasoning_key, "")
            answer = example.get(answer_key, "")

            text = (
                f"Q: {question}\n"
                f"{self.reasoning_token}\n"
                f"{reasoning}\n"
                f"{self.answer_token}\n"
                f"{answer}"
            )

            formatted_texts.append({"text": text})

        dataset = Dataset.from_list(formatted_texts)
        logger.info(f"Created CoT dataset: {len(dataset)} examples")

        return dataset

    def create_stepwise_supervised_dataset(
        self,
        examples: List[Dict[str, Any]],
        question_key: str = "question",
        steps_key: str = "steps",
        final_answer_key: str = "answer",
    ) -> Dataset:
        formatted_texts = []

        for example in examples:
            question = example.get(question_key, "")
            steps = example.get(steps_key, [])
            final_answer = example.get(final_answer_key, "")

            text = f"Q: {question}\n{self.reasoning_token}\n"

            for i, step in enumerate(steps):
                step_text = step.get("text", "") if isinstance(step, dict) else step
                text += f"Step {i + 1}: {step_text}\n"

            text += f"{self.answer_token}\n{final_answer}"

            formatted_texts.append({"text": text})

        dataset = Dataset.from_list(formatted_texts)
        logger.info(f"Created step-supervised dataset: {len(dataset)} examples")

        return dataset

    def generate_reasoning(
        self,
        question: str,
        max_reasoning_tokens: int = 200,
        max_answer_tokens: int = 100,
        temperature: float = 0.7,
        show_reasoning: bool = True,
    ) -> Dict[str, str]:
        prompt = f"Q: {question}\n{self.reasoning_token}\n"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            reasoning_outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_reasoning_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        reasoning_text = self.tokenizer.decode(
            reasoning_outputs[0][len(inputs["input_ids"][0]) :],
            skip_special_tokens=False,
        )

        answer_prompt = prompt + reasoning_text + f"\n{self.answer_token}\n"
        answer_inputs = self.tokenizer(answer_prompt, return_tensors="pt").to(
            self.device
        )

        with torch.no_grad():
            answer_outputs = self.model.generate(
                **answer_inputs,
                max_new_tokens=max_answer_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        answer_text = self.tokenizer.decode(
            answer_outputs[0][len(answer_inputs["input_ids"][0]) :],
            skip_special_tokens=False,
        )

        return {
            "question": question,
            "reasoning": reasoning_text.strip() if show_reasoning else "",
            "answer": answer_text.strip(),
        }

    def batch_generate_reasoning(
        self, questions: List[str], **kwargs
    ) -> List[Dict[str, str]]:
        results = []
        for i, question in enumerate(questions):
            logger.info(f"Generating reasoning {i + 1}/{len(questions)}")
            result = self.generate_reasoning(question, **kwargs)
            results.append(result)

        return results

    def evaluate_reasoning_quality(
        self,
        eval_dataset: Dataset,
        question_column: str = "question",
        reference_reasoning_column: str = "reference_reasoning",
        reference_answer_column: str = "reference_answer",
        max_samples: Optional[int] = None,
    ) -> Dict[str, float]:
        logger.info("Evaluating reasoning quality...")

        if max_samples:
            eval_dataset = eval_dataset.select(
                range(min(max_samples, len(eval_dataset)))
            )

        exact_match = 0
        total = len(eval_dataset)

        reasoning_outputs = []

        for i, example in enumerate(eval_dataset):
            question = (
                example[question_column]
                if isinstance(example, dict)
                else getattr(example, question_column, "")
            )
            reference_answer = (
                example[reference_answer_column]
                if isinstance(example, dict)
                else getattr(example, reference_answer_column, "")
            )

            result = self.generate_reasoning(
                question,
                show_reasoning=True,
            )

            if result["answer"].strip().lower() == reference_answer.strip().lower():
                exact_match += 1

            reasoning_outputs.append(result)

            if (i + 1) % 10 == 0:
                logger.info(f"Evaluated {i + 1}/{total}")

        metrics = {
            "exact_match_accuracy": exact_match / total if total > 0 else 0,
            "total_samples": total,
        }

        logger.info(f"Evaluation results: {metrics}")

        return metrics


class ReasoningModelConfig:
    def __init__(
        self,
        model_name: str,
        output_dir: str = "./output/reasoning_model",
        reasoning_token: str = "<reasoning>",
        answer_token: str = "<answer>",
        learning_rate: float = 2e-5,
        batch_size: int = 8,
        epochs: int = 3,
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 32,
    ):
        self.model_name = model_name
        self.output_dir = output_dir
        self.reasoning_token = reasoning_token
        self.answer_token = answer_token
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "output_dir": self.output_dir,
            "reasoning_token": self.reasoning_token,
            "answer_token": self.answer_token,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "use_lora": self.use_lora,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
        }

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ReasoningModelConfig":
        return cls(**config_dict)

    def save_json(self, path: str):
        import json

        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Config saved to {path}")

    @classmethod
    def load_json(cls, path: str) -> "ReasoningModelConfig":
        import json

        with open(path, "r") as f:
            config_dict = json.load(f)
        logger.info(f"Config loaded from {path}")
        return cls.from_dict(config_dict)
