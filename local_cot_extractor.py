import os
import json
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig,
)

logger = logging.getLogger(__name__)


class LocalCoTExtractor:
    def __init__(
        self,
        model_path: str,
        output_dir: str = "cot/output/local_generated",
        device: str = "auto",
        quantize: bool = False,
    ):
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.quantize = quantize
        self.model = None
        self.tokenizer = None

        logger.info(f"Initializing LocalCoTExtractor with model: {model_path}")

    def load_model(self):
        logger.info(f"Loading model from: {self.model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.quantize and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                quantization_config=quantization_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                device_map=self.device,
                trust_remote_code=True,
            )

        self.model.eval()
        logger.info("Model loaded successfully")

    def generate_with_reasoning(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
    ) -> Dict[str, str]:
        if self.model is None:
            self.load_model()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        response = generated_text[len(prompt) :].strip()

        reasoning = self._extract_reasoning(response)

        result = {
            "prompt": prompt,
            "response": response,
            "full_output": generated_text,
        }

        if reasoning:
            result["reasoning"] = reasoning

        return result

    def _extract_reasoning(self, text: str) -> Optional[str]:
        reasoning_patterns = [
            (r"<think>(.*?)</think>", 1),
            (r"<reasoning>(.*?)</reasoning>", 1),
            (r"<thought>(.*?)</thought>", 1),
            (r"Reasoning:(.*?)(?:\n\n|Answer:)", 1),
            (r"Let me think:(.*?)(?:\n\n|Therefore)", 1),
            (r"Step-by-step:(.*?)(?:\n\n|Conclusion)", 1),
        ]

        import re

        for pattern, group in reasoning_patterns:
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                return match.group(group).strip()

        if re.search(r"\n\s*\d+\.", text):
            return text

        return None

    def extract_from_dataset(
        self,
        dataset_path: str,
        num_samples: int = 100,
        instruction_key: str = "instruction",
        output_format: str = "jsonl",
    ) -> str:
        logger.info(f"Extracting CoT from dataset: {dataset_path}")

        from datasets import load_dataset

        dataset_path = Path(dataset_path)
        if dataset_path.suffix == ".parquet":
            dataset = load_dataset("parquet", data_files=str(dataset_path))["train"]
        elif dataset_path.suffix == ".jsonl":
            dataset = load_dataset("json", data_files=str(dataset_path))["train"]
        else:
            dataset = load_dataset("json", data_files=str(dataset_path))["train"]

        if len(dataset) > num_samples:
            dataset = dataset.select(range(num_samples))

        results = []
        for idx, sample in enumerate(dataset):
            prompt = sample.get(instruction_key, "")
            if not prompt:
                continue

            logger.info(f"Processing sample {idx + 1}/{num_samples}")

            result = self.generate_with_reasoning(prompt)
            results.append(result)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"local_cot_{timestamp}.{output_format}"
        output_path = self.output_dir / output_filename

        if output_format == "jsonl":
            with open(output_path, "w") as f:
                for result in results:
                    f.write(json.dumps(result) + "\n")
        elif output_format == "json":
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
        elif output_format == "yaml":
            with open(output_path, "w") as f:
                yaml.dump(results, f, default_flow_style=False)

        logger.info(f"Saved {len(results)} CoT traces to: {output_path}")
        return str(output_path)

    def extract_from_prompts(
        self,
        prompts: List[str],
        output_format: str = "jsonl",
    ) -> str:
        logger.info(f"Extracting CoT from {len(prompts)} prompts")

        results = []
        for idx, prompt in enumerate(prompts):
            logger.info(f"Processing prompt {idx + 1}/{len(prompts)}")
            result = self.generate_with_reasoning(prompt)
            results.append(result)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"local_cot_{timestamp}.{output_format}"
        output_path = self.output_dir / output_filename

        if output_format == "jsonl":
            with open(output_path, "w") as f:
                for result in results:
                    f.write(json.dumps(result) + "\n")
        elif output_format == "json":
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
        elif output_format == "yaml":
            with open(output_path, "w") as f:
                yaml.dump(results, f, default_flow_style=False)

        logger.info(f"Saved {len(results)} CoT traces to: {output_path}")
        return str(output_path)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extract CoT from local models")
    parser.add_argument("--model", required=True, help="Model path or HF model ID")
    parser.add_argument("--dataset", help="Dataset path to extract from")
    parser.add_argument("--prompts", nargs="+", help="Prompts to process")
    parser.add_argument("--output-dir", default="cot/output/local_generated")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--format", choices=["json", "jsonl", "yaml"], default="jsonl")
    parser.add_argument(
        "--quantize", action="store_true", help="Use 4-bit quantization"
    )

    args = parser.parse_args()

    extractor = LocalCoTExtractor(
        model_path=args.model,
        output_dir=args.output_dir,
        quantize=args.quantize,
    )

    if args.dataset:
        output_path = extractor.extract_from_dataset(
            dataset_path=args.dataset,
            num_samples=args.num_samples,
            output_format=args.format,
        )
        print(f"CoT traces saved to: {output_path}")
    elif args.prompts:
        output_path = extractor.extract_from_prompts(
            prompts=args.prompts,
            output_format=args.format,
        )
        print(f"CoT traces saved to: {output_path}")
    else:
        parser.error("Either --dataset or --prompts must be specified")


if __name__ == "__main__":
    main()
