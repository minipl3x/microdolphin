import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset
import requests

from config_parser import load_config_file
from fine_tuner import FineTuner
from data_loader import DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OllamaTeacher:
    def __init__(self, url: str = "http://localhost:11434", model: str = "dolphin3:8b"):
        self.url = url
        self.model = model

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        response = requests.post(
            f"{self.url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": 0.9,
                    "top_k": 40,
                },
            },
            timeout=300,
        )

        if response.status_code != 200:
            logger.error(f"Ollama error: {response.text}")
            return ""

        result = response.json()
        return result.get("response", "")

    def distill_dataset(
        self,
        dataset,
        instruction_column: str = "instruction",
        output_column: str = "output",
        batch_size: int = 10,
    ):
        def process_batch(batch):
            outputs = []

            for instruction in batch[instruction_column]:
                logger.info(f"Generating: {instruction[:60]}...")
                output = self.generate(instruction)
                outputs.append(output)

            batch[output_column] = outputs
            return batch

        logger.info(f"Distilling dataset with {self.model}")

        distilled_dataset = dataset.map(
            process_batch,
            batched=True,
            batch_size=batch_size,
        )

        return distilled_dataset


def create_distillation_args(
    config: Dict[str, Any],
    output_dir: str,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.get("epochs", 3),
        per_device_train_batch_size=config.get("batch_size", 4),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        learning_rate=float(config.get("learning_rate", "1e-5")),
        lr_scheduler_type="linear",
        warmup_steps=config.get("warmup_steps", 100),
        weight_decay=0.01,
        logging_steps=config.get("logging_steps", 10),
        save_steps=config.get("save_steps", 100),
        eval_steps=None,
        load_best_model_at_end=False,
        bf16=config.get("bf16", torch.cuda.is_available()),
        gradient_checkpointing=config.get("gradient_checkpointing", True),
        remove_unused_columns=False,
        report_to=["tensorboard"],
        seed=42,
    )


def distill_model(
    student_model_id: str,
    teacher_model_id: str,
    data_path: str,
    output_dir: str,
    config: Dict[str, Any],
    use_ollama: bool = True,
):
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Distilling {student_model_id} from {teacher_model_id}")
    logger.info(f"{'=' * 60}\n")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading student model: {student_model_id}")

    fine_tuner = FineTuner(
        base_model_id=student_model_id,
        output_dir=str(output_path),
        device=config.get("device", "cuda"),
        use_4bit=config.get("quantize") == "4bit",
    )

    tokenizer, model = fine_tuner.load_model()

    if config.get("lora", True):
        model = fine_tuner.add_lora()
        logger.info("LoRA adapters added for efficient distillation")

    logger.info(f"Loading data from: {data_path}")

    data_loader = DataLoader(tokenizer=tokenizer)

    if Path(data_path).suffix == ".parquet":
        dataset = data_loader.load_parquet(data_path)
    else:
        dataset = load_dataset("json", data_files=str(data_path), split="train")

    if use_ollama:
        logger.info(f"Distilling from Ollama: {teacher_model_id}")

        teacher = OllamaTeacher(model=teacher_model_id)

        sample_size = config.get("distill_sample_size", min(1000, len(dataset)))
        dataset = dataset.select(range(sample_size))

        dataset = teacher.distill_dataset(
            dataset,
            batch_size=config.get("distill_batch_size", 10),
        )

    def tokenize_function(examples):
        texts = []
        for i in range(len(examples["instruction"])):
            text = f"{examples['instruction'][i]}\n{examples.get('output', [''])[i]}"
            texts.append(text)

        return tokenizer(
            texts,
            truncation=True,
            max_length=config.get("max_seq_length", 512),
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    training_args = create_distillation_args(config, str(output_path))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    logger.info("Starting distillation training...")
    trainer.train()

    if config.get("lora", True):
        save_path = fine_tuner.save_lora_adapters("distilled")
        logger.info(f"Distilled model saved to: {save_path}")
    else:
        model.save_pretrained(str(output_path / "distilled"))
        tokenizer.save_pretrained(str(output_path / "distilled"))
        logger.info(f"Distilled model saved to: {output_path / 'distilled'}")

    logger.info("Distillation complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Knowledge distillation for MicroDolphin models"
    )

    parser.add_argument(
        "--config",
        type=str,
        help="Path to config file",
    )

    parser.add_argument(
        "--student-model",
        type=str,
        help="Student model identifier",
    )

    parser.add_argument(
        "--teacher-model",
        type=str,
        help="Teacher model identifier (or Ollama model name)",
    )

    parser.add_argument(
        "--data-path",
        type=str,
        help="Path to training data",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output/distilled_models",
        help="Output directory",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size",
    )

    parser.add_argument(
        "--use-ollama",
        action="store_true",
        default=True,
        help="Use Ollama for teacher model",
    )

    args = parser.parse_args()

    config = {}
    if args.config:
        config_path = Path(args.config)
        if config_path.suffix in [".clj", ".cl"]:
            config = load_config_file(config_path)
        else:
            import yaml

            with open(config_path) as f:
                config = yaml.safe_load(f)

    if args.device:
        config["device"] = args.device
    if args.epochs:
        config["epochs"] = args.epochs
    if args.batch_size:
        config["batch_size"] = args.batch_size

    student_model = args.student_model
    teacher_model = args.teacher_model
    data_path = args.data_path

    if not student_model or not teacher_model:
        logger.error("Must specify --student-model and --teacher-model")
        return 1

    if not data_path:
        logger.error("Must specify --data-path")
        return 1

    try:
        distill_model(
            student_model,
            teacher_model,
            data_path,
            args.output_dir,
            config,
            use_ollama=args.use_ollama,
        )
        return 0
    except Exception as e:
        logger.error(f"Distillation failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
