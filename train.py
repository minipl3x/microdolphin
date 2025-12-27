import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

import argparse
import logging
import json
from pathlib import Path
from typing import Dict, Any, Optional
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset

from config_parser import load_config_file
from fine_tuner import FineTuner
from data_loader import DataLoader
from evol_instruct import EvolInstructEvolver, EvolInstructProcessor
from hf_cache_manager import HuggingFaceCacheManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_training_args(config: Dict[str, Any], output_dir: str) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.get("epochs", 3),
        per_device_train_batch_size=config.get("batch-size", 4),
        per_device_eval_batch_size=config.get("batch-size", 4),
        gradient_accumulation_steps=config.get("gradient-accumulation-steps", 4),
        learning_rate=float(config.get("learning-rate", "2e-5")),
        lr_scheduler_type=config.get("lr-scheduler-type", "linear"),
        warmup_steps=config.get("warmup-steps", 100),
        max_steps=config.get("max-steps"),
        weight_decay=config.get("weight-decay", 0.01),
        max_grad_norm=config.get("max-grad-norm", 1.0),
        logging_steps=config.get("logging-steps", 10),
        save_steps=config.get("save-steps", 100),
        eval_steps=config.get("eval-steps", 100),
        save_total_limit=config.get("save-total-limit", 3),
        load_best_model_at_end=config.get("load-best-model-at-end", False),
        metric_for_best_model="loss",
        greater_is_better=False,
        optim=config.get("optim", "paged_adamw_32bit"),
        bf16=config.get("bf16", torch.cuda.is_available()),
        fp16=config.get("fp16", False),
        gradient_checkpointing=config.get("gradient-checkpointing", True),
        remove_unused_columns=False,
        report_to=[],
        seed=42,
    )


def train_model(
    model_name: str,
    model_config: Dict[str, Any],
    global_config: Dict[str, Any],
    output_dir: str,
    resume_from_checkpoint: Optional[str] = None,
):
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Training model: {model_name}")
    logger.info(f"{'=' * 60}\n")

    base_model = model_config.get("base-model", global_config.get("default_model"))
    if isinstance(base_model, dict):
        base_model = base_model.get("model", "distilbert/distilgpt2")

    base_model_ensemble = model_config.get("base-model-ensemble")
    if base_model_ensemble:
        ensemble_path = Path(f"output/ensembles/{base_model_ensemble}")
        if ensemble_path.exists():
            base_model = str(ensemble_path)
            logger.info(f"Using ensemble as base model: {base_model}")
        else:
            logger.error(f"Ensemble {base_model_ensemble} not found at {ensemble_path}")
            return False

    use_lora = global_config.get(
        "lora", model_config.get("training", {}).get("use_lora", True)
    )
    quantize_4bit = (
        global_config.get("quantize") == "4bit"
        or model_config.get("training", {}).get("quantize") == "4bit"
    )
    quantize_8bit = (
        global_config.get("quantize") == "8bit"
        or model_config.get("training", {}).get("quantize") == "8bit"
    )
    device = global_config.get("device", "cuda")

    model_output_dir = Path(output_dir) / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Base model: {base_model}")
    logger.info(f"Output dir: {model_output_dir}")
    logger.info(f"LoRA: {use_lora}, 4bit: {quantize_4bit}, 8bit: {quantize_8bit}")

    cache_manager = HuggingFaceCacheManager()

    fine_tuner = FineTuner(
        base_model_id=base_model,
        output_dir=str(model_output_dir),
        device=device,
        use_4bit=quantize_4bit,
        use_8bit=quantize_8bit,
        use_qlora=use_lora,
        cache_manager=cache_manager,
    )

    tokenizer, model = fine_tuner.load_model()

    if use_lora:
        model = fine_tuner.add_lora()
        logger.info("LoRA adapters added")

        model.train()
        logger.info(f"Model training mode: {model.training}")

        trainable_params = [
            name for name, param in model.named_parameters() if param.requires_grad
        ]
        logger.info(f"Trainable parameters: {len(trainable_params)}")
        if trainable_params:
            logger.info(f"Sample trainable params: {trainable_params[:5]}")

    data_config = model_config.get("data", {})
    if isinstance(data_config, str):
        data_path = data_config
    else:
        data_path = data_config.get("path", "data/dolphin/")

    evol_config = model_config.get("evol-instruct", {})
    if evol_config.get("enabled", False):
        logger.info("Evol-instruct is enabled, processing data evolution...")

        if "input_file" not in evol_config and Path("evol.jsonl").exists():
            evol_config["input_file"] = "evol.jsonl"
            logger.info("Using default input file: evol.jsonl")

        evol_input_path = evol_config.get("input_file", data_path)
        if not Path(evol_input_path).exists():
            logger.warning(
                f"Evol-instruct input file not found: {evol_input_path}, skipping evolution"
            )
        else:
            provider = evol_config.get("provider", "ollama")
            strategies = evol_config.get("strategies", ["complexify", "deepen"])
            sample_size = evol_config.get("sample_size")
            output_dir = evol_config.get("output_dir", "data/evolved/")
            output_format = evol_config.get("output_format", "jsonl")

            evolver = None
            if provider == "ollama":
                ollama_cfg = evol_config.get("ollama", {})
                evolver = EvolInstructEvolver(
                    provider="ollama",
                    model=ollama_cfg.get("model", "dolphin3:8b"),
                    ollama_url=ollama_cfg.get("url", "http://localhost:11434"),
                    temperature=0.7,
                    max_tokens=512,
                )
            elif provider == "huggingface":
                hf_cfg = evol_config.get("huggingface", {})
                evolver = EvolInstructEvolver(
                    provider="huggingface",
                    hf_model=hf_cfg.get("model", "mistralai/Mistral-7B-Instruct-v0.2"),
                    hf_api_token=hf_cfg.get("api_token"),
                    temperature=0.7,
                    max_tokens=512,
                )

            if evolver:
                processor = EvolInstructProcessor(evolver)

                input_path_obj = Path(evol_input_path)
                examples = []
                if input_path_obj.suffix == ".jsonl":
                    with open(input_path_obj, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                examples.append(json.loads(line))
                elif input_path_obj.suffix == ".json":
                    with open(input_path_obj, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            examples = data
                        else:
                            examples = [data]

                logger.info(
                    f"Loaded {len(examples)} examples for evol-instruct from {evol_input_path}"
                )

                if len(examples) == 0:
                    logger.warning(
                        "No input examples found for evol-instruct, skipping evolution"
                    )
                else:
                    instruction_key = data_config.get("columns", {}).get(
                        "instruction", "instruction"
                    )
                    input_key = data_config.get("columns", {}).get("question", "input")
                    output_key = data_config.get("columns", {}).get(
                        "response", "output"
                    )

                    evolved = processor.evolve_dataset(
                        examples,
                        instruction_key=instruction_key,
                        input_key=input_key,
                        output_key=output_key,
                        strategies=strategies,
                        sample_size=sample_size,
                    )

                    output_path = Path(output_dir) / input_path_obj.name
                    processor.save_evolved_dataset(
                        evolved, str(output_path), format=output_format
                    )
                    logger.info(f"Evolved data saved to {output_path}")

                    if len(evolved) > 0:
                        data_path = str(output_path)
                        logger.info(f"Using evolved data for training: {data_path}")
                    else:
                        logger.warning(
                            "No examples were evolved, using original data path"
                        )
            else:
                logger.warning("Failed to initialize evolver for evol-instruct")

    # Check for auto-evol-instruct configuration
    auto_evol_config = model_config.get("auto-evol-instruct", {})
    if auto_evol_config.get("enabled", False):
        logger.info("Auto Evol-Instruct is enabled, processing automatic data evolution...")

        if not Path(evol_input_path).exists():
            logger.warning(
                f"Auto Evol-Instruct input file not found: {evol_input_path}, skipping auto evolution"
            )
        else:
            from evol_instruct import AutoEvolInstructor

            capability = auto_evol_config.get("capability", "general")
            evol_model = auto_evol_config.get("evol-model", "dolphin3:8b")
            optimizer_model = auto_evol_config.get("optimizer-model", "dolphin3:8b")

            logger.info(f"Using Auto Evol-Instruct for {capability} capability")
            logger.info(f"Evolution LLM: {evol_model}, Optimizer LLM: {optimizer_model}")

            auto_instructor = AutoEvolInstructor(
                evol_provider="ollama",
                evol_model=evol_model,
                optimizer_provider="ollama",
                optimizer_model=optimizer_model,
                ollama_url=evol_config.get("ollama", {}).get(
                    "url", "http://localhost:11434"
                ),
            )

            # Load examples for auto evolution
            input_path_obj = Path(evol_input_path)
            examples = []
            if input_path_obj.suffix == ".jsonl":
                with open(input_path_obj, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            examples.append(json.loads(line))
            elif input_path_obj.suffix == ".json":
                with open(input_path_obj, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        examples = data
                    else:
                        examples = [data]

            logger.info(
                f"Loaded {len(examples)} examples for auto evol-instruct from {evol_input_path}"
            )

            if len(examples) == 0:
                logger.warning(
                    "No input examples found for auto evol-instruct, skipping evolution"
                )
            else:
                instruction_key = data_config.get("columns", {}).get(
                    "instruction", "instruction"
                )
                input_key = data_config.get("columns", {}).get("question", "input")
                output_key = data_config.get("columns", {}).get(
                    "response", "output"
                )

                result = auto_instructor.auto_optimize_dataset(
                    examples,
                    instruction_key=instruction_key,
                    input_key=input_key,
                    output_key=output_key,
                    capability=capability,
                    mini_batch_size=auto_evol_config.get("mini-batch-size", 10),
                    dev_set_size=auto_evol_config.get("dev-set-size", 50),
                    max_optimization_steps=auto_evol_config.get("max-optimization-steps", 10),
                    num_optimizations=auto_evol_config.get("num-optimizations", 5),
                    evolution_rounds=auto_evol_config.get("evolution-rounds", 1),
                )

                evolved = result["evolved_examples"]
                logger.info(
                    f"Auto Evol-Instruct completed in {result['optimization_steps']} steps"
                )
                logger.info(f"Optimization history: {result.get('optimization_history', [])}")

                if len(evolved) > 0:
                    output_dir = auto_evol_config.get("output-dir", "data/evolved/")
                    output_path = Path(output_dir) / f"auto_evolved_{input_path_obj.name}"
                    Path(output_dir).mkdir(parents=True, exist_ok=True)
                    
                    with open(output_path, "w", encoding="utf-8") as f:
                        for example in evolved:
                            f.write(json.dumps(example, ensure_ascii=False) + "\n")
                    
                    logger.info(f"Auto evolved data saved to {output_path}")
                    data_path = str(output_path)
                    logger.info(f"Using auto evolved data for training: {data_path}")
                else:
                    logger.warning(
                        "No examples were auto evolved, using original data path"
                    )

    logger.info(f"Loading data from: {data_path}")

    if isinstance(data_path, str) and "/" in data_path and not Path(data_path).exists():
        logger.info(f"Pre-caching dataset: {data_path}")
        cache_manager.cache_dataset(data_path)

    data_loader = DataLoader(tokenizer=tokenizer, cache_manager=cache_manager)

    data_path_obj = Path(data_path)
    has_parquet_files = data_path_obj.suffix == ".parquet" or (
        data_path_obj.is_dir()
        and any(f.suffix == ".parquet" for f in data_path_obj.iterdir() if f.is_file())
    )

    if has_parquet_files:
        dataset = data_loader.load_parquet(
            data_path,
            instruction_column=data_config.get("columns", {}).get("instruction"),
            question_column=data_config.get("columns", {}).get("question"),
            response_column=data_config.get("columns", {}).get("response"),
        )
    else:
        dataset = load_dataset("json", data_files=str(data_path), split="train")

    def tokenize_function(examples):
        return tokenizer(
            examples["text"], truncation=True, padding="max_length", max_length=512
        )

    if hasattr(dataset, "map") and not hasattr(dataset, "_iterable"):
        dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
        tokenized = True
    else:
        logger.info(
            "Using streaming dataset - tokenization will happen in data collator"
        )
        tokenized = False

    if not tokenized:

        class TokenizingDataCollator:
            def __init__(self, tokenizer, max_length=512):
                self.tokenizer = tokenizer
                self.max_length = max_length

            def __call__(self, examples):
                texts = [example["text"] for example in examples]
                tokenized = self.tokenizer(
                    texts,
                    truncation=True,
                    padding="max_length",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                tokenized["labels"] = tokenized["input_ids"].clone()
                return tokenized

        data_collator = TokenizingDataCollator(tokenizer)
    else:
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )

    training_args = create_training_args(
        {**global_config, **model_config.get("training", {})},
        str(model_output_dir),
    )

    training_args.report_to = []

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    if use_lora:
        save_path = fine_tuner.save_lora_adapters("final")
        logger.info(f"LoRA adapters saved to: {save_path}")
    else:
        model.save_pretrained(str(model_output_dir / "final"))
        tokenizer.save_pretrained(str(model_output_dir / "final"))
        logger.info(f"Model saved to: {model_output_dir / 'final'}")

    logger.info(f"Training complete for {model_name}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train MicroDolphin models with fine-tuning support"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to Lisp/Clojure config file (.clj or .cl)",
    )

    parser.add_argument(
        "--model",
        type=str,
        help="Specific model to train (if not specified, trains all models)",
    )

    parser.add_argument(
        "--model-config-json",
        type=str,
        help="JSON string of model config to use instead of from config file",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output/trained_models",
        help="Output directory for trained models",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda, cpu, mps)",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        help="Override epochs from config",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        help="Override batch size from config",
    )

    parser.add_argument(
        "--learning-rate",
        type=str,
        help="Override learning rate from config",
    )

    parser.add_argument(
        "--use-lora",
        action="store_true",
        help="Enable LoRA fine-tuning",
    )

    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        help="Resume training from checkpoint",
    )

    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return 1

    logger.info(f"Loading config from: {config_path}")

    if config_path.suffix in [".clj", ".cl"]:
        config = load_config_file(config_path)
    else:
        raise ValueError(
            f"Unsupported config file format: {config_path.suffix}. Only .clj and .cl files are supported."
        )

    if args.epochs:
        config["epochs"] = args.epochs
    if args.batch_size:
        config["batch-size"] = args.batch_size
    if args.learning_rate:
        config["learning-rate"] = args.learning_rate
    if args.use_lora:
        config["lora"] = True

    config["device"] = args.device

    models = config.get("models", {})

    if args.model:
        if args.model_config_json:
            import json

            model_config = json.loads(args.model_config_json)
        elif args.model not in models:
            logger.error(f"Model not found in config: {args.model}")
            return 1
        else:
            model_config = models[args.model]
        models_to_train = {args.model: model_config}
    else:
        models_to_train = models

    if not models_to_train:
        logger.error("No models specified in config")
        return 1

    for model_name, model_config in models_to_train.items():
        try:
            train_model(
                model_name,
                model_config,
                config,
                args.output_dir,
                args.resume_from_checkpoint,
            )
        except Exception as e:
            logger.error(f"Error training {model_name}: {e}", exc_info=True)
            continue

    logger.info("All training complete!")
    return 0


if __name__ == "__main__":
    exit(main())
