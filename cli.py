import os
from pathlib import Path

from config_parser import load_config_file

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["MICRODOLPHIN_MAX_LENGTH"] = "256"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

import argparse
import json
import logging
import yaml
from typing import Dict, Any, Optional
from datasets import load_dataset, concatenate_datasets

from trainer import (
    LLMTrainer,
)
from data_loader import DataLoader
from reasoning_model import ReasoningModelConfig, ReasoningModelTrainer
from optimizers import LoRAOptimizer, OllamaDistiller
from evol_instruct import EvolInstructEvolver, EvolInstructProcessor
from hf_cache_manager import HuggingFaceCacheManager

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"


def apply_config_to_args(
    args, config: Dict[str, Any], model_name: Optional[str] = None
):
    if "device" in config:
        args.device = config["device"]
    if "epochs" in config:
        args.epochs = config["epochs"]
    if "batch_size" in config:
        args.batch_size = config["batch_size"]
    if "learning_rate" in config:
        args.learning_rate = float(config["learning_rate"])
    if "lora" in config:
        args.use_lora = config["lora"]
    if "quantize" in config:
        quantize = config["quantize"]
        if quantize == "4bit":
            args.quantize_4bit = True
            args.quantize_8bit = False
        elif quantize == "8bit":
            args.quantize_8bit = True
            args.quantize_4bit = False

    if "training" in config:
        tcfg = config["training"] or {}
        if "batch_size" in tcfg:
            args.batch_size = tcfg["batch_size"]
        if "gradient_checkpointing" in tcfg:
            args.gradient_checkpointing = bool(tcfg["gradient_checkpointing"])
        if "bf16" in tcfg:
            args.bf16 = bool(tcfg["bf16"])
        if "max_steps" in tcfg:
            args.max_steps = int(tcfg["max_steps"])
        if "max_train_samples" in tcfg:
            args.max_train_samples = int(tcfg["max_train_samples"])
        if "dataloader_workers" in tcfg:
            args.dataloader_workers = int(tcfg["dataloader_workers"])
        if "torch_compile" in tcfg:
            args.torch_compile = bool(tcfg["torch_compile"])
        if "gradient_accumulation_steps" in tcfg:
            args.gradient_accumulation_steps = int(tcfg["gradient_accumulation_steps"])
        if "use_lora" in tcfg:
            args.use_lora = bool(tcfg["use_lora"])
        if "qlora" in tcfg:
            args.qlora = bool(tcfg["qlora"])
        if "quantize" in tcfg:
            q = tcfg["quantize"]
            if q == "4bit":
                args.quantize_4bit = True
                args.quantize_8bit = False
            elif q == "8bit":
                args.quantize_8bit = True
                args.quantize_4bit = False
        if "post_quantize" in tcfg:
            args.post_quantize = bool(tcfg["post_quantize"])
        if "post_quantize_type" in tcfg:
            args.post_quantize_type = str(tcfg["post_quantize_type"])
        if "export_gguf" in tcfg:
            args.export_gguf = bool(tcfg["export_gguf"])
        if "gguf_type" in tcfg:
            args.gguf_type = str(tcfg["gguf_type"])

    if model_name and "models" in config and model_name in config["models"]:
        model_config = config["models"][model_name]

        if args.command == "train" and "data" in model_config:
            data_path = model_config["data"]
            if isinstance(data_path, list):
                args.data_path = data_path[0]
            else:
                args.data_path = data_path
        if args.command == "reasoning":
            if "reasoning" in model_config:
                reasoning_data = model_config["reasoning"]
                if isinstance(reasoning_data, list):
                    args.data_path = reasoning_data[0]
                else:
                    args.data_path = reasoning_data
        if args.command == "distill" and "distill" in model_config:
            distill_info = model_config["distill"]
            if isinstance(distill_info, dict) and "model" in distill_info:
                args.student_model = distill_info["model"]
            elif isinstance(distill_info, str):
                args.student_model = distill_info

        if "training" in model_config:
            mt = model_config["training"] or {}
            if "batch_size" in mt:
                args.batch_size = mt["batch_size"]
            if "gradient_checkpointing" in mt:
                args.gradient_checkpointing = bool(mt["gradient_checkpointing"])
            if "bf16" in mt:
                args.bf16 = bool(mt["bf16"])
            if "max_steps" in mt:
                args.max_steps = int(mt["max_steps"])
            if "max_train_samples" in mt:
                args.max_train_samples = int(mt["max_train_samples"])
            if "dataloader_workers" in mt:
                args.dataloader_workers = int(mt["dataloader_workers"])
            if "torch_compile" in mt:
                args.torch_compile = bool(mt["torch_compile"])
            if "gradient_accumulation_steps" in mt:
                args.gradient_accumulation_steps = int(
                    mt["gradient_accumulation_steps"]
                )
            if "use_lora" in mt:
                args.use_lora = bool(mt["use_lora"])
            if "qlora" in mt:
                args.qlora = bool(mt["qlora"])
            if "quantize" in mt:
                q = mt["quantize"]
                if q == "4bit":
                    args.quantize_4bit = True
                    args.quantize_8bit = False
                elif q == "8bit":
                    args.quantize_8bit = True
                    args.quantize_4bit = False

        ens_name = model_config.get("ensemble") or model_config.get("ensemble_dataset")
        if ens_name:
            args.base_ensemble = ens_name

    return args


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded config from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load config from {config_path}: {e}")
        raise


def load_reasoning_cot_dataset(yaml_path: str):
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        examples = []

        for item in data:
            question = item.get("question", "")
            steps = item.get("steps", [])
            answer = item.get("answer", "")

            reasoning_text = ""
            if isinstance(steps, list):
                for step in steps:
                    if isinstance(step, str):
                        reasoning_text += step + "\n"
                    elif isinstance(step, dict):
                        for key, value in step.items():
                            reasoning_text += f"{key}: {value}\n"
            else:
                reasoning_text = str(steps)

            examples.append(
                {
                    "question": question,
                    "reasoning": reasoning_text.strip(),
                    "answer": answer,
                }
            )

        from datasets import Dataset

        formatted_texts = []
        for example in examples:
            question = example.get("question", "")
            reasoning = example.get("reasoning", "")
            answer = example.get("answer", "")

            text = f"Q: {question}\n<reasoning>\n{reasoning}\n<answer>\n{answer}"

            formatted_texts.append(text)

        dataset = Dataset.from_list([{"text": text} for text in formatted_texts])

        logger.info(f"Loaded {len(examples)} reasoning examples from {yaml_path}")
        return dataset

    except Exception as e:
        logger.error(f"Failed to load reasoning COT dataset: {e}")
        raise


def combine_weighted_datasets(datasets, weights):
    from datasets import concatenate_datasets, DatasetDict
    import random

    if len(datasets) != len(weights):
        raise ValueError("Number of datasets must match number of weights")

    total_weight = sum(weights)
    normalized_weights = [w / total_weight for w in weights]

    if any(isinstance(ds, dict) for ds in datasets):
        combined = {}
        split_names = ["train", "test"]

        for split_name in split_names:
            split_datasets = []
            split_weights = []

            for ds, weight in zip(datasets, normalized_weights):
                if isinstance(ds, dict) and split_name in ds:
                    split_datasets.append(ds[split_name])
                    split_weights.append(weight)
                elif not isinstance(ds, dict):
                    split_datasets.append(ds)
                    split_weights.append(weight)

            if split_datasets:
                sampled_datasets = []
                for ds, weight in zip(split_datasets, split_weights):
                    sample_size = int(len(ds) * weight)
                    if sample_size > 0:
                        all_indices = list(range(len(ds)))
                        sampled_indices = random.sample(
                            all_indices, min(sample_size, len(all_indices))
                        )
                        sampled_datasets.append(ds.select(sampled_indices))

                if sampled_datasets:
                    combined[split_name] = concatenate_datasets(sampled_datasets)

        return DatasetDict(combined) if combined else DatasetDict()
    else:
        sampled_datasets = []
        for ds, weight in zip(datasets, normalized_weights):
            sample_size = int(len(ds) * weight)
            if sample_size > 0:
                all_indices = list(range(len(ds)))
                sampled_indices = random.sample(
                    all_indices, min(sample_size, len(all_indices))
                )
                sampled_datasets.append(ds.select(sampled_indices))

        return (
            concatenate_datasets(sampled_datasets) if sampled_datasets else datasets[0]
        )


def train_command(args):
    config = None
    if hasattr(args, "config") and args.config:
        config = load_yaml_config(args.config)
        args = apply_config_to_args(args, config, getattr(args, "model", None))

    if not getattr(args, "model", None):
        raise ValueError("Model name is required. Specify with --model or in config.")
    if not getattr(args, "data_path", None):
        raise ValueError(
            "Data path is required. Specify with positional argument or in config."
        )

    logger.info(f"Training model: {args.model}")

    instruction_col = None
    question_col = None
    response_col = None

    if config and "models" in config and args.model in config["models"]:
        model_config = config["models"][args.model]
        if "data_columns" in model_config:
            col_map = model_config["data_columns"]
            instruction_col = col_map.get("instruction")
            question_col = col_map.get("question")
            response_col = col_map.get("response")
            logger.info(
                f"Using column mappings: instruction={instruction_col}, question={question_col}, response={response_col}"
            )

    data_loader = DataLoader()

    cot_data_sources = []
    if config and "models" in config and args.model in config["models"]:
        model_config = config["models"][args.model]
        if "cot_data" in model_config:
            cot_data_sources = model_config["cot_data"]

    streaming = False

    main_dataset = None
    from pathlib import Path

    data_path_obj = Path(args.data_path)

    if getattr(args, "base_ensemble", None):
        if (
            not config
            or "ensembles" not in config
            or args.base_ensemble not in config["ensembles"]
        ):
            raise ValueError(f"Ensemble '{args.base_ensemble}' not found in config")
        ensemble_cfg = config["ensembles"][args.base_ensemble]
        logger.info(f"Building ensemble dataset '{args.base_ensemble}'")
        main_dataset = DataLoader().build_ensemble_dataset(
            ensemble_cfg, default_split_ratio=0.9
        )
        args.dataloader_workers = 0
        args.torch_compile = False
        if getattr(args, "gradient_accumulation_steps", 1) > 4:
            logger.warning(
                f"Reducing gradient_accumulation_steps from {args.gradient_accumulation_steps} to 4 for ensemble safety"
            )
            args.gradient_accumulation_steps = 4
        logger.info(
            "Ensemble memory safety: disabled torch_compile, workers=0, reduced accumulation"
        )
    elif data_path_obj.is_dir():
        main_dataset = data_loader.load_parquet(
            args.data_path,
            text_column="text",
            instruction_column=instruction_col,
            question_column=question_col,
            response_column=response_col,
            split_ratio=0.9,
            streaming=streaming,
        )
    elif args.data_path.endswith(".parquet"):
        main_dataset = data_loader.load_parquet(
            args.data_path,
            text_column="text",
            instruction_column=instruction_col,
            question_column=question_col,
            response_column=response_col,
            split_ratio=0.9,
            streaming=streaming,
        )
    elif args.data_path.endswith(".json") or args.data_path.endswith(".jsonl"):
        main_dataset = data_loader.load_json(
            args.data_path, split_ratio=0.9, streaming=streaming
        )
    elif args.data_path.endswith(".csv"):
        main_dataset = data_loader.load_csv(
            args.data_path, split_ratio=0.9, streaming=streaming
        )
    elif args.data_path.endswith(".yaml") or args.data_path.endswith(".yml"):
        main_dataset = load_reasoning_cot_dataset(args.data_path)
    else:
        raise ValueError(f"Unsupported data format: {args.data_path}")

    if cot_data_sources:
        logger.info(f"Loading {len(cot_data_sources)} CoT data sources")

        all_datasets = [main_dataset]
        all_weights = [1.0]

        for cot_source in cot_data_sources:
            cot_path = cot_source["path"]
            cot_type = cot_source.get("type", "cot")
            weight = cot_source.get("weight", 1.0)

            logger.info(
                f"Loading CoT data from {cot_path} (type: {cot_type}, weight: {weight})"
            )

            if cot_type == "cot":
                cot_dataset = data_loader.load_cot_yaml(
                    cot_path, text_column="text", split_ratio=0.9
                )
            elif cot_type == "parquet":
                cot_dataset = data_loader.load_parquet(
                    cot_path, text_column="text", streaming=streaming
                )
            elif cot_type == "json":
                cot_dataset = data_loader.load_json(cot_path, streaming=streaming)
            elif cot_type == "jsonl":
                cot_dataset = data_loader.load_cot_jsonl(
                    cot_path, text_column="text", split_ratio=0.9, streaming=streaming
                )
            elif cot_type == "csv":
                cot_dataset = data_loader.load_csv(cot_path, streaming=streaming)
            else:
                logger.warning(f"Unsupported CoT data type: {cot_type}")
                continue

            all_datasets.append(cot_dataset)
            all_weights.append(weight)

        if len(all_datasets) > 1:
            dataset = combine_weighted_datasets(all_datasets, all_weights)
            logger.info(f"Combined datasets with weights: {all_weights}")
        else:
            dataset = main_dataset
    else:
        dataset = main_dataset

    model_config_dict = None
    base_tokenizer = "gpt2"
    from_scratch = True

    if config and "models" in config and args.model in config["models"]:
        model_cfg = config["models"][args.model]
        if "architecture" in model_cfg:
            model_config_dict = model_cfg["architecture"]
        if "base_tokenizer" in model_cfg:
            base_tokenizer = model_cfg["base_tokenizer"]
        if "from_scratch" in model_cfg:
            from_scratch = model_cfg["from_scratch"]
        if "base_model" in model_cfg:
            args.base_model = model_cfg["base_model"]
        if "post_quantize" in model_cfg:
            args.post_quantize = bool(model_cfg["post_quantize"])
        if "post_quantize_type" in model_cfg:
            args.post_quantize_type = str(model_cfg["post_quantize_type"])
        if "export_gguf" in model_cfg:
            args.export_gguf = bool(model_cfg["export_gguf"])
        if "gguf_type" in model_cfg:
            args.gguf_type = str(model_cfg["gguf_type"])

    if hasattr(args, "from_scratch"):
        from_scratch = args.from_scratch
    if hasattr(args, "base_tokenizer"):
        base_tokenizer = args.base_tokenizer

    if getattr(args, "qlora", False):
        logger.info("QLoRA enabled: using 4-bit quantization + LoRA")
        args.quantize_4bit = True
        args.use_lora = True
        from_scratch = False

    logger.info(
        f"Training from scratch: {from_scratch}, Base tokenizer: {base_tokenizer}"
    )

    actual_model_name = args.model
    if not from_scratch and hasattr(args, "base_model") and args.base_model:
        actual_model_name = args.base_model
        logger.info(
            f"Using configured base model for pretrained run: {actual_model_name}"
        )

    trainer = LLMTrainer(
        model_name=actual_model_name,
        output_dir=args.output_dir,
        device=args.device,
        load_in_4bit=getattr(args, "quantize_4bit", False)
        if not from_scratch
        else False,
        load_in_8bit=getattr(args, "quantize_8bit", False)
        if not from_scratch
        else False,
        from_scratch=from_scratch,
        base_tokenizer=base_tokenizer,
        model_config=model_config_dict,
    )

    if getattr(args, "use_lora", False):
        trainer.model = LoRAOptimizer.apply_lora(trainer.model)

    data_loader = DataLoader(tokenizer=trainer.tokenizer)

    dataset = data_loader.preprocess_for_training(dataset)

    results = trainer.train(
        train_dataset=dataset["train"] if isinstance(dataset, dict) else dataset,
        eval_dataset=dataset["test"] if isinstance(dataset, dict) else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_checkpointing=getattr(args, "gradient_checkpointing", False),
        use_lora=getattr(args, "use_lora", False),
        bf16=getattr(args, "bf16", False),
        max_steps=getattr(args, "max_steps", None),
        max_train_samples=getattr(args, "max_train_samples", None),
        dataloader_num_workers=getattr(args, "dataloader_workers", 4),
        torch_compile=getattr(args, "torch_compile", False),
        gradient_accumulation_steps=getattr(args, "gradient_accumulation_steps", 1),
        post_quantize=getattr(args, "post_quantize", False),
        post_quantize_type=getattr(args, "post_quantize_type", "4bit"),
        export_gguf=getattr(args, "export_gguf", False),
        gguf_type=getattr(args, "gguf_type", "q4_0"),
    )

    logger.info(f"Training complete. Results: {results}")

    if data_path_obj.is_dir():
        main_dataset = data_loader.load_parquet(
            args.data_path,
            text_column="text",
            instruction_column=instruction_col,
            question_column=question_col,
            response_column=response_col,
            split_ratio=0.9,
            streaming=streaming,
        )
    elif args.data_path.endswith(".parquet"):
        main_dataset = data_loader.load_parquet(
            args.data_path,
            text_column="text",
            instruction_column=instruction_col,
            question_column=question_col,
            response_column=response_col,
            split_ratio=0.9,
            streaming=streaming,
        )
    elif args.data_path.endswith(".json") or args.data_path.endswith(".jsonl"):
        main_dataset = data_loader.load_json(
            args.data_path, split_ratio=0.9, streaming=streaming
        )
    elif args.data_path.endswith(".csv"):
        main_dataset = data_loader.load_csv(
            args.data_path, split_ratio=0.9, streaming=streaming
        )
    elif args.data_path.endswith(".yaml") or args.data_path.endswith(".yml"):
        main_dataset = load_reasoning_cot_dataset(args.data_path)
    else:
        raise ValueError(f"Unsupported data format: {args.data_path}")

    if cot_data_sources:
        logger.info(f"Loading {len(cot_data_sources)} CoT data sources")

        all_datasets = [main_dataset]
        all_weights = [1.0]

        for cot_source in cot_data_sources:
            cot_path = cot_source["path"]
            cot_type = cot_source.get("type", "cot")
            weight = cot_source.get("weight", 1.0)

            logger.info(
                f"Loading CoT data from {cot_path} (type: {cot_type}, weight: {weight})"
            )

            if cot_type == "cot":
                cot_dataset = data_loader.load_cot_yaml(
                    cot_path, text_column="text", split_ratio=0.9
                )
            elif cot_type == "parquet":
                cot_dataset = data_loader.load_parquet(
                    cot_path, text_column="text", streaming=streaming
                )
            elif cot_type == "json":
                cot_dataset = data_loader.load_json(cot_path, streaming=streaming)
            elif cot_type == "jsonl":
                cot_dataset = data_loader.load_cot_jsonl(
                    cot_path, text_column="text", split_ratio=0.9, streaming=streaming
                )
            elif cot_type == "csv":
                cot_dataset = data_loader.load_csv(cot_path, streaming=streaming)
            else:
                logger.warning(f"Unsupported CoT data type: {cot_type}")
                continue

            all_datasets.append(cot_dataset)
            all_weights.append(weight)

        if len(all_datasets) > 1:
            dataset = combine_weighted_datasets(all_datasets, all_weights)
            logger.info(f"Combined datasets with weights: {all_weights}")
        else:
            dataset = main_dataset
    else:
        dataset = main_dataset

    model_config_dict = None
    base_tokenizer = "gpt2"
    from_scratch = True

    if config and "models" in config and args.model in config["models"]:
        model_cfg = config["models"][args.model]
        if "architecture" in model_cfg:
            model_config_dict = model_cfg["architecture"]
        if "base_tokenizer" in model_cfg:
            base_tokenizer = model_cfg["base_tokenizer"]
        if "from_scratch" in model_cfg:
            from_scratch = model_cfg["from_scratch"]
        if "base_model" in model_cfg:
            args.base_model = model_cfg["base_model"]
        if "post_quantize" in model_cfg:
            args.post_quantize = bool(model_cfg["post_quantize"])
        if "post_quantize_type" in model_cfg:
            args.post_quantize_type = str(model_cfg["post_quantize_type"])
        if "export_gguf" in model_cfg:
            args.export_gguf = bool(model_cfg["export_gguf"])
        if "gguf_type" in model_cfg:
            args.gguf_type = str(model_cfg["gguf_type"])

    if hasattr(args, "from_scratch"):
        from_scratch = args.from_scratch
    if hasattr(args, "base_tokenizer"):
        base_tokenizer = args.base_tokenizer

    logger.info(
        f"Training from scratch: {from_scratch}, Base tokenizer: {base_tokenizer}"
    )

    actual_model_name = args.model
    if not from_scratch and hasattr(args, "base_model") and args.base_model:
        actual_model_name = args.base_model
        logger.info(
            f"Using configured base model for pretrained run: {actual_model_name}"
        )

    trainer = LLMTrainer(
        model_name=actual_model_name,
        output_dir=args.output_dir,
        device=args.device,
        load_in_4bit=getattr(args, "quantize_4bit", False)
        if not from_scratch
        else False,
        load_in_8bit=getattr(args, "quantize_8bit", False)
        if not from_scratch
        else False,
        from_scratch=from_scratch,
        base_tokenizer=base_tokenizer,
        model_config=model_config_dict,
    )

    if getattr(args, "use_lora", False):
        trainer.model = LoRAOptimizer.apply_lora(trainer.model)

    data_loader = DataLoader(tokenizer=trainer.tokenizer)

    dataset = data_loader.preprocess_for_training(dataset)

    results = trainer.train(
        train_dataset=dataset["train"] if isinstance(dataset, dict) else dataset,
        eval_dataset=dataset["test"] if isinstance(dataset, dict) else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_checkpointing=getattr(args, "gradient_checkpointing", False),
        use_lora=getattr(args, "use_lora", False),
        bf16=getattr(args, "bf16", False),
        max_steps=getattr(args, "max_steps", None),
        max_train_samples=getattr(args, "max_train_samples", None),
        dataloader_num_workers=getattr(args, "dataloader_workers", 4),
        torch_compile=getattr(args, "torch_compile", False),
        gradient_accumulation_steps=getattr(args, "gradient_accumulation_steps", 1),
        post_quantize=getattr(args, "post_quantize", False),
        post_quantize_type=getattr(args, "post_quantize_type", "4bit"),
        export_gguf=getattr(args, "export_gguf", False),
        gguf_type=getattr(args, "gguf_type", "q4_0"),
    )

    logger.info(f"Training complete. Results: {results}")


def reasoning_command(args):
    config = None
    if hasattr(args, "config") and args.config:
        config = load_yaml_config(args.config)
        args = apply_config_to_args(args, config, getattr(args, "model", None))

    if args.action == "train":
        if not getattr(args, "model", None):
            raise ValueError(
                "Model name is required. Specify with --model or in config."
            )
        if not getattr(args, "data_path", None):
            raise ValueError(
                "Data path is required. Specify with --data-path or in config."
            )

        logger.info("Training reasoning model...")

        instruction_col = None
        question_col = None
        response_col = None

        if config and "models" in config and args.model in config["models"]:
            model_config = config["models"][args.model]
            if "data_columns" in model_config:
                col_map = model_config["data_columns"]
                instruction_col = col_map.get("instruction")
                question_col = col_map.get("question")
                response_col = col_map.get("response")
                logger.info(
                    f"Using column mappings: instruction={instruction_col}, question={question_col}, response={response_col}"
                )

        data_loader = DataLoader()

        from pathlib import Path

        data_path_obj = Path(args.data_path) if args.data_path else None

        if hasattr(args, "reasoning_config") and args.reasoning_config:
            dataset = load_reasoning_cot_dataset(args.reasoning_config)
        elif args.data_path and (
            args.data_path.endswith(".yaml") or args.data_path.endswith(".yml")
        ):
            dataset = load_reasoning_cot_dataset(args.data_path)
        elif args.data_path and data_path_obj and data_path_obj.is_dir():
            dataset = data_loader.load_parquet(
                args.data_path,
                text_column="text",
                instruction_column=instruction_col,
                question_column=question_col,
                response_column=response_col,
            )
        elif args.data_path and args.data_path.endswith(".parquet"):
            dataset = data_loader.load_parquet(
                args.data_path,
                text_column="text",
                instruction_column=instruction_col,
                question_column=question_col,
                response_column=response_col,
            )
        else:
            raise ValueError(
                f"Unsupported data format or missing data path: {args.data_path}"
            )

        trainer = ReasoningModelTrainer(
            model_name=args.model,
            output_dir=args.output_dir,
            reasoning_token=getattr(args, "reasoning_token", "<reasoning>"),
            answer_token=getattr(args, "answer_token", "<answer>"),
        )

        dataset = data_loader.preprocess_for_training(dataset)

        results = trainer.train(
            train_dataset=dataset["train"] if isinstance(dataset, dict) else dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

        config_obj = ReasoningModelConfig(
            model_name=args.model,
            output_dir=args.output_dir,
            reasoning_token=getattr(args, "reasoning_token", "<reasoning>"),
            answer_token=getattr(args, "answer_token", "<answer>"),
        )
        config_obj.save_json(f"{args.output_dir}/config.json")

        logger.info("Reasoning model training complete")

    elif args.action == "generate":
        logger.info("Generating reasoning output...")

        trainer = ReasoningModelTrainer(
            model_name=args.model,
            output_dir=args.output_dir,
        )

        result = trainer.generate_reasoning(
            args.question,
            max_reasoning_tokens=getattr(args, "max_reasoning_tokens", 200),
            max_answer_tokens=getattr(args, "max_answer_tokens", 100),
        )

        print(f"Question: {result['question']}")
        if result["reasoning"]:
            print(f"Reasoning: {result['reasoning']}")
        print(f"Answer: {result['answer']}")


def generate_command(args):
    config = None
    if hasattr(args, "config") and args.config:
        config = load_yaml_config(args.config)
        args = apply_config_to_args(args, config, getattr(args, "model", None))

    if not getattr(args, "prompt", None):
        raise ValueError("Prompt is required. Specify as positional argument.")

    models_list = []
    weights = None

    if getattr(args, "models", None):
        models_list = [m.strip() for m in args.models.split(",") if m.strip()]
    elif getattr(args, "ensemble", None):
        if (
            not config
            or "ensembles" not in config
            or args.ensemble not in config["ensembles"]
        ):
            raise ValueError(
                "Ensemble name not found in config. Provide --models or add an 'ensembles' entry to the YAML."
            )
        ensemble_cfg = config["ensembles"][args.ensemble]
        members = ensemble_cfg.get("members", [])
        models_list = [m["model"] if isinstance(m, dict) else m for m in members]
        weights = [
            m.get("weight", 1.0) if isinstance(m, dict) else 1.0 for m in members
        ]

    if not models_list:
        if not getattr(args, "model", None):
            raise ValueError(
                "Model name is required when not using an ensemble. Specify with --model or --models or in config."
            )
        models_list = [args.model]

    logger.info(f"Generating with models: {models_list}")

    def resolve_actual_model(name):
        if config and "models" in config and name in config["models"]:
            mc = config["models"][name]
            if not mc.get("from_scratch", True) and mc.get("base_model"):
                return mc.get("base_model")
        return name

    trainers = {}
    for m in models_list:
        actual = resolve_actual_model(m)
        try:
            trainers[m] = LLMTrainer(model_name=actual, output_dir=args.output_dir)
        except Exception as e:
            logger.error(
                f"Failed to initialize model '{m}' (resolved to '{actual}'): {e}"
            )
            raise

    ensemble_samples = getattr(args, "ensemble_samples", 3)
    candidates = []
    model_to_candidates = {}
    for m, trainer in trainers.items():
        try:
            out = trainer.generate(
                prompt=args.prompt,
                max_new_tokens=getattr(args, "max_tokens", 100),
                temperature=getattr(args, "temperature", 0.7),
                top_p=getattr(args, "top_p", 0.9),
                num_return_sequences=ensemble_samples,
            )
            if isinstance(out, list):
                model_to_candidates[m] = out
                candidates.extend(out)
            else:
                model_to_candidates[m] = [out]
                candidates.append(out)
        except Exception as e:
            logger.warning(f"Model {m} failed to generate: {e}")

    unique_candidates = list(dict.fromkeys(candidates))

    selected = None
    if getattr(args, "ensemble_method", "avg_logprob") == "voting":
        vote_counts = {c: 0 for c in unique_candidates}
        for m, outs in model_to_candidates.items():
            for o in outs:
                if o in vote_counts:
                    vote_counts[o] += 1
        best = max(vote_counts.items(), key=lambda kv: kv[1])
        if best[1] > 1:
            selected = best[0]
        else:
            logger.info("No clear voting winner; falling back to avg_logprob")

    if selected is None:
        weights_list = weights if weights else [1.0] * len(models_list)
        model_weights = {m: w for m, w in zip(models_list, weights_list)}

        best_score = float("-inf")
        for c in unique_candidates:
            total = 0.0
            for m, trainer in trainers.items():
                try:
                    sc = trainer.score_completion(args.prompt, c)
                except Exception as e:
                    logger.warning(f"Scoring failed for model {m} on candidate: {e}")
                    sc = float("-inf")
                total += sc * model_weights.get(m, 1.0)
            if total > best_score:
                best_score = total
                selected = c

    print(selected)


def distill_command(args):
    config = None
    if hasattr(args, "config") and args.config:
        config = load_yaml_config(args.config)
        args = apply_config_to_args(args, config, getattr(args, "student_model", None))

    if not getattr(args, "data_path", None):
        raise ValueError(
            "Data path is required. Specify with --data-path or in config."
        )
    if not getattr(args, "student_model", None):
        raise ValueError(
            "Student model is required. Specify with --student-model or in config."
        )

    logger.info("Starting knowledge distillation...")

    distiller = OllamaDistiller(
        ollama_url=getattr(args, "ollama_url", "http://localhost:11434"),
        teacher_model=getattr(args, "teacher_model", "mistral"),
    )

    models = distiller.get_available_models()
    logger.info(f"Available models: {models}")

    if args.action == "distill":
        data_loader = DataLoader()
        base_dataset = data_loader.load_parquet(args.data_path)

        distillation_dataset = distiller.create_distillation_dataset(
            base_dataset["train"] if isinstance(base_dataset, dict) else base_dataset,
            sample_size=getattr(args, "sample_size", None),
        )

        trainer = LLMTrainer(
            model_name=args.student_model,
            output_dir=args.output_dir,
        )

        dataset = data_loader.preprocess_for_training(distillation_dataset)
        results = trainer.train(
            train_dataset=dataset["train"] if isinstance(dataset, dict) else dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

        logger.info("Distillation complete")


def evol_instruct_command(args):
    from pathlib import Path

    config = None
    if hasattr(args, "config") and args.config:
        config = load_yaml_config(args.config)
        model_name = getattr(args, "model", None)
        args = apply_config_to_args(args, config, model_name)

    if not getattr(args, "data_path", None):
        raise ValueError(
            "Data path is required. Specify with --data-path or in config."
        )

    model_name = getattr(args, "model", None)
    logger.info(f"Starting evol-instruct on data: {args.data_path}")

    evol_config = {}
    if config and model_name and "models" in config and model_name in config["models"]:
        model_cfg = config["models"][model_name]
        if "evol-instruct" in model_cfg:
            evol_config = model_cfg["evol-instruct"]

    if hasattr(args, "provider") and args.provider:
        evol_config["provider"] = args.provider
    if hasattr(args, "model_arg") and args.model_arg:
        evol_config["ollama"] = evol_config.get("ollama", {})
        evol_config["ollama"]["model"] = args.model_arg
    if hasattr(args, "strategies") and args.strategies:
        evol_config["strategies"] = args.strategies
    if hasattr(args, "sample_size") and args.sample_size:
        evol_config["sample_size"] = args.sample_size

    provider = evol_config.get("provider", "ollama")
    strategies = evol_config.get("strategies", ["complexify", "deepen"])
    sample_size = evol_config.get("sample_size", None)
    output_dir = evol_config.get("output_dir", "data/evolved/")
    output_format = evol_config.get("output_format", "jsonl")

    evolver = None
    if provider == "ollama":
        ollama_cfg = evol_config.get("ollama", {})
        evolver = EvolInstructEvolver(
            provider="ollama",
            model=ollama_cfg.get("model", "dolphin3:8b"),
            ollama_url=ollama_cfg.get("url", "http://localhost:11434"),
            temperature=float(getattr(args, "temperature", 0.7)),
            max_tokens=int(getattr(args, "max_tokens", 512)),
        )
    elif provider == "huggingface":
        hf_cfg = evol_config.get("huggingface", {})
        evolver = EvolInstructEvolver(
            provider="huggingface",
            hf_model=hf_cfg.get("model", "mistralai/Mistral-7B-Instruct-v0.2"),
            hf_api_token=hf_cfg.get("api_token"),
            temperature=float(getattr(args, "temperature", 0.7)),
            max_tokens=int(getattr(args, "max_tokens", 512)),
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    data_path = Path(args.data_path)
    examples = []

    if data_path.suffix == ".jsonl":
        logger.info(f"Loading JSONL data from {data_path}")
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    examples.append(json.loads(line))
    elif data_path.suffix == ".json":
        logger.info(f"Loading JSON data from {data_path}")
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                examples = data
            elif isinstance(data, dict) and "examples" in data:
                examples = data["examples"]
            else:
                examples = [data]
    else:
        raise ValueError(
            f"Unsupported data format: {data_path.suffix}. Use .jsonl or .json"
        )

    logger.info(f"Loaded {len(examples)} examples from {data_path}")

    instruction_key = evol_config.get("instruction_key", "instruction")
    if config and model_name and "models" in config and model_name in config["models"]:
        model_cfg = config["models"][model_name]
        if "data_columns" in model_cfg:
            cols = model_cfg["data_columns"]
            instruction_key = cols.get("instruction", instruction_key)

    input_key = evol_config.get("input_key", "input")
    output_key = evol_config.get("output_key", "output")

    use_cot_flag = getattr(args, "use_cot", False) or evol_config.get("use_cot", False)
    cot_paths_cli = getattr(args, "cot_path", None)

    auto_evol_config = {}
    if config and model_name and "models" in config and model_name in config["models"]:
        model_cfg = config["models"][model_name]
        if "auto-evol-instruct" in model_cfg:
            auto_evol_config = model_cfg["auto-evol-instruct"]

    use_auto = auto_evol_config.get("enabled", False)

    cot_sources = []
    if cot_paths_cli:
        cot_sources = [{"path": cot_paths_cli, "type": "cot", "weight": 1.0}]
    elif (
        config and model_name and "models" in config and model_name in config["models"]
    ):
        model_cfg = config["models"][model_name]
        cot_sources = model_cfg.get("cot_data", []) or []

    if use_cot_flag and cot_sources:
        logger.info(
            f"Using CoT sources to generate instructions from CoT (sources: {len(cot_sources)})"
        )
        data_loader = DataLoader()
    else:
        cot_sources = []

    if use_auto:
        from evol_instruct import AutoEvolInstructor

        capability = auto_evol_config.get("capability", "general")
        evol_model = auto_evol_config.get("evol_model", "dolphin3:8b")
        optimizer_model = auto_evol_config.get("optimizer_model", "dolphin3:8b")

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

        result = auto_instructor.auto_optimize_dataset(
            examples,
            instruction_key=instruction_key,
            input_key=input_key,
            output_key=output_key,
            capability=capability,
            mini_batch_size=auto_evol_config.get("mini_batch_size", 10),
            dev_set_size=auto_evol_config.get("dev_set_size", 50),
            max_optimization_steps=auto_evol_config.get("max_optimization_steps", 10),
            num_optimizations=auto_evol_config.get("num_optimizations", 5),
            evolution_rounds=auto_evol_config.get("evolution_rounds", 1),
        )

        evolved = result["evolved_examples"]
        logger.info(
            f"Auto Evol-Instruct completed in {result['optimization_steps']} steps"
        )
        logger.info(f"Optimization history: {result.get('optimization_history', [])}")
    else:
        processor = EvolInstructProcessor(evolver)
        logger.info(f"Evolving instructions with strategies: {strategies}")
        evolved = processor.evolve_dataset(
            examples,
            instruction_key=instruction_key,
            input_key=input_key,
            output_key=output_key,
            strategies=strategies,
            sample_size=sample_size,
        )

    output_path = Path(output_dir) / data_path.name
    processor = EvolInstructProcessor(evolver) if not use_auto else None

    if processor:
        processor.save_evolved_dataset(evolved, str(output_path), format=output_format)
    else:
        output_path_obj = Path(output_dir)
        output_path_obj.mkdir(parents=True, exist_ok=True)
        output_file = output_path_obj / data_path.name

        if output_format == "jsonl":
            with open(output_file, "w", encoding="utf-8") as f:
                for example in evolved:
                    f.write(json.dumps(example, ensure_ascii=False) + "\n")
        else:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(evolved, f, ensure_ascii=False, indent=2)

    logger.info(f"Evolved dataset saved to {output_path}")


def ensemble_train_command(args):
    if getattr(args, "ensemble", None) is None and getattr(args, "ensemble_name", None):
        args.ensemble = args.ensemble_name
    if getattr(args, "target_model", None) is None and getattr(
        args, "target_model_name", None
    ):
        args.target_model = args.target_model_name

    config = None
    if hasattr(args, "config") and args.config:
        config = load_yaml_config(args.config)
        args = apply_config_to_args(args, config, args.target_model)

    logger.info(
        f"Starting ensemble-train: ensemble={args.ensemble}, target={args.target_model}"
    )

    if not args.ensemble:
        raise ValueError("Ensemble name is required (pass as positional or --ensemble)")
    if not args.target_model:
        raise ValueError(
            "Target model is required (pass as positional or --target-model)"
        )
    if (
        not config
        or "ensembles" not in config
        or args.ensemble not in config["ensembles"]
    ):
        raise ValueError(f"Ensemble '{args.ensemble}' not found in config")

    ensemble_cfg = config["ensembles"][args.ensemble]
    members = ensemble_cfg.get("members", [])
    ensemble_models = [m["model"] if isinstance(m, dict) else m for m in members]
    weights = [m.get("weight", 1.0) if isinstance(m, dict) else 1.0 for m in members]

    logger.info(f"Ensemble members: {ensemble_models} with weights {weights}")

    data_loader = DataLoader()
    all_datasets = []

    ensemble_data = ensemble_cfg.get("data", [])
    if ensemble_data:
        logger.info(f"Loading ensemble datasets using build_ensemble_dataset")
        try:
            base_dataset = data_loader.build_ensemble_dataset(
                ensemble_cfg, default_split_ratio=1.0
            )
            all_datasets = [base_dataset]
            logger.info(
                f"Successfully built ensemble dataset with {len(base_dataset) if hasattr(base_dataset, '__len__') else 'unknown'} examples"
            )
        except Exception as e:
            logger.error(f"Failed to build ensemble dataset: {e}")
            raise

    if not all_datasets:
        raise ValueError("No datasets loaded from config")

    base_dataset = all_datasets[0]

    ensemble_training = ensemble_cfg.get("training", {})
    ensemble_optimization = ensemble_cfg.get("optimization", {})

    optimization_method = ensemble_optimization.get(
        "method", getattr(args, "optimization", "refine")
    )
    generate_from_web = ensemble_optimization.get(
        "generate_from_web", getattr(args, "generate_from_web", False)
    )
    generate_from_topics = ensemble_optimization.get(
        "generate_from_topics", getattr(args, "generate_from_topics", None) or []
    )
    split_parquet = ensemble_optimization.get(
        "split_parquet", getattr(args, "split_parquet", False)
    )
    shard_size = ensemble_optimization.get(
        "shard_size", getattr(args, "shard_size", 10000)
    )

    if optimization_method != "none":
        logger.info(f"Applying optimization: {optimization_method}")

        if optimization_method == "refine":
            logger.warning(
                "Refine optimization skipped due to CUDA compatibility. Using safe length-based filtering instead."
            )
            optimization_method = "safe_filter"

        if optimization_method == "safe_filter":
            import gc
            import torch
            import pyarrow as pa
            import pyarrow.parquet as pq
            from pathlib import Path
            from datasets import Dataset

            logger.info(
                "Filtering dataset: removing examples with sequences > model max_length (streaming to disk)"
            )

            max_seq_length = 1024
            if config and "models" in config and args.target_model in config["models"]:
                model_cfg = config["models"][args.target_model]
                if (
                    "architecture" in model_cfg
                    and "n_positions" in model_cfg["architecture"]
                ):
                    max_seq_length = model_cfg["architecture"]["n_positions"]

            logger.info(f"Using max_seq_length: {max_seq_length}")

            temp_output_dir = Path(args.output_dir) / ".temp_filtered"
            temp_output_dir.mkdir(parents=True, exist_ok=True)
            temp_parquet_path = temp_output_dir / "filtered.parquet"

            batch_size = 1000
            parquet_writer = None
            schema = None
            skipped = 0
            kept = 0

            logger.info(f"Streaming filtered output to: {temp_parquet_path}")

            for batch_start in range(0, len(base_dataset), batch_size):
                batch_end = min(batch_start + batch_size, len(base_dataset))
                batch_examples = []

                for i in range(batch_start, batch_end):
                    try:
                        example = base_dataset[i]
                        text = (
                            example.get("text", "")
                            or example.get("input", "")
                            or example.get("question", "")
                        )
                        if not text or len(text) == 0:
                            skipped += 1
                            continue

                        est_tokens = len(text) // 4 + 50

                        if est_tokens > max_seq_length:
                            safe_length = max_seq_length * 4 - 200
                            truncated_text = text[:safe_length]
                            example_copy = dict(example)
                            example_copy["text"] = truncated_text
                            batch_examples.append(example_copy)
                            skipped += 1
                        else:
                            batch_examples.append(example)
                            kept += 1
                    except Exception as e:
                        logger.debug(f"Error processing example {i}: {e}")
                        skipped += 1

                if batch_examples:
                    batch_dataset = Dataset.from_list(batch_examples)

                    if parquet_writer is None:
                        schema = pa.Schema.from_pandas(batch_dataset.to_pandas())

                    batch_table = batch_dataset.to_pandas()
                    table = pa.Table.from_pandas(batch_table, schema=schema)

                    if parquet_writer is None:
                        parquet_writer = pq.ParquetWriter(
                            str(temp_parquet_path), schema
                        )

                    parquet_writer.write_table(table)
                    del batch_dataset, batch_table, table

                logger.info(
                    f"Processed batch {batch_end}/{len(base_dataset)}: kept {kept}, skipped {skipped}"
                )

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if parquet_writer is not None:
                parquet_writer.close()
                logger.info(
                    f"Filtered dataset written to disk: {len(base_dataset)} -> {kept} examples (kept {kept}, skipped {skipped})"
                )

                from datasets import load_dataset

                optimized_dataset = load_dataset(
                    "parquet", data_files=str(temp_parquet_path), split="train"
                )
            else:
                logger.warning(f"All examples filtered out! Using original dataset.")
                optimized_dataset = base_dataset

        elif optimization_method == "augment":
            import gc
            import torch
            import pyarrow as pa
            import pyarrow.parquet as pq
            from pathlib import Path
            from datasets import Dataset

            logger.info(
                "Augmenting dataset with ensemble-generated examples (streaming to disk)"
            )

            temp_output_dir = Path(args.output_dir) / ".temp_augmented"
            temp_output_dir.mkdir(parents=True, exist_ok=True)
            temp_parquet_path = temp_output_dir / "augmented.parquet"

            augment_limit = min(50, len(base_dataset))

            parquet_writer = None
            schema = None
            examples_written = 0

            logger.info(f"Writing {augment_limit} original examples...")
            for i in range(augment_limit):
                example = base_dataset[i]
                text = example.get("text", "")
                if text:
                    example_list = [{"text": text, "source": "original"}]
                    batch_dataset = Dataset.from_list(example_list)

                    if parquet_writer is None:
                        schema = pa.Schema.from_pandas(batch_dataset.to_pandas())

                    batch_table = batch_dataset.to_pandas()
                    table = pa.Table.from_pandas(batch_table, schema=schema)

                    if parquet_writer is None:
                        parquet_writer = pq.ParquetWriter(
                            str(temp_parquet_path), schema
                        )

                    parquet_writer.write_table(table)
                    del batch_dataset, batch_table, table
                    examples_written += 1

                if (i + 1) % 10 == 0:
                    logger.info(f"Wrote {examples_written} original examples")

            try:
                for m_name in ensemble_models:
                    try:
                        logger.info(f"Loading ensemble model {m_name}...")
                        trainer = LLMTrainer(
                            model_name=m_name, output_dir=args.output_dir
                        )

                        augmented_count = 0
                        for i in range(min(20, augment_limit)):
                            try:
                                example = base_dataset[i]
                                text = (
                                    example.get("text", "")
                                    or example.get("input", "")
                                    or example.get("question", "")
                                )
                                if not text or len(text) < 10:
                                    continue

                                try:
                                    completion = trainer.generate(
                                        text,
                                        max_new_tokens=50,
                                        temperature=0.7,
                                        num_return_sequences=1,
                                    )
                                    if isinstance(completion, list):
                                        completion = completion[0]

                                    output_text = completion[:200]
                                    example_list = [
                                        {
                                            "text": output_text,
                                            "source": f"augmented_{m_name}",
                                        }
                                    ]
                                    batch_dataset = Dataset.from_list(example_list)

                                    batch_table = batch_dataset.to_pandas()
                                    table = pa.Table.from_pandas(
                                        batch_table, schema=schema
                                    )

                                    if parquet_writer is None:
                                        schema = pa.Schema.from_pandas(
                                            batch_dataset.to_pandas()
                                        )
                                        parquet_writer = pq.ParquetWriter(
                                            str(temp_parquet_path), schema
                                        )

                                    parquet_writer.write_table(table)
                                    del batch_dataset, batch_table, table

                                    examples_written += 1
                                    augmented_count += 1
                                except Exception as e:
                                    logger.debug(f"Generation failed for {m_name}: {e}")
                            except Exception as e:
                                logger.debug(f"Processing failed for example {i}: {e}")

                        if augmented_count > 0:
                            logger.info(
                                f"Augmented {augmented_count} examples with {m_name}. Total written: {examples_written}"
                            )

                        del trainer
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()

                    except Exception as e:
                        logger.warning(f"Failed to load ensemble model {m_name}: {e}")
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                if parquet_writer is not None:
                    parquet_writer.close()
                    logger.info(
                        f"Augmented dataset written to disk: {examples_written} total examples"
                    )

                    from datasets import load_dataset

                    optimized_dataset = load_dataset(
                        "parquet", data_files=str(temp_parquet_path), split="train"
                    )
                else:
                    logger.error("No examples were written during augmentation!")
                    optimized_dataset = base_dataset

            except Exception as e:
                logger.error(f"Augmentation failed: {e}. Using original dataset.")
                if parquet_writer is not None:
                    parquet_writer.close()
                optimized_dataset = base_dataset

    if generate_from_web or generate_from_topics:
        logger.info("Generating additional data from web/topics")

        try:
            from cot.ai_generator import CoTGenerator
            from cot.web_scraper import WebScraper
            from cot.config import CoTConfig

            cot_config = CoTConfig()
            if config and "cot_generation" in config:
                pass

            generated_examples = []

            if generate_from_web:
                logger.info("Scraping web for additional training data")
                scraper = WebScraper(cot_config)

            if generate_from_topics:
                logger.info(f"Generating from topics: {generate_from_topics}")
                generator = CoTGenerator(cot_config)

            if generated_examples:
                from datasets import Dataset, concatenate_datasets

                gen_dataset = Dataset.from_list(generated_examples)
                optimized_dataset = concatenate_datasets(
                    [optimized_dataset, gen_dataset]
                )
                logger.info(f"Added {len(generated_examples)} generated examples")
        except Exception as e:
            logger.warning(f"Failed to generate additional data: {e}")

    if getattr(args, "output_dataset", None):
        output_path = Path(args.output_dataset)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if split_parquet:
            logger.info(f"Splitting into parquet shards of {shard_size} rows")

            num_shards = (len(optimized_dataset) + shard_size - 1) // shard_size
            for shard_idx in range(num_shards):
                start_idx = shard_idx * shard_size
                end_idx = min(start_idx + shard_size, len(optimized_dataset))

                shard_data = optimized_dataset.select(range(start_idx, end_idx))
                shard_path = (
                    output_path.parent / f"{output_path.stem}_{shard_idx:04d}.parquet"
                )

                shard_data.to_parquet(str(shard_path))
                logger.info(f"Saved shard {shard_idx + 1}/{num_shards}: {shard_path}")
        else:
            optimized_dataset.to_parquet(str(output_path))
            logger.info(f"Saved optimized dataset: {output_path}")

    import gc

    logger.info(f"Training target model: {args.target_model}")

    target_model_config = None
    if config and "models" in config and args.target_model in config["models"]:
        target_model_config = config["models"][args.target_model]

    training_config = ensemble_training or {}
    if not training_config and target_model_config:
        training_config = target_model_config.get("training", {})

    from_scratch = (
        target_model_config.get("from_scratch", True) if target_model_config else True
    )
    base_model = (
        target_model_config.get("base_model", args.target_model)
        if target_model_config
        else args.target_model
    )

    qlora_enabled = training_config.get("qlora", getattr(args, "qlora", False))
    use_lora = training_config.get("use_lora", getattr(args, "use_lora", False))

    if qlora_enabled:
        from_scratch = False
        load_4bit = True
    else:
        load_4bit = training_config.get("quantize") == "4bit"

    try:
        trainer = LLMTrainer(
            model_name=base_model,
            output_dir=args.output_dir,
            device="cuda",
            load_in_4bit=load_4bit,
            from_scratch=from_scratch,
            base_tokenizer=target_model_config.get("base_tokenizer", "gpt2")
            if target_model_config
            else "gpt2",
            model_config=target_model_config.get("architecture")
            if target_model_config
            else None,
        )

        del base_dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        data_loader_tokenized = DataLoader(tokenizer=trainer.tokenizer)
        train_dataset = data_loader_tokenized.preprocess_for_training(optimized_dataset)

        del optimized_dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        results = trainer.train(
            train_dataset=train_dataset["train"]
            if isinstance(train_dataset, dict)
            else train_dataset,
            eval_dataset=train_dataset["test"]
            if isinstance(train_dataset, dict)
            else None,
            epochs=training_config.get("epochs", getattr(args, "epochs", 3)),
            batch_size=training_config.get(
                "batch_size", getattr(args, "batch_size", 1)
            ),
            learning_rate=float(training_config.get("learning_rate", "2e-5")),
            gradient_checkpointing=training_config.get("gradient_checkpointing", True),
            use_lora=use_lora or qlora_enabled,
            bf16=training_config.get("bf16", True),
            max_steps=training_config.get(
                "max_steps", getattr(args, "max_steps", None)
            ),
        )

        logger.info(f"Ensemble training complete. Results: {results}")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        try:
            del trainer
        except:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise


def cache_command(args):
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file {config_path} does not exist")
        return

    config = load_config_file(config_path)
    cache_manager = HuggingFaceCacheManager()

    if args.list:
        print("Cached models:")
        for model in cache_manager.list_cached_models():
            print(f"  - {model}")
        print("\nCached datasets:")
        for dataset in cache_manager.list_cached_datasets():
            print(f"  - {dataset}")
        return

    if args.clear:
        if args.models:
            cache_manager.clear_cache(model_ids=args.models)
        elif args.datasets:
            cache_manager.clear_cache(dataset_ids=args.datasets)
        else:
            cache_manager.clear_cache(model_ids=[], dataset_ids=[])
        print("Cache cleared")
        return

    if args.models:
        print(f"Caching models: {args.models}")
        for model_id in args.models:
            success = cache_manager.cache_model(model_id, force_download=args.force)
            print(f"{'✓' if success else '✗'} {model_id}")
        return

    if args.datasets:
        print(f"Caching datasets: {args.datasets}")
        for dataset_id in args.datasets:
            success = cache_manager.cache_dataset(dataset_id, force_download=args.force)
            print(f"{'✓' if success else '✗'} {dataset_id}")
        return

    print("Caching resources from config...")
    success = cache_manager.cache_from_config(config, max_workers=args.workers)
    print(f"{'✓' if success else '✗'} Config caching completed")


def summary_command(args):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from pathlib import Path
    import torch

    try:
        from torchinfo import summary
    except ImportError:
        print("torchinfo not installed. Install with: pip install torchinfo")
        return

    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Model path {model_path} does not exist")
        return

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        adapter_config_path = model_path / "adapter_config.json"
        if adapter_config_path.exists():
            import json

            with open(adapter_config_path, "r") as f:
                adapter_config = json.load(f)

            base_model_name = adapter_config.get("base_model_name_or_path")
            if base_model_name:
                print(f"Loading LoRA model with base: {base_model_name}")

                model = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                    device_map="auto" if device == "cuda" else None,
                )

                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(model_path))
            else:
                print("LoRA model but no base_model_name_or_path found")
                return
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map="auto" if device == "cuda" else None,
            )

        seq_len = args.seq_len
        if seq_len is None:
            if hasattr(model, "config") and hasattr(
                model.config, "max_position_embeddings"
            ):
                seq_len = model.config.max_position_embeddings
            else:
                seq_len = 512

        input_size = (args.batch_size, seq_len)
        dummy_input = torch.randint(0, tokenizer.vocab_size, input_size)
        if device != "cpu":
            dummy_input = dummy_input.to(device)

        model_summary = summary(
            model,
            input_data=dummy_input,
            verbose=0,
            col_names=[
                "input_size",
                "output_size",
                "num_params",
                "params_percent",
                "kernel_size",
                "mult_adds",
            ],
            row_settings=["var_names"],
        )

        print(model_summary)

    except Exception as e:
        print(f"Error generating model summary: {e}")


def main():
    import sys

    print("main() entered", file=sys.stderr, flush=True)

    parser = argparse.ArgumentParser(description="MicroDolphin LLM Trainer CLI")

    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    print("argparse configured", file=sys.stderr, flush=True)

    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument(
        "model", nargs="?", help="Model name (HuggingFace ID or custom name)"
    )
    train_parser.add_argument("data_path", nargs="?", help="Path to training data")
    train_parser.add_argument(
        "--output-dir", default="./output/model", help="Output directory"
    )
    train_parser.add_argument("--device", default="cuda", help="Device (cuda/cpu/mps)")
    train_parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    train_parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    train_parser.add_argument(
        "--learning-rate", type=float, default=2e-5, help="Learning rate"
    )
    train_parser.add_argument("--use-lora", action="store_true", help="Use LoRA")
    train_parser.add_argument(
        "--quantize-4bit",
        action="store_true",
        help="Use 4-bit quantization (pretrained only)",
    )
    train_parser.add_argument(
        "--quantize-8bit",
        action="store_true",
        help="Use 8-bit quantization (pretrained only)",
    )
    train_parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing to reduce peak memory usage",
    )
    train_parser.add_argument(
        "--bf16",
        action="store_true",
        default=False,
        help="Use bfloat16 if supported (can reduce memory on supported GPUs)",
    )
    train_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Limit total training steps for fast experiments",
    )
    train_parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Limit number of training samples to speed a run",
    )
    train_parser.add_argument(
        "--dataloader-workers", type=int, default=4, help="Number of DataLoader workers"
    )
    train_parser.add_argument(
        "--torch-compile",
        action="store_true",
        default=False,
        help="Use torch.compile to reduce Python overhead (PyTorch 2.x)",
    )
    train_parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps to increase effective batch size",
    )
    train_parser.add_argument(
        "--from-scratch",
        action="store_true",
        default=True,
        help="Train from scratch (default: True)",
    )
    train_parser.add_argument(
        "--pretrained",
        dest="from_scratch",
        action="store_false",
        help="Load pretrained model instead of training from scratch",
    )
    train_parser.add_argument(
        "--base-tokenizer", default="gpt2", help="Base tokenizer to use (default: gpt2)"
    )
    train_parser.add_argument(
        "--base-ensemble",
        help="Use named ensemble from config as base for distillation/augmentation",
    )
    train_parser.add_argument(
        "--qlora",
        action="store_true",
        default=False,
        help="Use QLoRA (quantized LoRA): load base in 4-bit and apply LoRA",
    )
    train_parser.add_argument(
        "--post-quantize",
        action="store_true",
        default=False,
        help="Perform post-training quantization of the final model",
    )
    train_parser.add_argument(
        "--post-quantize-type",
        type=str,
        default="4bit",
        choices=["4bit", "8bit"],
        help="Type of post-training quantization to perform",
    )
    train_parser.add_argument(
        "--export-gguf",
        action="store_true",
        default=False,
        help="Export GGUF after quantization (requires llama-cpp-python)",
    )
    train_parser.add_argument(
        "--gguf-type",
        type=str,
        default="q4_0",
        help="GGUF quantization type for export",
    )
    train_parser.add_argument("--config", help="YAML config file path")
    train_parser.set_defaults(func=train_command)

    reasoning_parser = subparsers.add_parser(
        "reasoning", help="Reasoning model training"
    )
    reasoning_parser.add_argument(
        "action", choices=["train", "generate"], help="Action"
    )
    reasoning_parser.add_argument("--model", help="Model name")
    reasoning_parser.add_argument("--data-path", help="Path to training data")
    reasoning_parser.add_argument(
        "--output-dir", default="./output/reasoning_model", help="Output directory"
    )
    reasoning_parser.add_argument("--question", help="Question for generation")
    reasoning_parser.add_argument(
        "--reasoning-token", default="<reasoning>", help="Reasoning token"
    )
    reasoning_parser.add_argument(
        "--answer-token", default="<answer>", help="Answer token"
    )
    reasoning_parser.add_argument(
        "--epochs", type=int, default=3, help="Number of epochs"
    )
    reasoning_parser.add_argument(
        "--batch-size", type=int, default=8, help="Batch size"
    )
    reasoning_parser.add_argument(
        "--max-reasoning-tokens", type=int, default=200, help="Max reasoning tokens"
    )
    reasoning_parser.add_argument(
        "--max-answer-tokens", type=int, default=100, help="Max answer tokens"
    )
    reasoning_parser.add_argument("--config", help="YAML config file path")
    reasoning_parser.set_defaults(func=reasoning_command)

    generate_parser = subparsers.add_parser("generate", help="Generate text")
    generate_parser.add_argument("model", nargs="?", help="Model name")
    generate_parser.add_argument("prompt", nargs="?", help="Input prompt")
    generate_parser.add_argument(
        "--output-dir", default="./output/model", help="Output directory"
    )
    generate_parser.add_argument(
        "--max-tokens", type=int, default=100, help="Max tokens to generate"
    )
    generate_parser.add_argument(
        "--temperature", type=float, default=0.7, help="Sampling temperature"
    )
    generate_parser.add_argument(
        "--top-p", type=float, default=0.9, help="Top-p sampling"
    )
    generate_parser.add_argument(
        "--models",
        help="Comma-separated list of models for ensemble (e.g. 'model1,model2')",
    )
    generate_parser.add_argument("--ensemble", help="Named ensemble from config.yaml")
    generate_parser.add_argument(
        "--ensemble-samples",
        type=int,
        default=3,
        help="Samples per model for ensemble selection",
    )
    generate_parser.add_argument(
        "--ensemble-method",
        choices=["avg_logprob", "voting"],
        default="avg_logprob",
        help="Ensemble selection method",
    )
    generate_parser.add_argument("--config", help="YAML config file path")
    generate_parser.set_defaults(func=generate_command)

    distill_parser = subparsers.add_parser("distill", help="Knowledge distillation")
    distill_parser.add_argument("action", choices=["distill"], help="Action")
    distill_parser.add_argument("--data-path", help="Path to training data")
    distill_parser.add_argument("--student-model", help="Student model name")
    distill_parser.add_argument(
        "--teacher-model", default="mistral", help="Teacher model (Ollama)"
    )
    distill_parser.add_argument(
        "--ollama-url", default="http://localhost:11434", help="Ollama server URL"
    )
    distill_parser.add_argument(
        "--output-dir", default="./output/distilled_model", help="Output directory"
    )
    distill_parser.add_argument(
        "--epochs", type=int, default=3, help="Number of epochs"
    )
    distill_parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    distill_parser.add_argument(
        "--sample-size", type=int, help="Limit samples for distillation"
    )
    distill_parser.add_argument("--config", help="YAML config file path")
    distill_parser.set_defaults(func=distill_command)

    evol_parser = subparsers.add_parser(
        "evol-instruct", help="Evolutionary instruction refinement (WizardLM-style)"
    )
    evol_parser.add_argument("--model", help="Model name (for config-based settings)")
    evol_parser.add_argument(
        "--data-path", help="Path to instruction data (JSONL or JSON)"
    )
    evol_parser.add_argument(
        "--provider",
        choices=["ollama", "huggingface"],
        help="LLM provider for evolution",
    )
    evol_parser.add_argument("--model-arg", help="Model name for the LLM provider")
    evol_parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["complexify", "simplify", "deepen", "decompose", "constrain"],
        help="Evolution strategies to apply",
    )
    evol_parser.add_argument(
        "--sample-size", type=int, help="Max examples to evolve (None = all)"
    )
    evol_parser.add_argument(
        "--temperature", type=float, default=0.7, help="LLM sampling temperature"
    )
    evol_parser.add_argument(
        "--max-tokens", type=int, default=512, help="Max tokens per evolution"
    )
    evol_parser.add_argument(
        "--use-cot",
        action="store_true",
        help="Generate instructions from existing CoT examples and include them",
    )
    evol_parser.add_argument(
        "--cot-path", help="Optional path to CoT data (overrides model config cot_data)"
    )
    evol_parser.add_argument("--config", help="YAML config file path")
    evol_parser.set_defaults(func=evol_instruct_command)

    ensemble_train_parser = subparsers.add_parser(
        "ensemble-train", help="Train model using ensemble-generated/optimized data"
    )
    ensemble_train_parser.add_argument(
        "ensemble_name", nargs="?", help="Optional ensemble name (alias for --ensemble)"
    )
    ensemble_train_parser.add_argument(
        "target_model_name",
        nargs="?",
        help="Optional target model name (alias for --target-model)",
    )
    ensemble_train_parser.add_argument(
        "--ensemble",
        required=False,
        help="Named ensemble from config for data generation",
    )
    ensemble_train_parser.add_argument(
        "--target-model", required=False, help="Target model to train"
    )
    ensemble_train_parser.add_argument(
        "--dataset",
        help="Input dataset path (JSONL/JSON/parquet) - optional if datasets configured in ensemble config",
    )
    ensemble_train_parser.add_argument(
        "--output-dataset", help="Output optimized dataset path (parquet)"
    )
    ensemble_train_parser.add_argument(
        "--output-dir", default="./output/ensemble_model", help="Model output directory"
    )
    ensemble_train_parser.add_argument(
        "--merge-datasets", nargs="+", help="Additional datasets to merge (local or HF)"
    )
    ensemble_train_parser.add_argument(
        "--optimization",
        choices=["refine", "augment", "distill", "none"],
        default="refine",
        help="Dataset optimization method",
    )
    ensemble_train_parser.add_argument(
        "--split-parquet",
        action="store_true",
        help="Split output into multiple parquet shards",
    )
    ensemble_train_parser.add_argument(
        "--shard-size", type=int, default=10000, help="Rows per parquet shard"
    )
    ensemble_train_parser.add_argument(
        "--qlora", action="store_true", help="Use QLoRA for training"
    )
    ensemble_train_parser.add_argument(
        "--use-lora", action="store_true", help="Use LoRA for training"
    )
    ensemble_train_parser.add_argument(
        "--batch-size", type=int, default=1, help="Training batch size"
    )
    ensemble_train_parser.add_argument(
        "--epochs", type=int, default=3, help="Training epochs"
    )
    ensemble_train_parser.add_argument(
        "--max-steps", type=int, help="Max training steps"
    )
    ensemble_train_parser.add_argument("--config", help="YAML config file path")
    ensemble_train_parser.add_argument(
        "--generate-from-web",
        action="store_true",
        help="Generate additional data via web scraping (CoT-style)",
    )
    ensemble_train_parser.add_argument(
        "--generate-from-topics", nargs="+", help="Topics for AI generation"
    )
    ensemble_train_parser.set_defaults(func=ensemble_train_command)

    cache_parser = subparsers.add_parser(
        "cache", help="Cache HuggingFace models and datasets"
    )
    cache_parser.add_argument("--config", default="config.cl", help="Config file path")
    cache_parser.add_argument("--models", nargs="+", help="Specific models to cache")
    cache_parser.add_argument(
        "--datasets", nargs="+", help="Specific datasets to cache"
    )
    cache_parser.add_argument("--force", action="store_true", help="Force re-download")
    cache_parser.add_argument(
        "--workers", type=int, default=4, help="Number of parallel workers"
    )
    cache_parser.add_argument(
        "--list", action="store_true", help="List cached resources"
    )
    cache_parser.add_argument("--clear", action="store_true", help="Clear cache")
    cache_parser.set_defaults(func=cache_command)

    summary_parser = subparsers.add_parser(
        "summary", help="Get model summary using torchinfo"
    )
    summary_parser.add_argument("model_path", help="Path to model directory")
    summary_parser.add_argument(
        "--batch-size", type=int, default=1, help="Batch size for summary"
    )
    summary_parser.add_argument(
        "--seq-len", type=int, help="Sequence length (default: from model config)"
    )
    summary_parser.add_argument(
        "--device", default="auto", help="Device to load model on"
    )
    summary_parser.set_defaults(func=summary_command)

    args = parser.parse_args()

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    import sys

    print(f"CLI starting with args: {sys.argv}", file=sys.stderr, flush=True)
    main()
