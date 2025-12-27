import argparse
import logging
from pathlib import Path
from typing import Optional
import torch

from gguf_export import GGUFExporter, export_model_to_gguf
from config_parser import load_config_file
from fine_tuner import FineTuner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def export_model(
    model_path: str,
    output_path: str,
    quantization: str = "q4_0",
    use_f32: bool = False,
    merge_lora: bool = True,
    base_model: Optional[str] = None,
):
    model_path = Path(model_path)
    output_path = Path(output_path)

    logger.info(f"Exporting model: {model_path}")
    logger.info(f"Output: {output_path}")
    logger.info(f"Quantization: {quantization}, F32: {use_f32}")

    adapter_config_path = model_path / "adapter_config.json"
    if adapter_config_path.exists() and merge_lora:
        logger.info("LoRA adapters detected, merging...")

        merged_dir = output_path.parent / "merged_tmp"
        merged_dir.mkdir(exist_ok=True)

        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        import json

        with open(adapter_config_path) as f:
            adapter_config = json.load(f)

        base_model_path = base_model or str(model_path.parent / "base_model")
        if not Path(base_model_path).exists() and base_model:
            pass
        elif not Path(base_model_path).exists():
            logger.warning("Base model not found, using default")
            base_model_path = "distilbert/distilgpt2"

        base_model_obj = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float32,
            device_map="auto",
        )

        peft_model = PeftModel.from_pretrained(base_model_obj, str(model_path))
        merged_model = peft_model.merge_and_unload()

        tokenizer = AutoTokenizer.from_pretrained(str(model_path))

        merged_model.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))

        model_path = merged_dir

    exporter = GGUFExporter(str(model_path))
    exporter.export(str(output_path), quantization, use_f32)

    logger.info(f"Export complete: {output_path}")
    logger.info(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")


def export_from_config(
    config_path: str,
    model_name: str,
    output_dir: str = "./output/gguf_models",
    quantization: str = "q4_0",
    use_f32: bool = False,
):
    config_path = Path(config_path)

    logger.info(f"Loading config: {config_path}")

    if config_path.suffix in [".clj", ".cl"]:
        config = load_config_file(config_path)
    else:
        import yaml

        with open(config_path) as f:
            config = yaml.safe_load(f)

    model_config = config.get("models", {}).get(model_name)
    if not model_config:
        logger.error(f"Model not found in config: {model_name}")
        return False

    base_model = model_config.get("base-model", "distilbert/distilgpt2")
    if isinstance(base_model, dict):
        base_model = base_model.get("model", "distilbert/distilgpt2")

    # Check for base-model-ensemble
    base_model_ensemble = model_config.get("base-model-ensemble")
    if base_model_ensemble:
        ensemble_path = Path(f"output/ensembles/{base_model_ensemble}")
        if ensemble_path.exists():
            base_model = str(ensemble_path)
            logger.info(f"Using ensemble as base model: {base_model}")
        else:
            logger.error(f"Ensemble {base_model_ensemble} not found at {ensemble_path}")
            return False

    trained_model_dir = Path("output/trained_models") / model_name
    if not trained_model_dir.exists():
        logger.error(f"Trained model not found: {trained_model_dir}")
        return False

    final_model_dir = trained_model_dir / "final"
    if not final_model_dir.exists():
        logger.error(f"Trained model final checkpoint not found: {final_model_dir}")
        return False

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / f"{model_name}.gguf"

    try:
        export_model(
            str(final_model_dir),
            str(output_file),
            quantization,
            use_f32,
            base_model=base_model,
        )
        return True
    except Exception as e:
        logger.error(f"Export failed: {e}", exc_info=True)
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Export MicroDolphin models to GGUF format"
    )

    parser.add_argument(
        "--config",
        type=str,
        help="Path to .cl or .clj config file",
    )

    parser.add_argument(
        "--model",
        type=str,
        help="Model name (if using --config)",
    )

    parser.add_argument(
        "--model-path",
        type=str,
        help="Direct path to model (alternative to --config)",
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Output GGUF file path (if using --model-path)",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output/gguf_models",
        help="Output directory (if using --config)",
    )

    parser.add_argument(
        "--quantization",
        type=str,
        choices=["q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "f32"],
        default="q4_0",
        help="Quantization type",
    )

    parser.add_argument(
        "--use-f32",
        action="store_true",
        help="Force float32 (ignore quantization)",
    )

    parser.add_argument(
        "--no-merge-lora",
        action="store_true",
        help="Do not merge LoRA adapters",
    )

    args = parser.parse_args()

    if args.config and args.model:
        success = export_from_config(
            args.config,
            args.model,
            args.output_dir,
            args.quantization,
            args.use_f32,
        )
        return 0 if success else 1

    elif args.model_path and args.output:
        try:
            export_model(
                args.model_path,
                args.output,
                args.quantization,
                args.use_f32,
                merge_lora=not args.no_merge_lora,
            )
            return 0
        except Exception as e:
            logger.error(f"Export failed: {e}", exc_info=True)
            return 1

    else:
        parser.print_help()
        logger.error(
            "Must specify either --config and --model, or --model-path and --output"
        )
        return 1


if __name__ == "__main__":
    exit(main())
