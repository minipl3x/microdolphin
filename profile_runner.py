import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
import subprocess

sys.path.insert(0, str(Path(__file__).parent))

from config_parser import load_config_file

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ProfileRunner:
    def __init__(self, config_path: str = "config.cl", profile: str | None = None):
        self.config_path = Path(config_path)
        self.config = None
        self.operations = []
        self.active_profile = profile

        self.load_config()

    def load_config(self):
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        logger.info(f"Loading config: {self.config_path}")
        self.config = load_config_file(self.config_path)

        if not self.active_profile:
            self.active_profile = self.config.get("default_profile", "dev")

        logger.info(f"Active profile: {self.active_profile}")

        all_operations = self.config.get("operations", [])
        self.operations = [
            op
            for op in all_operations
            if op.get("profile") == self.active_profile or op.get("profile") is None
        ]

        logger.info(
            f"Loaded {len(self.operations)} operations for profile '{self.active_profile}'"
        )

    def run_profile(self, profile_name: str, **kwargs):
        if profile_name in self.config.get("models", {}):
            return self.run_model_profile(profile_name, **kwargs)

        elif profile_name in self.config.get("ensembles", {}):
            return self.run_ensemble_profile(profile_name, **kwargs)

        else:
            return self.run_operation_profile(profile_name, **kwargs)

    def run_model_profile(self, model_name: str, model_config_json=None, **kwargs):
        logger.info(f"Running model profile: {model_name}")

        model_config = self.config.get("models", {}).get(model_name, {})
        base_model = model_config.get("base-model")
        if base_model and "/" in base_model:
            from hf_cache_manager import HuggingFaceCacheManager

            cache_manager = HuggingFaceCacheManager()
            logger.info(f"Pre-caching model: {base_model}")
            cache_manager.cache_model(base_model)

        cmd = [
            sys.executable,
            "train.py",
            "--config",
            str(self.config_path),
            "--model",
            model_name,
        ]

        if model_config_json:
            import shlex

            cmd.extend(["--model-config-json", shlex.quote(model_config_json)])

        if kwargs.get("device"):
            cmd.extend(["--device", kwargs["device"]])
        if kwargs.get("epochs"):
            cmd.extend(["--epochs", str(kwargs["epochs"])])
        if kwargs.get("batch_size"):
            cmd.extend(["--batch-size", str(kwargs["batch_size"])])
        if kwargs.get("learning_rate"):
            cmd.extend(["--learning-rate", kwargs["learning_rate"]])

        logger.info(f"Executing: {' '.join(cmd)}")
        result = subprocess.run(cmd, cwd=Path(__file__).parent)

        success = result.returncode == 0
        if success and (
            kwargs.get("gguf") or model_config.get("training", {}).get("export-gguf")
        ):
            self.export_model_gguf(model_name)

        return success

    def run_ensemble_profile(self, ensemble_name: str, **kwargs):
        logger.info(f"Running ensemble profile: {ensemble_name}")

        ensemble_config = self.config["ensembles"][ensemble_name]

        members = ensemble_config.get("members", [])

        if not members:
            logger.warning(f"No members defined for ensemble {ensemble_name}")
            return False

        has_external = any(
            member["model"] not in self.config.get("models", {}) for member in members
        )
        temp_config_path = None
        if has_external:
            import tempfile
            import json

            temp_config = self.config.copy()
            temp_config["models"] = temp_config.get("models", {}).copy()
            temp_fd, temp_config_path = tempfile.mkstemp(suffix=".cl")
            with os.fdopen(temp_fd, "w") as f:
                f.write("(defconf ^profile:dev\n")
                for key, value in temp_config.items():
                    if key == "models":
                        for model_name, model_conf in value.items():
                            f.write(f"(defmodel :{model_name}\n")
                            f.write(
                                "  " + json.dumps(model_conf, indent=2).replace('"', '').replace('true', 'true').replace('false', 'false') + "\n"
                            )
                            f.write(")\n")
                    else:
                        f.write(f"({key} {json.dumps(value, indent=2)})\n")
                f.write(")\n")

            with open("config.cl", "a") as f:
                for member in members:
                    model_id = member["model"]
                    if model_id not in self.config.get("models", {}):
                        temp_model_name = f"temp_{ensemble_name}_{model_id.replace('/', '_').replace('-', '_')}"
                        temp_config = {
                            "from-scratch": False,
                            "base-model": model_id,
                            "training": ensemble_config.get("training", {}),
                            "data": ensemble_config.get("data", {}),
                        }
                        f.write(f"(defmodel :{temp_model_name}\n")
                        f.write(f"  {repr(temp_config)}\n")
                        f.write(")\n")
                        self.config["models"][temp_model_name] = temp_config

            temp_models_added = []

            with open("config.cl", "a") as f:
                for member in members:
                    model_id = member["model"]
                    if model_id not in self.config.get("models", {}):
                        temp_model_name = f"temp_{ensemble_name}_{model_id.replace('/', '_').replace('-', '_')}"
                        temp_config = {
                            "from-scratch": False,
                            "base-model": model_id,
                            "training": ensemble_config.get("training", {}),
                            "data": ensemble_config.get("data", {}),
                        }
                        f.write(f"(defmodel :{temp_model_name}\n")
                        f.write(f"  {repr(temp_config)}\n")
                        f.write(")\n")
                        self.config["models"][temp_model_name] = temp_config
                        temp_models_added.append(temp_model_name)

                with open("config.cl", "r") as f:
                    lines = f.readlines()

                with open("config.cl", "w") as f:
                    for line in lines:
                        if not any(temp in line for temp in temp_models_added):
                            f.write(line)

                for temp in temp_models_added:
                    del self.config["models"][temp]

        trained_models = []
        for member in members:
            model_id = member["model"]
            weight = member.get("weight", 1.0)

            logger.info(f"Training ensemble member: {model_id} (weight: {weight})")

            if model_id in self.config.get("models", {}):
                success = self.run_model_profile(model_id, **kwargs)
                if success:
                    trained_models.append((model_id, weight))
                else:
                    logger.error(f"Failed to train member: {model_id}")
                    return False
            else:
                temp_model_name = f"temp_{ensemble_name}_{model_id.replace('/', '_').replace('-', '_')}"
                temp_config = {
                    "from-scratch": False,
                    "base-model": model_id,
                    "training": ensemble_config.get("training", {}),
                    "data": ensemble_config.get("data", {}),
                }
                import json

                model_config_json = json.dumps(temp_config)
                success = self.run_model_profile(
                    temp_model_name, model_config_json=model_config_json, **kwargs
                )
                if success:
                    trained_models.append((temp_model_name, weight))
                else:
                    logger.error(f"Failed to train member: {model_id}")
                    return False

        return self.merge_ensemble_models(ensemble_name, trained_models, **kwargs)

    def run_operation_profile(self, operation_name: str, **kwargs):
        logger.info(f"Running operation profile: {operation_name}")

        if operation_name.startswith("cot:"):
            return self.run_cot_operation(operation_name[4:], **kwargs)

        matching_ops = [
            op
            for op in self.operations
            if op.get("name") == operation_name
            or f"{op.get('type')}:{op.get('name')}" == operation_name
        ]

        if not matching_ops:
            logger.error(f"No operation found: {operation_name}")
            return False

        success = True
        for op in matching_ops:
            op_type = op["type"]
            op_name = op["name"]
            op_options = op.get("options", {})

            if op_type == "model":
                success &= self.run_model_profile(op_name, **{**op_options, **kwargs})
            elif op_type == "ensemble":
                success &= self.run_ensemble_profile(
                    op_name, **{**op_options, **kwargs}
                )
            elif op_type == "distillation":
                success &= self.run_distillation_profile(
                    op_name, **{**op_options, **kwargs}
                )
            elif op_type == "crunch":
                target_type = op_name
                target_name = (
                    op_options.get("target") if isinstance(op_options, dict) else None
                )
                if target_name:
                    if target_type == "model":
                        success &= self.run_model_profile(
                            target_name, **{**op_options, **kwargs}
                        )
                    elif target_type == "ensemble":
                        success &= self.run_ensemble_profile(
                            target_name, **{**op_options, **kwargs}
                        )
                    elif target_type == "distillation":
                        success &= self.run_distillation_profile(
                            target_name, **{**op_options, **kwargs}
                        )
            else:
                logger.warning(f"Unknown operation type: {op_type}")

        return success

    def run_cot_operation(self, cot_type: str, **kwargs):
        logger.info(f"Running CoT operation: {cot_type}")

        if cot_type == "local":
            return self.run_local_cot_extraction(**kwargs)

        cmd = [sys.executable, "cot/cli_generator.py", cot_type]

        if kwargs.get("topics"):
            cmd.extend(["--topics", kwargs["topics"]])

        logger.info(f"Executing: {' '.join(cmd)}")
        result = subprocess.run(cmd, cwd=Path(__file__).parent)

        return result.returncode == 0

    def run_local_cot_extraction(self, **kwargs):
        logger.info("Running local model CoT extraction")

        model_path = kwargs.get("model")
        dataset_path = kwargs.get("dataset")
        num_samples = kwargs.get("num_samples", 100)

        if not model_path:
            logger.error("Model path required for local CoT extraction")
            return False

        cmd = [
            sys.executable,
            "local_cot_extractor.py",
            "--model",
            model_path,
            "--num-samples",
            str(num_samples),
        ]

        if dataset_path:
            cmd.extend(["--dataset", dataset_path])

        logger.info(f"Executing: {' '.join(cmd)}")
        result = subprocess.run(cmd, cwd=Path(__file__).parent)

        return result.returncode == 0

    def run_distillation_profile(self, model_name: str, **kwargs):
        logger.info(f"Running distillation profile: {model_name}")

        model_config = self.config.get("models", {}).get(model_name, {})
        distill_config = model_config.get("distill", {})

        teacher_model = kwargs.get("teacher") or distill_config.get("model")
        if not teacher_model:
            logger.error(f"No teacher model specified for distillation of {model_name}")
            return False

        cmd = [
            sys.executable,
            "distill.py",
            "--student-model",
            model_name,
            "--teacher-model",
            teacher_model,
            "--data-path",
            model_config.get("data", {}).get("path", "data/dolphin/"),
            "--output-dir",
            f"output/distilled_models/{model_name}",
        ]

        if self.config_path.exists():
            cmd.extend(["--config", str(self.config_path)])

        if kwargs.get("device"):
            cmd.extend(["--device", kwargs["device"]])
        if kwargs.get("epochs"):
            cmd.extend(["--epochs", str(kwargs["epochs"])])
        if kwargs.get("batch_size"):
            cmd.extend(["--batch-size", str(kwargs["batch_size"])])

        logger.info(f"Executing: {' '.join(cmd)}")
        result = subprocess.run(cmd, cwd=Path(__file__).parent)

        return result.returncode == 0

    def merge_ensemble_models(
        self, ensemble_name: str, trained_models: List[tuple], **kwargs
    ):
        logger.info(f"Merging ensemble: {ensemble_name}")

        from fine_tuner import ModelMerger

        adapter_paths = []
        adapter_weights = []
        full_models = []
        full_weights = []

        for model_id, weight in trained_models:
            if model_id in self.config.get("models", {}):
                model_path = Path(f"output/trained_models/{model_id}/final")
                if model_path.exists():
                    adapter_paths.append(str(model_path))
                    adapter_weights.append(weight)
                else:
                    logger.warning(f"Trained model not found: {model_path}")
            else:
                logger.warning(f"External model {model_id} - using as-is")
                full_models.append(model_id)
                full_weights.append(weight)

        output_dir = f"output/ensembles/{ensemble_name}"
        try:
            if adapter_paths:
                merged_path = ModelMerger.merge_adapters(
                    base_model_id=trained_models[0][0],
                    adapter_paths=adapter_paths,
                    weights=adapter_weights,
                    output_dir=output_dir,
                )
            elif full_models:
                merged_path = ModelMerger.merge_full_models(
                    model_ids=full_models,
                    weights=full_weights,
                    output_dir=output_dir,
                )
            else:
                logger.error("No valid models for ensemble merging")
                return False

            logger.info(f"Ensemble merged: {merged_path}")

            if kwargs.get("gguf"):
                self.export_model_gguf(ensemble_name, model_path=str(merged_path))

            return True

        except Exception as e:
            logger.error(f"Ensemble merging failed: {e}")
            return False

    def export_model_gguf(self, model_name: str, model_path: Optional[str] = None):
        logger.info(f"Exporting {model_name} to GGUF")

        cmd = [
            sys.executable,
            "export_gguf.py",
            "--config",
            str(self.config_path),
            "--model",
            model_name,
        ]

        if model_path:
            cmd.extend(["--model-path", model_path])

        result = subprocess.run(cmd, cwd=Path(__file__).parent)
        return result.returncode == 0

    def run_all_profiles(self, **kwargs):
        logger.info("Running all profiles")

        success = True

        for ensemble_name in self.config.get("ensembles", {}):
            success &= self.run_ensemble_profile(ensemble_name, **kwargs)

        for model_name in self.config.get("models", {}):
            success &= self.run_model_profile(model_name, **kwargs)

        for op in self.operations:
            op_type = op["type"]
            op_name = op["name"]
            success &= self.run_operation_profile(f"{op_type}:{op_name}", **kwargs)

        return success

    def list_profiles(self):
        print("Available Profiles:")
        print("=" * 50)

        print("\nModels:")
        for name in self.config.get("models", {}):
            print(f"  - {name}")

        print("\nEnsembles:")
        for name in self.config.get("ensembles", {}):
            print(f"  - {name}")

        print("\nOperations:")
        for op in self.operations:
            op_type = op["type"]
            op_name = op["name"]
            print(f"  - {op_type}:{op_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Profile Runner for MicroDolphin Training"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config.cl",
        help="Path to config.cl file",
    )

    parser.add_argument(
        "--profile",
        type=str,
        help="Profile to run (model, ensemble, or operation name)",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all profiles",
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List available profiles",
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
        help="Override epochs",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        help="Override batch size",
    )

    parser.add_argument(
        "--learning-rate",
        type=str,
        help="Override learning rate",
    )

    parser.add_argument(
        "--gguf",
        action="store_true",
        help="Export to GGUF after training",
    )

    parser.add_argument(
        "--teacher",
        type=str,
        help="Teacher model for distillation",
    )

    parser.add_argument(
        "--topics",
        type=str,
        help="Topics for CoT generation (comma-separated)",
    )

    args = parser.parse_args()

    try:
        runner = ProfileRunner(args.config)

        if args.list:
            runner.list_profiles()
            return 0

        if args.all:
            success = runner.run_all_profiles(
                device=args.device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                gguf=args.gguf,
                teacher=args.teacher,
                topics=args.topics,
            )
        elif args.profile:
            success = runner.run_profile(
                args.profile,
                device=args.device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                gguf=args.gguf,
                teacher=args.teacher,
                topics=args.topics,
            )
        else:
            parser.print_help()
            return 1

        return 0 if success else 1

    except Exception as e:
        logger.error(f"Profile runner failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
