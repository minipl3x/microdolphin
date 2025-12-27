import os
import logging
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib

from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset, Dataset
from huggingface_hub import HfApi, HfFolder
import torch

logger = logging.getLogger(__name__)


class HuggingFaceCacheManager:


    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "microdolphin"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = self.cache_dir / "models"
        self.datasets_dir = self.cache_dir / "datasets"
        self.metadata_file = self.cache_dir / "cache_metadata.json"

        self.models_dir.mkdir(exist_ok=True)
        self.datasets_dir.mkdir(exist_ok=True)

        self.metadata = self._load_metadata()
        self.hf_api = HfApi()

    def _load_metadata(self) -> Dict[str, Any]:

        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache metadata: {e}")
        return {"models": {}, "datasets": {}}

    def _save_metadata(self):

        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save cache metadata: {e}")

    def _get_model_hash(self, model_id: str) -> str:

        return hashlib.md5(model_id.encode()).hexdigest()[:8]

    def _get_dataset_hash(self, dataset_id: str) -> str:

        return hashlib.md5(dataset_id.encode()).hexdigest()[:8]

    def cache_model(self, model_id: str, force_download: bool = False) -> bool:

        logger.info(f"Caching model: {model_id}")

        model_hash = self._get_model_hash(model_id)
        model_cache_dir = self.models_dir / model_hash

        if not force_download and model_id in self.metadata["models"]:
            cached_info = self.metadata["models"][model_id]
            if model_cache_dir.exists():
                logger.info(f"Model {model_id} already cached")
                return True

        try:
            logger.info(f"Downloading model {model_id}...")
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                cache_dir=str(model_cache_dir),
                torch_dtype=torch.float16,
                trust_remote_code=True,
                device_map="auto"
            )

            logger.info(f"Downloading tokenizer for {model_id}...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                cache_dir=str(model_cache_dir),
                trust_remote_code=True
            )

            # Get vocab size safely
            vocab_size = None
            if hasattr(model.config, "vocab_size"):
                vocab_size = model.config.vocab_size
            elif hasattr(tokenizer, "vocab_size"):
                vocab_size = tokenizer.vocab_size
            else:
                vocab_size = len(tokenizer)

            self.metadata["models"][model_id] = {
                "hash": model_hash,
                "cached_at": str(model_cache_dir),
                "model_type": getattr(model.config, "model_type", "unknown"),
                "vocab_size": vocab_size,
                "num_parameters": sum(p.numel() for p in model.parameters())
            }
            self._save_metadata()

            del model
            torch.cuda.empty_cache()

            logger.info(f"Successfully cached model: {model_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to cache model {model_id}: {e}")
            return False

    def cache_dataset(self, dataset_id: str, force_download: bool = False) -> bool:

        logger.info(f"Caching dataset: {dataset_id}")

        dataset_hash = self._get_dataset_hash(dataset_id)
        dataset_cache_dir = self.datasets_dir / dataset_hash

        if not force_download and dataset_id in self.metadata["datasets"]:
            cached_info = self.metadata["datasets"][dataset_id]
            if dataset_cache_dir.exists():
                logger.info(f"Dataset {dataset_id} already cached")
                return True

        try:
            logger.info(f"Downloading dataset {dataset_id}...")
            dataset = load_dataset(dataset_id, cache_dir=str(dataset_cache_dir))

            self.metadata["datasets"][dataset_id] = {
                "hash": dataset_hash,
                "cached_at": str(dataset_cache_dir),
                "splits": list(dataset.keys()) if hasattr(dataset, 'keys') else ['train'],
                "size": len(dataset) if hasattr(dataset, '__len__') else 0
            }
            self._save_metadata()

            logger.info(f"Successfully cached dataset: {dataset_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to cache dataset {dataset_id}: {e}")
            return False

    def generate_dataset_from_config(self, config: Dict[str, Any]) -> Optional[str]:

        logger.info("Dataset generation not yet implemented")
        return None

    def get_cached_model_path(self, model_id: str) -> Optional[str]:

        if model_id in self.metadata["models"]:
            return self.metadata["models"][model_id]["cached_at"]
        return None

    def get_cached_dataset_path(self, dataset_id: str) -> Optional[str]:

        if dataset_id in self.metadata["datasets"]:
            return self.metadata["datasets"][dataset_id]["cached_at"]
        return None

    def list_cached_models(self) -> List[str]:

        return list(self.metadata["models"].keys())

    def list_cached_datasets(self) -> List[str]:

        return list(self.metadata["datasets"].keys())

    def cache_from_config(self, config: Dict[str, Any], max_workers: int = 4) -> bool:

        logger.info("Starting bulk caching from config...")

        models_to_cache = set()
        datasets_to_cache = set()

        if "models" in config:
            for model_name, model_config in config["models"].items():
                if "base-model" in model_config:
                    models_to_cache.add(model_config["base-model"])
                if "base-model-ensemble" in model_config:
                    pass

        if "ensembles" in config:
            for ensemble_name, ensemble_config in config["ensembles"].items():
                if "members" in ensemble_config:
                    for member in ensemble_config["members"]:
                        if "model" in member:
                            models_to_cache.add(member["model"])

        def extract_datasets(data_config):
            if isinstance(data_config, dict):
                if "path" in data_config and isinstance(data_config["path"], str):
                    if "/" in data_config["path"] and not Path(data_config["path"]).exists():
                        datasets_to_cache.add(data_config["path"])
                if "data" in data_config:
                    if isinstance(data_config["data"], list):
                        for item in data_config["data"]:
                            extract_datasets(item)
                    else:
                        extract_datasets(data_config["data"])

        if "models" in config:
            for model_name, model_config in config["models"].items():
                if "data" in model_config:
                    extract_datasets(model_config["data"])

        if "ensembles" in config:
            for ensemble_name, ensemble_config in config["ensembles"].items():
                if "data" in ensemble_config:
                    extract_datasets(ensemble_config["data"])

        success = True
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            model_futures = {executor.submit(self.cache_model, model_id): model_id
                           for model_id in models_to_cache}
            for future in as_completed(model_futures):
                model_id = model_futures[future]
                try:
                    if not future.result():
                        success = False
                except Exception as e:
                    logger.error(f"Error caching model {model_id}: {e}")
                    success = False

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            dataset_futures = {executor.submit(self.cache_dataset, dataset_id): dataset_id
                             for dataset_id in datasets_to_cache}
            for future in as_completed(dataset_futures):
                dataset_id = dataset_futures[future]
                try:
                    if not future.result():
                        success = False
                except Exception as e:
                    logger.error(f"Error caching dataset {dataset_id}: {e}")
                    success = False

        logger.info("Bulk caching completed")
        return success

    def clear_cache(self, model_ids: Optional[List[str]] = None,
                   dataset_ids: Optional[List[str]] = None):

        if model_ids:
            for model_id in model_ids:
                if model_id in self.metadata["models"]:
                    cache_path = Path(self.metadata["models"][model_id]["cached_at"])
                    if cache_path.exists():
                        import shutil
                        shutil.rmtree(cache_path)
                    del self.metadata["models"][model_id]
                    logger.info(f"Cleared cache for model: {model_id}")
        elif model_ids is not None:
            for model_id in list(self.metadata["models"].keys()):
                cache_path = Path(self.metadata["models"][model_id]["cached_at"])
                if cache_path.exists():
                    import shutil
                    shutil.rmtree(cache_path)
                del self.metadata["models"][model_id]
            logger.info("Cleared all model caches")

        if dataset_ids:
            for dataset_id in dataset_ids:
                if dataset_id in self.metadata["datasets"]:
                    cache_path = Path(self.metadata["datasets"][dataset_id]["cached_at"])
                    if cache_path.exists():
                        import shutil
                        shutil.rmtree(cache_path)
                    del self.metadata["datasets"][dataset_id]
                    logger.info(f"Cleared cache for dataset: {dataset_id}")
        elif dataset_ids is not None:
            for dataset_id in list(self.metadata["datasets"].keys()):
                cache_path = Path(self.metadata["datasets"][dataset_id]["cached_at"])
                if cache_path.exists():
                    import shutil
                    shutil.rmtree(cache_path)
                del self.metadata["datasets"][dataset_id]
            logger.info("Cleared all dataset caches")

        self._save_metadata()