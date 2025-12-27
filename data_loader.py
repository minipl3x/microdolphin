import os
from pathlib import Path
from typing import Optional, Union, List, Dict, Any, Callable, Iterator
import logging
import json

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, load_dataset, IterableDataset, concatenate_datasets
from transformers import AutoTokenizer
import yaml

from hf_cache_manager import HuggingFaceCacheManager

logger = logging.getLogger(__name__)


class DataLoader:
    def __init__(self, tokenizer: Optional[AutoTokenizer] = None, cache_manager: Optional[HuggingFaceCacheManager] = None):
        self.tokenizer = tokenizer
        self.cache_manager = cache_manager or HuggingFaceCacheManager()

    def load_parquet(
        self,
        path: Union[str, Path],
        text_column: str = "text",
        instruction_column: Optional[str] = None,
        question_column: Optional[str] = None,
        response_column: Optional[str] = None,
        split_ratio: float = 0.9,
        streaming: bool = True,
    ) -> Union[Dataset, DatasetDict, IterableDataset]:
        path = Path(path)

        parquet_files = self._find_parquet_files(path)

        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found at {path}")

        logger.info(f"Found {len(parquet_files)} parquet file(s)")

        if streaming:
            logger.info("Loading in streaming mode (memory-optimized)")
            return self._load_parquet_streaming(
                parquet_files,
                text_column,
                instruction_column,
                question_column,
                response_column,
                split_ratio,
            )

        logger.info(
            "Loading dataset with memory mapping (efficient for most use cases)"
        )
        return self._load_parquet_inmemory(
            parquet_files,
            text_column,
            instruction_column,
            question_column,
            response_column,
            split_ratio,
        )

    def _load_parquet_streaming(
        self,
        parquet_files: List[Path],
        text_column: str,
        instruction_column: Optional[str],
        question_column: Optional[str],
        response_column: Optional[str],
        split_ratio: float,
    ) -> IterableDataset:
        def parquet_generator():
            import hashlib

            seen_hashes = set()
            max_seen_size = 10000
            hash_queue = []

            def get_text_hash(text):
                return hashlib.md5(text.encode()).digest()[:8]

            for file_path in parquet_files:
                logger.info(f"Streaming from {file_path}")

                parquet_file = pq.ParquetFile(file_path)

                for batch in parquet_file.iter_batches(batch_size=1000):
                    batch_dict = batch.to_pydict()
                    num_rows = len(batch_dict[list(batch_dict.keys())[0]])

                    for i in range(num_rows):
                        row = {key: batch_dict[key][i] for key in batch_dict}

                        text_parts = []
                        if instruction_column and instruction_column in row:
                            text_parts.append(str(row[instruction_column]))
                        if question_column and question_column in row:
                            text_parts.append(str(row[question_column]))
                        if response_column and response_column in row:
                            text_parts.append(str(row[response_column]))

                        if text_parts:
                            text = " ".join(filter(None, text_parts))
                        elif text_column in row:
                            text = str(row[text_column])
                        else:
                            continue

                        text_hash = get_text_hash(text)
                        if text_hash not in seen_hashes:
                            seen_hashes.add(text_hash)
                            hash_queue.append(text_hash)
                            yield {text_column: text}

                            if len(seen_hashes) > max_seen_size:
                                oldest_hash = hash_queue.pop(0)
                                seen_hashes.discard(oldest_hash)

        dataset = IterableDataset.from_generator(parquet_generator)
        logger.info("Created streaming dataset")

        return dataset

    def _load_parquet_inmemory(
        self,
        parquet_files: List[Path],
        text_column: str,
        instruction_column: Optional[str],
        question_column: Optional[str],
        response_column: Optional[str],
        split_ratio: float,
    ) -> Union[Dataset, DatasetDict]:
        logger.info("Using memory-mapped loading for efficient access")
        dataset = load_dataset(
            "parquet",
            data_files=[str(f) for f in parquet_files],
            split="train",
        )

        logger.info(f"Loaded dataset: {len(dataset)} rows")

        if instruction_column or question_column or response_column:

            def map_columns(example):
                parts = []
                if instruction_column and instruction_column in example:
                    parts.append(str(example[instruction_column]))
                if question_column and question_column in example:
                    parts.append(str(example[question_column]))
                if response_column and response_column in example:
                    parts.append(str(example[response_column]))

                example[text_column] = (
                    " ".join(filter(None, parts))
                    if parts
                    else example.get(text_column, "")
                )
                return example

            dataset = dataset.map(map_columns, batched=False)
            logger.info("Mapped columns")

        if text_column not in dataset.column_names:
            raise ValueError(
                f"Text column '{text_column}' not found. "
                f"Available columns: {dataset.column_names}"
            )

        if split_ratio < 1.0:
            split = dataset.train_test_split(train_size=split_ratio)
            logger.info(
                f"Split dataset: train={len(split['train'])}, eval={len(split['test'])}"
            )
            return split

        return dataset

    def load_json(
        self,
        path: Union[str, Path],
        text_column: str = "text",
        split_ratio: float = 0.9,
        streaming: bool = True,
    ) -> Union[Dataset, DatasetDict, IterableDataset]:
        path = Path(path)

        if path.is_dir():
            json_files = self._find_json_files(path)
            if not json_files:
                raise FileNotFoundError(
                    f"No JSON/JSONL files found in directory: {path}"
                )

            if streaming:
                logger.info(
                    f"Loading {len(json_files)} JSON files from directory in streaming mode"
                )
                data_files = [str(f) for f in json_files]
                dataset = load_dataset(
                    "json",
                    data_files=data_files,
                    split="train",
                    streaming=True,
                )
                return dataset
            else:
                datasets = []
                for json_file in json_files:
                    ds = load_dataset("json", data_files=str(json_file), split="train")
                    datasets.append(ds)

                if len(datasets) == 1:
                    dataset = datasets[0]
                else:
                    dataset = concatenate_datasets(datasets)
        else:
            if streaming:
                logger.info("Loading JSON in streaming mode (memory-optimized)")
                dataset = load_dataset(
                    "json",
                    data_files=str(path),
                    split="train",
                    streaming=True,
                )
                return dataset

            logger.warning(
                "Loading entire JSON into memory - use streaming=True for large datasets"
            )
            dataset = load_dataset("json", data_files=str(path), split="train")

        if split_ratio > 0.0 and split_ratio < 1.0 and len(dataset) > 1:
            split = dataset.train_test_split(train_size=split_ratio)
            return split

        return dataset

    def load_csv(
        self,
        path: Union[str, Path],
        text_column: str = "text",
        split_ratio: float = 0.9,
        streaming: bool = True,
    ) -> Union[Dataset, DatasetDict, IterableDataset]:
        if streaming:
            logger.info("Loading CSV in streaming mode (memory-optimized)")
            dataset = load_dataset(
                "csv",
                data_files=str(path),
                split="train",
                streaming=True,
            )
            return dataset

        logger.warning(
            "Loading entire CSV into memory - use streaming=True for large datasets"
        )
        dataset = load_dataset("csv", data_files=str(path), split="train")
        logger.info(f"Loaded CSV: {len(dataset)} rows")

        if split_ratio < 1.0:
            split = dataset.train_test_split(train_size=split_ratio)
            return split

        return dataset

    def load_cot_yaml(
        self,
        path: Union[str, Path],
        text_column: str = "text",
        split_ratio: float = 0.9,
    ) -> Union[Dataset, DatasetDict]:
        path = Path(path)

        if path.is_file():
            yaml_files = [path]
        elif path.is_dir():
            yaml_files = list(path.glob("**/*.yaml")) + list(path.glob("**/*.yml"))
        else:
            raise FileNotFoundError(f"Path not found: {path}")

        if not yaml_files:
            raise FileNotFoundError(f"No YAML files found in {path}")

        logger.info(f"Loading CoT data from {len(yaml_files)} YAML files")

        all_examples = []

        for yaml_file in yaml_files:
            try:
                with open(yaml_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)

                if not data:
                    logger.warning(f"Empty or invalid YAML file: {yaml_file}")
                    continue

                for item in data:
                    if not isinstance(item, dict):
                        continue

                    question = item.get("question", "")
                    steps = item.get("steps", [])
                    answer = item.get("answer", "")
                    domain = item.get("domain", "general")

                    reasoning_text = ""
                    if isinstance(steps, list):
                        for i, step in enumerate(steps, 1):
                            if isinstance(step, str):
                                reasoning_text += f"Step {i}: {step}\n"
                            elif isinstance(step, dict):
                                for key, value in step.items():
                                    reasoning_text += f"{key}: {value}\n"
                    else:
                        reasoning_text = str(steps)

                    formatted_text = (
                        f"Question: {question}\n"
                        f"Domain: {domain}\n"
                        f"Reasoning:\n{reasoning_text.strip()}\n"
                        f"Answer: {answer}"
                    )

                    all_examples.append({text_column: formatted_text})

                logger.info(f"Loaded {len(data)} examples from {yaml_file}")

            except Exception as e:
                logger.error(f"Failed to load {yaml_file}: {e}")
                continue

        if not all_examples:
            raise ValueError(f"No valid CoT examples found in {len(yaml_files)} files")

        dataset = Dataset.from_list(all_examples)

        logger.info(f"Created dataset with {len(dataset)} CoT examples")

        if split_ratio < 1.0:
            split = dataset.train_test_split(train_size=split_ratio)
            logger.info(
                f"Split CoT dataset: train={len(split['train'])}, "
                f"eval={len(split['test'])}"
            )
            return split

        return dataset

    def load_cot_jsonl(
        self,
        path: Union[str, Path],
        text_column: str = "text",
        split_ratio: float = 0.9,
        streaming: bool = True,
    ) -> Union[Dataset, DatasetDict, IterableDataset]:
        path = Path(path)

        if path.is_file():
            jsonl_files = [path]
        elif path.is_dir():
            jsonl_files = list(path.glob("**/*.jsonl"))
        else:
            raise FileNotFoundError(f"Path not found: {path}")

        if not jsonl_files:
            raise FileNotFoundError(f"No JSONL files found in {path}")

        logger.info(f"Loading CoT data from {len(jsonl_files)} JSONL files")

        if streaming:
            logger.info("Loading JSONL in streaming mode (memory-optimized)")

            def jsonl_generator():
                seen_texts = set()

                for file_path in jsonl_files:
                    logger.info(f"Streaming from {file_path}")

                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            for line_num, line in enumerate(f, 1):
                                try:
                                    item = json.loads(line.strip())

                                    messages = item.get("messages", [])
                                    formatted_messages = ""
                                    for msg in messages:
                                        role = msg.get("role", "unknown")
                                        content = msg.get("content", "")
                                        formatted_messages += f"{role}: {content}\n"

                                    reasoning = item.get("reasoning", "")
                                    answer = item.get("answer", "")
                                    model = item.get("model", "")

                                    formatted_text = (
                                        f"Messages:\n{formatted_messages.strip()}\n"
                                        f"Reasoning:\n{reasoning}\n"
                                        f"Answer: {answer}\n"
                                        f"Model: {model}"
                                    )

                                    if formatted_text not in seen_texts:
                                        seen_texts.add(formatted_text)
                                        yield {text_column: formatted_text}

                                        if len(seen_texts) > 100000:
                                            seen_texts.clear()

                                except json.JSONDecodeError as e:
                                    logger.warning(
                                        f"Invalid JSON at line {line_num} in {file_path}: {e}"
                                    )
                                    continue

                    except Exception as e:
                        logger.error(f"Failed to load {file_path}: {e}")
                        continue

            dataset = IterableDataset.from_generator(jsonl_generator)
            logger.info("Created streaming JSONL dataset")
            return dataset

        logger.warning(
            "Loading entire JSONL into memory - use streaming=True for large datasets"
        )

        all_examples = []

        for jsonl_file in jsonl_files:
            try:
                with open(jsonl_file, "r", encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        try:
                            item = json.loads(line.strip())

                            messages = item.get("messages", [])
                            formatted_messages = ""
                            for msg in messages:
                                role = msg.get("role", "unknown")
                                content = msg.get("content", "")
                                formatted_messages += f"{role}: {content}\n"

                            reasoning = item.get("reasoning", "")
                            answer = item.get("answer", "")
                            model = item.get("model", "")

                            formatted_text = (
                                f"Messages:\n{formatted_messages.strip()}\n"
                                f"Reasoning:\n{reasoning}\n"
                                f"Answer: {answer}\n"
                                f"Model: {model}"
                            )

                            all_examples.append({text_column: formatted_text})

                        except json.JSONDecodeError as e:
                            logger.warning(
                                f"Invalid JSON at line {line_num} in {jsonl_file}: {e}"
                            )
                            continue

                logger.info(f"Loaded examples from {jsonl_file}")

            except Exception as e:
                logger.error(f"Failed to load {jsonl_file}: {e}")
                continue

        if not all_examples:
            raise ValueError(f"No valid CoT examples found in {len(jsonl_files)} files")

        dataset = Dataset.from_list(all_examples)

        logger.info(f"Created dataset with {len(dataset)} CoT examples")

        if split_ratio < 1.0:
            split = dataset.train_test_split(train_size=split_ratio)
            logger.info(
                f"Split CoT dataset: train={len(split['train'])}, "
                f"eval={len(split['test'])}"
            )
            return split

        return dataset

    def load_mixed_data(
        self,
        paths: List[Union[str, Path]],
        data_types: List[str],
        text_column: str = "text",
        split_ratio: float = 0.9,
        streaming: bool = True,
    ) -> Union[Dataset, DatasetDict, IterableDataset]:
        if len(paths) != len(data_types):
            raise ValueError("paths and data_types must have same length")

        datasets = []

        for path, data_type in zip(paths, data_types):
            logger.info(f"Loading {data_type} data from {path}")

            if data_type.lower() == "parquet":
                dataset = self.load_parquet(
                    path, text_column=text_column, streaming=streaming
                )
            elif data_type.lower() == "json":
                dataset = self.load_json(
                    path, text_column=text_column, streaming=streaming
                )
            elif data_type.lower() == "csv":
                dataset = self.load_csv(
                    path, text_column=text_column, streaming=streaming
                )
            elif data_type.lower() == "cot":
                dataset = self.load_cot_yaml(path, text_column=text_column)
            else:
                raise ValueError(f"Unsupported data type: {data_type}")

            datasets.append(dataset)

        if len(datasets) == 1:
            return datasets[0]

        regular_datasets = []
        for dataset in datasets:
            if isinstance(dataset, IterableDataset):
                logger.warning("Converting streaming dataset to regular for mixing")
                dataset = Dataset.from_list(list(dataset))
            regular_datasets.append(dataset)

        from datasets import concatenate_datasets

        combined = concatenate_datasets(regular_datasets)

        logger.info(
            f"Combined {len(datasets)} datasets into {len(combined)} total examples"
        )

        if split_ratio < 1.0:
            split = combined.train_test_split(train_size=split_ratio)
            return split

        return combined

    def _evaluate_selector(self, item: Dict[str, Any], selector: Optional[str]) -> str:
        if not selector:
            return ""

        expr = selector.strip()

        def get_by_path(obj: Any, path: str) -> Any:
            cur = obj
            for part in path.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    return None
            return cur

        if ":has(" in expr:
            base, _, rest = expr.partition(":has(")
            field_and_val = rest.rstrip(")")
            try:
                field, val = field_and_val.split(",", 1)
                field = field.strip()
                val = val.strip().strip("'\"")
            except ValueError:
                field, val = field_and_val.strip(), ""

            base = base.replace("[array].", "").strip().strip(".")
            arr = get_by_path(item, base)
            if not isinstance(arr, list):
                arr = item.get(base, []) if isinstance(item.get(base, []), list) else []

            texts: List[str] = []
            for el in arr:
                if isinstance(el, dict) and str(el.get(field, "")).strip() == val:
                    content = (
                        el.get("value")
                        or el.get("content")
                        or el.get("text")
                        or el.get("message")
                    )
                    if content:
                        texts.append(str(content))
            return "\n".join(texts).strip()

        expr = expr.replace("[array].", "")
        val = get_by_path(item, expr)
        if isinstance(val, list):
            out: List[str] = []
            for v in val:
                if isinstance(v, str):
                    out.append(v)
                elif isinstance(v, dict):
                    content = (
                        v.get("value")
                        or v.get("content")
                        or v.get("text")
                        or v.get("message")
                    )
                    if content:
                        out.append(str(content))
            return "\n".join(out).strip()
        return str(val) if val is not None else ""

    def load_with_selectors(
        self,
        data_type: str,
        path: Union[str, Path],
        selectors: Dict[str, str],
        split_ratio: float = 0.9,
        streaming: bool = False,
    ) -> Union[Dataset, DatasetDict]:
        data_type = data_type.lower()
        path_obj = Path(path)

        if data_type == "parquet":
            if path_obj.is_dir():
                parquet_files = self._find_parquet_files(path_obj)
                if not parquet_files:
                    raise FileNotFoundError(f"No parquet files found in {path}")
                data_files = [str(f) for f in parquet_files]
            else:
                data_files = str(path)
            base = load_dataset("parquet", data_files=data_files, split="train")
        elif data_type == "json" or data_type == "jsonl":
            if path_obj.is_dir():
                json_files = self._find_json_files(path_obj)
                if not json_files:
                    raise FileNotFoundError(f"No JSON/JSONL files found in {path}")
                data_files = [str(f) for f in json_files]
            else:
                data_files = str(path)
            base = load_dataset("json", data_files=data_files, split="train")
        elif data_type == "hf":
            cached_path = self.cache_manager.get_cached_dataset_path(path)
            if cached_path:
                logger.info(f"Using cached dataset from: {cached_path}")
                cache_dir = cached_path
            else:
                logger.info("Dataset not cached, downloading...")
                if self.cache_manager.cache_dataset(path):
                    cached_path = self.cache_manager.get_cached_dataset_path(path)
                    if cached_path:
                        cache_dir = cached_path
                    else:
                        cache_dir = None
                else:
                    cache_dir = None

            try:
                base = load_dataset(path, split="train", cache_dir=cache_dir)
            except Exception:
                ds_dict = load_dataset(path, cache_dir=cache_dir)
                first_split = (
                    "train" if "train" in ds_dict else next(iter(ds_dict.keys()))
                )
                base = ds_dict[first_split]
        elif data_type == "yaml":
            base = self.load_cot_yaml(path, text_column="text", split_ratio=1.0)
        elif data_type == "cot":
            base = self.load_cot_yaml(path, text_column="text", split_ratio=1.0)
        else:
            raise ValueError(f"Unsupported data type for selectors: {data_type}")

        def map_example(example: Dict[str, Any]) -> Dict[str, Any]:
            def evaluate_selector(item: Dict[str, Any], selector: Optional[str]) -> str:
                if not selector:
                    return ""

                expr = selector.strip()

                def get_by_path(obj: Any, path: str) -> Any:
                    cur = obj
                    for part in path.split("."):
                        if (
                            isinstance(cur, dict) or hasattr(cur, "__getitem__")
                        ) and part in cur:
                            cur = cur[part]
                        else:
                            return None
                    return cur

                if ":has(" in expr:
                    base, _, rest = expr.partition(":has(")
                    field_and_val = rest.rstrip(")")
                    try:
                        field, val = field_and_val.split(",", 1)
                        field = field.strip()
                        val = val.strip().strip("'\"")
                    except ValueError:
                        field, val = field_and_val.strip(), ""

                    base = base.replace("[array].", "").strip().strip(".")
                    arr = get_by_path(item, base)
                    if not isinstance(arr, list):
                        arr = (
                            item.get(base, [])
                            if isinstance(item.get(base, []), list)
                            else []
                        )

                    texts: List[str] = []
                    for el in arr:
                        if (
                            isinstance(el, dict)
                            and str(el.get(field, "")).strip() == val
                        ):
                            content = (
                                el.get("value")
                                or el.get("content")
                                or el.get("text")
                                or el.get("message")
                            )
                            if content:
                                texts.append(str(content))
                    return "\n".join(texts).strip()

                expr = expr.replace("[array].", "")
                val = get_by_path(item, expr)
                if isinstance(val, list):
                    out: List[str] = []
                    for v in val:
                        if isinstance(v, str):
                            out.append(v)
                        elif isinstance(v, dict):
                            content = (
                                v.get("value")
                                or v.get("content")
                                or v.get("text")
                                or v.get("message")
                            )
                            if content:
                                out.append(str(content))
                    return "\n".join(out).strip()
                return str(val) if val is not None else ""

            sys_txt = evaluate_selector(example, selectors.get("system"))
            human_txt = evaluate_selector(example, selectors.get("human"))
            asst_txt = evaluate_selector(example, selectors.get("assistant"))
            parts = [p for p in [sys_txt, human_txt, asst_txt] if p]
            joined = "\n".join(parts).strip()
            return {
                "system": sys_txt,
                "human": human_txt,
                "assistant": asst_txt,
                "text": joined,
            }

        mapped = base.map(map_example, batched=False)

        if 0.0 < split_ratio < 1.0 and len(mapped) > 1:
            return mapped.train_test_split(train_size=split_ratio)
        return mapped

    def build_ensemble_dataset(
        self,
        ensemble_cfg: Dict[str, Any],
        default_split_ratio: float = 0.9,
    ) -> Union[Dataset, DatasetDict]:
        sources = ensemble_cfg.get("data", [])
        if not sources:
            raise ValueError("Ensemble config has no 'data' sources")

        logger.info(f"Building ensemble from {len(sources)} source(s)")
        built: List[Union[Dataset, DatasetDict]] = []
        for src in sources:
            src_type = str(src.get("type", "parquet")).lower()
            src_path = src.get("path")
            selectors = src.get("selectors") or {}

            if selectors:
                ds = self.load_with_selectors(
                    data_type=src_type,
                    path=src_path,
                    selectors=selectors,
                    split_ratio=default_split_ratio,
                    streaming=False,
                )
            else:
                if src_type == "parquet":
                    try:
                        ds = self.load_parquet(
                            src_path,
                            text_column="text",
                            split_ratio=default_split_ratio,
                            streaming=False,
                        )
                    except ValueError as e:
                        logger.info(
                            f"Source {src_path} missing 'text' column, attempting standard mapping"
                        )
                        ds = self.load_parquet(
                            src_path,
                            text_column="text",
                            instruction_column="instruction",
                            question_column="input",
                            response_column="output",
                            split_ratio=default_split_ratio,
                            streaming=False,
                        )
                elif src_type == "json" or src_type == "jsonl":
                    ds = self.load_json(
                        src_path,
                        text_column="text",
                        split_ratio=default_split_ratio,
                        streaming=False,
                    )
                elif src_type == "csv":
                    ds = self.load_csv(
                        src_path,
                        text_column="text",
                        split_ratio=default_split_ratio,
                        streaming=False,
                    )
                elif src_type == "yaml":
                    ds = self.load_cot_yaml(
                        src_path, text_column="text", split_ratio=default_split_ratio
                    )
                elif src_type == "cot":
                    ds = self.load_cot_yaml(
                        src_path, text_column="text", split_ratio=default_split_ratio
                    )
                elif src_type == "hf":
                    try:
                        ds = load_dataset(src_path, split="train")
                    except Exception:
                        ds_dict = load_dataset(src_path)
                        first_split = (
                            "train"
                            if "train" in ds_dict
                            else next(iter(ds_dict.keys()))
                        )
                        ds = ds_dict[first_split]
                else:
                    raise ValueError(f"Unsupported data type in ensemble: {src_type}")

            built.append(ds)

        from datasets import concatenate_datasets, DatasetDict, load_dataset
        import gc
        import psutil
        import os
        from pathlib import Path
        import pyarrow as pa
        import pyarrow.parquet as pq

        def get_memory_usage_mb():
            try:
                process = psutil.Process(os.getpid())
                return process.memory_info().rss / 1024 / 1024
            except Exception:
                return None

        logger.info("Concatenating ensemble datasets with streaming writes...")
        mem_before = get_memory_usage_mb()
        if mem_before:
            logger.info(f"Memory before concatenation: {mem_before:.1f} MB")

        normalized_datasets = []
        required_columns = ["text"]

        for i, ds in enumerate(built):
            try:
                if isinstance(ds, dict):
                    normalized_splits = {}
                    for split_name, split_data in ds.items():
                        available_cols = list(split_data.column_names)
                        cols_to_keep = [
                            col for col in required_columns if col in available_cols
                        ]

                        if cols_to_keep:
                            normalized_split = split_data.select_columns(cols_to_keep)
                        else:
                            logger.warning(
                                f"Dataset {i} split '{split_name}' has no required columns {required_columns}, available: {available_cols}"
                            )
                            continue

                        normalized_splits[split_name] = normalized_split
                        logger.debug(
                            f"Normalized dataset {i} split '{split_name}': kept columns {cols_to_keep}"
                        )

                    if normalized_splits:
                        normalized_datasets.append(DatasetDict(normalized_splits))
                else:
                    available_cols = list(ds.column_names)
                    cols_to_keep = [
                        col for col in required_columns if col in available_cols
                    ]

                    if cols_to_keep:
                        normalized_ds = ds.select_columns(cols_to_keep)
                        normalized_datasets.append(normalized_ds)
                        logger.debug(
                            f"Normalized dataset {i}: kept columns {cols_to_keep}"
                        )
                    else:
                        logger.warning(
                            f"Dataset {i} has no required columns {required_columns}, available: {available_cols}"
                        )

            except Exception as e:
                logger.error(f"Failed to normalize dataset {i}: {e}")
                continue

        built = normalized_datasets

        try:
            if any(isinstance(ds, dict) for ds in built):
                splits = {}
                for ds in built:
                    if isinstance(ds, dict):
                        for name, part in ds.items():
                            splits.setdefault(name, []).append(part)
                    else:
                        splits.setdefault("train", []).append(ds)

                combined = {}

                for name, parts in splits.items():
                    if len(parts) == 1:
                        combined[name] = parts[0]
                        logger.info(
                            f"Split '{name}': using single dataset with {len(parts[0])} examples"
                        )
                    else:
                        logger.info(
                            f"Concatenating {len(parts)} dataset(s) for split '{name}' with streaming writes"
                        )

                        temp_dir = Path("/tmp/microdolphin_concat") / f"split_{name}"
                        temp_dir.mkdir(parents=True, exist_ok=True)
                        temp_parquet = temp_dir / "concatenated.parquet"

                        parquet_writer = None
                        schema = None
                        total_rows = 0

                        for part_idx, part in enumerate(parts):
                            logger.info(
                                f"Writing part {part_idx + 1}/{len(parts)} ({len(part)} rows) for split '{name}'..."
                            )

                            batch_size = 5000
                            for batch_start in range(0, len(part), batch_size):
                                batch_end = min(batch_start + batch_size, len(part))
                                batch = part.select(range(batch_start, batch_end))

                                batch_df = batch.to_pandas()
                                batch_table = pa.Table.from_pandas(batch_df)

                                if parquet_writer is None:
                                    schema = batch_table.schema
                                    parquet_writer = pq.ParquetWriter(
                                        str(temp_parquet), schema
                                    )

                                parquet_writer.write_table(batch_table)
                                total_rows += len(batch)
                                del batch, batch_df, batch_table

                                if batch_end % 10000 == 0 or batch_end == len(part):
                                    logger.debug(f"Written {total_rows} rows so far...")

                            del part
                            gc.collect()

                        if parquet_writer is not None:
                            parquet_writer.close()
                            logger.info(
                                f"Wrote {total_rows} total rows to disk for split '{name}'"
                            )

                            combined[name] = load_dataset(
                                "parquet", data_files=str(temp_parquet), split="train"
                            )

                        mem_after = get_memory_usage_mb()
                        if mem_after:
                            logger.info(
                                f"Memory after {name} concatenation: {mem_after:.1f} MB"
                            )

                logger.info(
                    f"Successfully built ensemble with splits: {list(combined.keys())}"
                )
                return DatasetDict(combined)
            else:
                if len(built) == 1:
                    result = built[0]
                    logger.info(f"Using single dataset: {len(result)} examples")
                else:
                    logger.info(
                        f"Concatenating {len(built)} dataset(s) with streaming writes"
                    )

                    temp_dir = Path("/tmp/microdolphin_concat") / "main"
                    temp_dir.mkdir(parents=True, exist_ok=True)
                    temp_parquet = temp_dir / "concatenated.parquet"

                    parquet_writer = None
                    schema = None
                    total_rows = 0

                    for ds_idx, ds in enumerate(built):
                        logger.info(
                            f"Writing dataset {ds_idx + 1}/{len(built)} ({len(ds)} rows)..."
                        )

                        batch_size = 5000
                        for batch_start in range(0, len(ds), batch_size):
                            batch_end = min(batch_start + batch_size, len(ds))
                            batch = ds.select(range(batch_start, batch_end))

                            batch_df = batch.to_pandas()
                            batch_table = pa.Table.from_pandas(batch_df)

                            if parquet_writer is None:
                                schema = batch_table.schema
                                parquet_writer = pq.ParquetWriter(
                                    str(temp_parquet), schema
                                )

                            parquet_writer.write_table(batch_table)
                            total_rows += len(batch)
                            del batch, batch_df, batch_table

                            if batch_end % 10000 == 0 or batch_end == len(ds):
                                logger.debug(f"Written {total_rows} rows so far...")

                        del ds
                        gc.collect()

                    if parquet_writer is not None:
                        parquet_writer.close()
                        logger.info(f"Wrote {total_rows} total rows to disk")

                        result = load_dataset(
                            "parquet", data_files=str(temp_parquet), split="train"
                        )
                    else:
                        raise ValueError("No data was concatenated")

                gc.collect()
                mem_after = get_memory_usage_mb()
                if mem_after:
                    logger.info(f"Memory after concatenation: {mem_after:.1f} MB")
                logger.info(
                    f"Successfully built ensemble dataset with {len(result)} examples"
                )
                return result
        except Exception as e:
            logger.error(f"Failed to concatenate ensemble datasets: {e}")
            for i, ds in enumerate(built):
                try:
                    if isinstance(ds, dict):
                        logger.error(
                            f"Source {i}: DatasetDict with splits {list(ds.keys())}"
                        )
                    else:
                        logger.error(
                            f"Source {i}: Dataset with {len(ds)} examples, columns: {ds.column_names}"
                        )
                except Exception:
                    logger.error(f"Source {i}: Unable to inspect")
            raise

    def preprocess_for_training(
        self,
        dataset: Union[Dataset, DatasetDict, IterableDataset],
        text_column: str = "text",
        max_length: Optional[int] = None,
        batch_size: int = 1000,
    ) -> Union[Dataset, DatasetDict, IterableDataset]:
        if self.tokenizer is None:
            logger.warning("Tokenizer not set, skipping preprocessing")
            return dataset

        if max_length is None:
            max_length = getattr(self.tokenizer, "model_max_length", 512)
            if max_length > 2048:
                logger.warning(
                    f"Tokenizer model_max_length is {max_length}, capping to 2048 for memory efficiency"
                )
                max_length = 2048
            elif max_length < 128:
                logger.warning(
                    f"Tokenizer model_max_length is {max_length}, increasing to 512 for better quality"
                )
                max_length = 512

            try:
                import torch

                if torch.cuda.is_available():
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
                    total_gb = total_bytes / (1024**3)
                    free_gb = free_bytes / (1024**3)

                    if total_gb <= 8:
                        suggested = 512 if free_gb >= 1.5 else 256
                        if max_length > suggested:
                            logger.warning(
                                f"Low-VRAM GPU detected (total {total_gb:.2f}GB, free {free_gb:.2f}GB). "
                                f"Reducing max_length from {max_length} to {suggested} to prevent OOM."
                            )
                            max_length = suggested
                    elif total_gb <= 12 and max_length > 1024:
                        logger.warning(
                            f"Moderate-VRAM GPU detected (total {total_gb:.2f}GB). "
                            f"Reducing max_length from {max_length} to 1024 to improve stability."
                        )
                        max_length = 1024
            except Exception:
                pass

            try:
                env_override = os.environ.get("MICRODOLPHIN_MAX_LENGTH")
                if env_override:
                    override_val = int(env_override)
                    if override_val > 0 and override_val < max_length:
                        logger.info(
                            f"Overriding max_length to {override_val} from MICRODOLPHIN_MAX_LENGTH"
                        )
                        max_length = override_val
            except Exception:
                pass

            logger.info(f"Using max_length={max_length} for tokenization")

        try:
            import psutil
            import os

            process = psutil.Process(os.getpid())
            available_memory_mb = psutil.virtual_memory().available / 1024 / 1024
            current_memory_mb = process.memory_info().rss / 1024 / 1024

            if current_memory_mb > 2000:
                batch_size = max(10, batch_size // 10)
                logger.warning(
                    f"High memory usage detected ({current_memory_mb:.0f} MB). Reducing batch_size to {batch_size}"
                )

            if available_memory_mb < 1000:
                batch_size = max(5, batch_size // 20)
                logger.warning(
                    f"Low available memory ({available_memory_mb:.0f} MB). Reducing batch_size to {batch_size}"
                )

            logger.info(
                f"Memory status - Current: {current_memory_mb:.0f} MB, Available: {available_memory_mb:.0f} MB, Batch size: {batch_size}"
            )
        except Exception as e:
            logger.debug(f"Could not check memory status: {e}")

        try:
            if isinstance(dataset, DatasetDict):
                for split_name, split_data in dataset.items():
                    if text_column not in split_data.column_names:
                        logger.error(
                            f"Split '{split_name}' missing required column '{text_column}'. Available: {split_data.column_names}"
                        )
                        raise ValueError(
                            f"Missing column '{text_column}' in split '{split_name}'"
                        )
            elif (
                hasattr(dataset, "column_names")
                and text_column not in dataset.column_names
            ):
                logger.error(
                    f"Dataset missing required column '{text_column}'. Available: {dataset.column_names}"
                )
                raise ValueError(f"Missing column '{text_column}'")
        except Exception as e:
            logger.error(f"Dataset validation failed: {e}")
            raise

        logger.info(f"Tokenizing with truncation enabled (max_length={max_length})")

        def tokenize_function(examples):
            tokens = self.tokenizer(
                examples[text_column],
                padding="max_length",
                truncation=True,
                max_length=max_length,
            )

            input_ids = tokens.get("input_ids", [])
            if isinstance(input_ids, list) and input_ids:
                if (
                    max(
                        len(seq) if isinstance(seq, list) else len([x for x in seq])
                        for seq in input_ids
                    )
                    >= max_length * 0.95
                ):
                    logger.debug(
                        f"Some sequences may be truncated at max_length={max_length}"
                    )

            return tokens

        if isinstance(dataset, DatasetDict):
            processed = {}
            for split_name, split_data in dataset.items():
                logger.info(
                    f"Preprocessing {split_name} split with {len(split_data)} examples..."
                )
                cols_to_remove = (
                    list(split_data.column_names)
                    if hasattr(split_data, "column_names")
                    else [text_column]
                )
                try:
                    processed[split_name] = split_data.map(
                        tokenize_function,
                        batched=True,
                        batch_size=batch_size,
                        remove_columns=cols_to_remove,
                        desc=f"Tokenizing {split_name}",
                    )
                    logger.info(
                        f"✓ Preprocessed {split_name} split: {len(processed[split_name])} examples"
                    )
                except Exception as e:
                    logger.error(f"✗ Failed to preprocess {split_name} split: {e}")
                    raise
            return DatasetDict(processed)
        else:
            logger.info(f"Preprocessing dataset with {len(dataset)} examples...")
            cols_to_remove = (
                list(dataset.column_names)
                if hasattr(dataset, "column_names")
                else [text_column]
            )
            try:
                result = dataset.map(
                    tokenize_function,
                    batched=True,
                    batch_size=batch_size,
                    remove_columns=cols_to_remove,
                    desc="Tokenizing",
                )
                logger.info(f"✓ Preprocessed dataset: {len(result)} examples")
                return result
            except Exception as e:
                logger.error(f"✗ Failed to preprocess dataset: {e}")
                raise

    def _find_parquet_files(self, path: Path) -> List[Path]:
        path = Path(path)

        if path.is_file() and path.suffix == ".parquet":
            return [path]

        if path.is_dir():
            parquet_files = sorted(path.glob("**/*-*.parquet"))

            if not parquet_files:
                parquet_files = sorted(path.glob("**/*.parquet"))

            return parquet_files

        raise FileNotFoundError(f"Path not found: {path}")

    def _find_json_files(self, path: Path) -> List[Path]:
        path = Path(path)

        if path.is_file() and path.suffix in [".json", ".jsonl"]:
            return [path]

        if path.is_dir():
            json_files = sorted(path.glob("**/*.json"))
            jsonl_files = sorted(path.glob("**/*.jsonl"))

            return json_files + jsonl_files

        raise FileNotFoundError(f"Path not found: {path}")

    def create_instruction_dataset(
        self,
        data: List[Dict[str, str]],
        instruction_key: str = "instruction",
        input_key: str = "input",
        output_key: str = "output",
    ) -> Dataset:
        formatted_texts = []

        for item in data:
            instruction = item.get(instruction_key, "")
            input_text = item.get(input_key, "")
            output = item.get(output_key, "")

            if input_text:
                text = f"{instruction}\n{input_text}\n{output}"
            else:
                text = f"{instruction}\n{output}"

            formatted_texts.append({"text": text})

        return Dataset.from_list(formatted_texts)

    def filter_dataset(
        self,
        dataset: Dataset,
        filter_fn: Callable[[Dict[str, Any]], bool],
        batch_size: int = 1000,
    ) -> Dataset:
        return dataset.filter(filter_fn, batched=False)

    def analyze_dataset(
        self,
        dataset: Union[Dataset, IterableDataset],
        max_samples: int = 10000,
    ) -> Dict[str, Any]:
        if isinstance(dataset, IterableDataset):
            logger.info(f"Analyzing first {max_samples} samples from streaming dataset")
            stats = {
                "total_samples": "unknown (streaming)",
                "sampled_rows": 0,
            }

            lengths = []
            for i, example in enumerate(dataset):
                if i >= max_samples:
                    break
                stats["sampled_rows"] = i + 1

                if i == 0:
                    stats["column_names"] = list(example.keys())

                if "text" in example:
                    lengths.append(len(str(example["text"]).split()))

            if lengths:
                stats["text_stats"] = {
                    "min_length": min(lengths),
                    "max_length": max(lengths),
                    "avg_length": sum(lengths) / len(lengths),
                }

            return stats

        stats = {
            "total_samples": len(dataset),
            "column_names": dataset.column_names,
            "column_types": {
                col: dataset.features[col] for col in dataset.column_names
            },
        }

        if "text" in dataset.column_names:
            sample_size = min(len(dataset), max_samples)
            if sample_size < len(dataset):
                logger.info(f"Sampling {sample_size} rows for text analysis")
                indices = range(0, len(dataset), len(dataset) // sample_size)
                sampled_texts = [
                    dataset[i]["text"] for i in list(indices)[:sample_size]
                ]
            else:
                sampled_texts = dataset["text"]

            lengths = [len(str(text).split()) for text in sampled_texts]
            stats["text_stats"] = {
                "min_length": min(lengths),
                "max_length": max(lengths),
                "avg_length": sum(lengths) / len(lengths),
                "sampled": sample_size < len(dataset),
            }

        return stats
