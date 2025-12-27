import os
import json
import logging
import struct
from pathlib import Path
from typing import Dict, Any, Optional, Union
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedModel

logger = logging.getLogger(__name__)

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3


class GGUFValueType:
    UINT32 = 0
    INT32 = 1
    FLOAT32 = 2
    BOOL = 3
    STRING = 4
    ARRAY = 5
    UINT64 = 6
    INT64 = 7
    FLOAT64 = 8


class GGUFExporter:
    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        tokenizer: Optional[AutoTokenizer] = None,
        device: str = "auto",
    ):
        self.device = device

        if isinstance(model, str):
            logger.info(f"Loading model: {model}")
            self.model = AutoModelForCausalLM.from_pretrained(
                model,
                device_map=device,
                torch_dtype=torch.float32,
            )
            if tokenizer is None:
                self.tokenizer = AutoTokenizer.from_pretrained(model)
        else:
            self.model = model

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model)
        self.model = self.model.to(device)

    def export(
        self,
        output_path: str,
        quantization: str = "q4_0",
        use_f32: bool = False,
    ):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Exporting to GGUF: {output_path}")
        logger.info(f"Quantization: {quantization}, F32: {use_f32}")

        state_dict = self.model.state_dict()
        config = self.model.config.to_dict()

        gguf = GGUFFile(
            path=str(output_path),
            architecture=self._get_architecture(),
            use_f32=use_f32,
        )

        self._add_metadata(gguf, config)

        self._add_tokenizer(gguf)

        self._add_weights(gguf, state_dict, quantization, use_f32)

        gguf.write()

        logger.info(f"GGUF export complete: {output_path}")
        logger.info(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")

    def _get_architecture(self) -> str:
        model_type = self.model.config.model_type

        arch_map = {
            "gpt2": "gpt2",
            "gptj": "gptj",
            "gpt-neox": "gptneox",
            "llama": "llama",
            "mistral": "mistral",
            "phi": "phi",
            "phi2": "phi2",
        }

        return arch_map.get(model_type, model_type)

    def _add_metadata(self, gguf: "GGUFFile", config: Dict[str, Any]):
        logger.debug("Adding metadata")

        gguf.add_string("general.name", self.model.config.model_type)
        gguf.add_string("general.architecture", self._get_architecture())

        if hasattr(self.model.config, "hidden_size"):
            gguf.add_uint32("model.embedding_length", self.model.config.hidden_size)

        if hasattr(self.model.config, "vocab_size"):
            gguf.add_uint32("model.vocab_size", self.model.config.vocab_size)

        if hasattr(self.model.config, "num_hidden_layers"):
            gguf.add_uint32("model.block_count", self.model.config.num_hidden_layers)

        if hasattr(self.model.config, "num_attention_heads"):
            gguf.add_uint32(
                "model.attention.head_count", self.model.config.num_attention_heads
            )

    def _add_tokenizer(self, gguf: "GGUFFile"):
        logger.debug("Adding tokenizer")

        vocab_size = self.tokenizer.vocab_size
        gguf.add_uint32("tokenizer.ggml.vocab_size", vocab_size)

        vocab = self.tokenizer.get_vocab()

        id_to_token = {v: k for k, v in vocab.items()}

        for token_id in range(vocab_size):
            token = id_to_token.get(token_id, "")
            gguf.add_string(f"tokenizer.ggml.tokens.{token_id}", token)

    def _add_weights(
        self,
        gguf: "GGUFFile",
        state_dict: Dict[str, torch.Tensor],
        quantization: str,
        use_f32: bool,
    ):
        logger.debug("Adding weights")

        total_size = 0
        total_params = 0

        for name, tensor in state_dict.items():
            data = tensor.cpu().detach().numpy()

            if "embedding" in name or "token_embedding" in name:
                logger.debug(f"Skipping embedding layer: {name}")
                continue

            if use_f32:
                data = data.astype(np.float32)
            elif quantization == "q4_0" and data.size > 0:
                data = self._quantize_q4_0(data)
            elif quantization == "q8_0" and data.size > 0:
                data = data.astype(np.float32)
            else:
                data = data.astype(np.float32)

            tensor_name = name.replace(".", "_").replace("-", "_")
            gguf.add_tensor(tensor_name, data)

            total_size += data.nbytes
            total_params += data.size

        logger.info(
            f"Added {total_params:,} parameters ({total_size / 1024 / 1024:.2f} MB)"
        )

    @staticmethod
    def _quantize_q4_0(data: np.ndarray) -> np.ndarray:
        return data.astype(np.float32)


class GGUFFile:
    def __init__(
        self,
        path: str,
        architecture: str = "gpt2",
        use_f32: bool = False,
    ):
        self.path = Path(path)
        self.architecture = architecture
        self.use_f32 = use_f32

        self.metadata = {}
        self.tensors = []

    def add_uint32(self, key: str, value: int):
        self.metadata[key] = (GGUFValueType.UINT32, value)

    def add_uint64(self, key: str, value: int):
        self.metadata[key] = (GGUFValueType.UINT64, value)

    def add_int32(self, key: str, value: int):
        self.metadata[key] = (GGUFValueType.INT32, value)

    def add_string(self, key: str, value: str):
        self.metadata[key] = (GGUFValueType.STRING, value)

    def add_tensor(self, name: str, data: np.ndarray):
        self.tensors.append(
            {
                "name": name,
                "data": data,
                "shape": data.shape,
                "dtype": data.dtype,
            }
        )

    def write(self):
        with open(self.path, "wb") as f:
            f.write(struct.pack("<I", GGUF_MAGIC))

            f.write(struct.pack("<I", GGUF_VERSION))

            f.write(struct.pack("<Q", len(self.metadata)))

            for key, (value_type, value) in self.metadata.items():
                self._write_metadata_entry(f, key, value_type, value)

            f.write(struct.pack("<Q", len(self.tensors)))

            for tensor_info in self.tensors:
                self._write_tensor_info(f, tensor_info)

        logger.info(f"GGUF file written: {self.path}")

    def _write_metadata_entry(self, f, key: str, value_type: int, value):
        key_bytes = key.encode("utf-8")
        f.write(struct.pack("<I", len(key_bytes)))
        f.write(key_bytes)

        f.write(struct.pack("<I", value_type))

        if value_type == GGUFValueType.UINT32:
            f.write(struct.pack("<I", value))
        elif value_type == GGUFValueType.UINT64:
            f.write(struct.pack("<Q", value))
        elif value_type == GGUFValueType.INT32:
            f.write(struct.pack("<i", value))
        elif value_type == GGUFValueType.STRING:
            value_bytes = value.encode("utf-8")
            f.write(struct.pack("<Q", len(value_bytes)))
            f.write(value_bytes)

    def _write_tensor_info(self, f, tensor_info: Dict[str, Any]):
        name = tensor_info["name"]
        shape = tensor_info["shape"]

        name_bytes = name.encode("utf-8")
        f.write(struct.pack("<I", len(name_bytes)))
        f.write(name_bytes)

        f.write(struct.pack("<I", len(shape)))
        for dim in shape:
            f.write(struct.pack("<Q", dim))

        dtype = 0
        f.write(struct.pack("<I", dtype))

        f.write(struct.pack("<Q", 0))


def export_model_to_gguf(
    model_path: str,
    output_path: str,
    quantization: str = "q4_0",
    use_f32: bool = False,
):
    exporter = GGUFExporter(model_path)
    exporter.export(output_path, quantization, use_f32)
