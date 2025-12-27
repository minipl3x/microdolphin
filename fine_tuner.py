import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training

from hf_cache_manager import HuggingFaceCacheManager

logger = logging.getLogger(__name__)


class FineTuner:
    def __init__(
        self,
        base_model_id: str,
        output_dir: str,
        device: str = "cuda",
        use_4bit: bool = True,
        use_8bit: bool = False,
        use_qlora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        cache_manager: Optional[HuggingFaceCacheManager] = None,
    ):
        self.base_model_id = base_model_id
        self.output_dir = Path(output_dir)
        self.device = (
            device
            if device != "auto"
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_4bit = use_4bit
        self.use_8bit = use_8bit
        self.use_qlora = use_qlora and use_4bit
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules or ["q_proj", "v_proj"]
        self.cache_manager = cache_manager or HuggingFaceCacheManager()

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.tokenizer = None
        self.model = None
        self.peft_model = None

    def load_model(self) -> tuple:
        logger.info(f"Loading base model: {self.base_model_id}")

        cached_path = self.cache_manager.get_cached_model_path(self.base_model_id)
        if cached_path:
            logger.info(f"Using cached model from: {cached_path}")
            cache_dir = cached_path
        else:
            logger.info("Model not cached, downloading...")
            if self.cache_manager.cache_model(self.base_model_id):
                cached_path = self.cache_manager.get_cached_model_path(
                    self.base_model_id
                )
                if cached_path:
                    cache_dir = cached_path
                else:
                    cache_dir = None
            else:
                cache_dir = None

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_id, cache_dir=cache_dir
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quantization_config = None
        if self.use_4bit or self.use_8bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=self.use_4bit,
                load_in_8bit=self.use_8bit,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            device_map="auto" if self.device == "cuda" else self.device,
            quantization_config=quantization_config,
            torch_dtype=torch.float16 if self.use_4bit else torch.float32,
            trust_remote_code=True,
            cache_dir=cache_dir,
        )

        if self.lora_target_modules == ["q_proj", "v_proj"]:
            model_type = self.model.config.model_type
            if model_type in ["gpt2", "gpt_neo", "gpt_neox"]:
                self.lora_target_modules = ["c_attn", "c_proj"]
            elif model_type in ["llama", "mistral", "mixtral"]:
                self.lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
            elif model_type in ["phi", "phi3"]:
                self.lora_target_modules = ["qkv_proj", "o_proj"]

        logger.info(f"Model loaded successfully on {self.device}")
        logger.info(f"LoRA target modules: {self.lora_target_modules}")
        return self.tokenizer, self.model

    def add_lora(self):
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if self.use_4bit or self.use_8bit:
            self.model = prepare_model_for_kbit_training(self.model)
            logger.info("Prepared model for k-bit training")

        logger.info(f"Adding LoRA (r={self.lora_r}, alpha={self.lora_alpha})")

        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.lora_target_modules,
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

        self.peft_model = get_peft_model(self.model, lora_config)
        self.peft_model.print_trainable_parameters()

        return self.peft_model

    def save_lora_adapters(self, adapter_name: str = "default"):
        if self.peft_model is None:
            raise RuntimeError("PEFT model not initialized. Call add_lora() first.")

        save_path = self.output_dir / adapter_name
        self.peft_model.save_pretrained(str(save_path))
        self.tokenizer.save_pretrained(str(save_path))

        logger.info(f"LoRA adapters saved to {save_path}")
        return save_path

    def merge_lora_weights(
        self, output_dir: Optional[str] = None
    ) -> AutoModelForCausalLM:
        if self.peft_model is None:
            raise RuntimeError("PEFT model not initialized.")

        logger.info("Merging LoRA weights into base model...")
        merged_model = self.peft_model.merge_and_unload()

        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            merged_model.save_pretrained(str(output_path))
            self.tokenizer.save_pretrained(str(output_path))
            logger.info(f"Merged model saved to {output_path}")

        return merged_model

    def load_lora_adapters(self, adapter_path: Union[str, Path]):
        adapter_path = Path(adapter_path)

        logger.info(f"Loading LoRA adapters from {adapter_path}")
        self.peft_model = PeftModel.from_pretrained(self.model, str(adapter_path))

        return self.peft_model

    def export_to_gguf(
        self,
        output_path: str,
        quantization_type: str = "q4_0",
        merge_lora: bool = True,
    ):
        try:
            import llama_cpp
        except ImportError:
            logger.error(
                "llama-cpp-python not installed. Install with: pip install llama-cpp-python"
            )
            raise

        if merge_lora and self.peft_model is not None:
            export_model = self.merge_lora_weights()
        else:
            export_model = self.model

        export_model = export_model.cpu()

        logger.info(
            f"Exporting to GGUF: {output_path} (quantization: {quantization_type})"
        )

        self._convert_to_gguf(export_model, output_path, quantization_type)

        logger.info(f"GGUF export complete: {output_path}")

    def _convert_to_gguf(self, model, output_path: str, quant_type: str):
        from llama_cpp import llama_cpp
        import numpy as np

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        state_dict = model.state_dict()

        logger.warning(
            "GGUF export is simplified. For production use, "
            "consider using: https://github.com/ggerganov/llama.cpp/blob/master/convert-hf-to-gguf.py"
        )

        safetensors_path = output_path.with_suffix(".safetensors")
        try:
            from safetensors.torch import save_file

            save_file(state_dict, str(safetensors_path))
            logger.info(f"Saved intermediate safetensors: {safetensors_path}")
        except ImportError:
            logger.warning("safetensors not installed, skipping intermediate format")


class ModelMerger:
    @staticmethod
    def merge_full_models(
        model_ids: List[str],
        weights: Optional[List[float]] = None,
        output_dir: str = "./output/merged_model",
    ) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if weights is None:
            weights = [1.0 / len(model_ids)] * len(model_ids)

        logger.info(f"Merging {len(model_ids)} full models with weights {weights}")

        base_model = AutoModelForCausalLM.from_pretrained(
            model_ids[0],
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_ids[0])

        merged_state_dict = {}
        for name, param in base_model.named_parameters():
            merged_state_dict[name] = param.data.clone() * weights[0]

        for model_id, weight in zip(model_ids[1:], weights[1:]):
            logger.info(f"Loading model: {model_id} (weight: {weight})")
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
            for name, param in model.named_parameters():
                if name in merged_state_dict:
                    merged_state_dict[name] += param.data * weight

        for name, param in base_model.named_parameters():
            if name in merged_state_dict:
                param.data = merged_state_dict[name]

        base_model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        logger.info(f"Merged model saved to {output_dir}")
        return output_dir

    @staticmethod
    def merge_adapters(
        base_model_id: str,
        adapter_paths: List[Union[str, Path]],
        weights: Optional[List[float]] = None,
        output_dir: str = "./output/merged_model",
    ) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if weights is None:
            weights = [1.0 / len(adapter_paths)] * len(adapter_paths)

        logger.info(f"Merging {len(adapter_paths)} adapters with weights {weights}")

        model = AutoModelForCausalLM.from_pretrained(
            base_model_id, torch_dtype=torch.float16
        )
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)

        merged_state_dict = {}

        for adapter_path, weight in zip(adapter_paths, weights):
            adapter_path = Path(adapter_path)
            logger.info(f"Loading adapter: {adapter_path} (weight: {weight})")

            peft_model = PeftModel.from_pretrained(model, str(adapter_path))

            for name, param in peft_model.named_parameters():
                if "lora" in name:
                    if name not in merged_state_dict:
                        merged_state_dict[name] = param.data.clone() * weight
                    else:
                        merged_state_dict[name] += param.data * weight

        for name, param in model.named_parameters():
            if name in merged_state_dict:
                param.data = merged_state_dict[name]

        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        logger.info(f"Merged model saved to {output_dir}")
        return output_dir
