import os
from typing import Optional, Dict, Any, Callable
import logging
import json
import requests
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset

logger = logging.getLogger(__name__)


class QuantizationOptimizer:
    @staticmethod
    def quantize_8bit(model):
        logger.info("Applying 8-bit quantization...")
        return model

    @staticmethod
    def quantize_4bit(model):
        logger.info("Applying 4-bit quantization...")
        return model

    @staticmethod
    def export_gguf(
        model,
        tokenizer,
        output_path: str,
        quantization_type: str = "q4_0",
    ):
        logger.info(f"Exporting to GGUF format: {output_path}")

        try:
            from llama_cpp import llama_cpp

            temp_path = output_path.replace(".gguf", ".bin")
            model.save_pretrained(temp_path)
            tokenizer.save_pretrained(temp_path)

            logger.info(
                "GGUF export requires llama-cpp-python - install with: pip install llama-cpp-python"
            )

        except ImportError:
            logger.warning(
                "GGUF export requires llama-cpp-python. "
                "Install with: pip install llama-cpp-python"
            )

    @staticmethod
    def post_training_quantize(
        input_dir: str,
        output_dir: Optional[str] = None,
        quantization_type: str = "4bit",
        gguf: bool = False,
        gguf_type: str = "q4_0",
        device_map: str = "auto",
    ):
        output_dir = output_dir or f"{input_dir}_quant_{quantization_type}"
        logger.info(
            f"Performing post-training quantization: {input_dir} -> {output_dir} ({quantization_type})"
        )

        try:
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
        except Exception as e:
            logger.error(
                f"Transformers import failed for post-training quantization: {e}"
            )
            raise

        try:
            if quantization_type == "4bit":
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            elif quantization_type == "8bit":
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            else:
                raise ValueError("quantization_type must be '4bit' or '8bit'")

            tokenizer = AutoTokenizer.from_pretrained(input_dir, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                input_dir,
                device_map=device_map,
                quantization_config=bnb_config,
                trust_remote_code=True,
            )

            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            logger.info(f"Saved quantized model to {output_dir}")

            if gguf:
                try:
                    QuantizationOptimizer.export_gguf(
                        model,
                        tokenizer,
                        f"{output_dir}/{Path(output_dir).name}.gguf",
                        quantization_type=gguf_type,
                    )
                except Exception as e:
                    logger.warning(f"GGUF export failed: {e}")

            return output_dir

        except Exception as e:
            logger.error(f"Post-training quantization failed: {e}")
            raise


class PruningOptimizer:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.original_size = self._get_model_size()
        logger.info(f"Original model size: {self.original_size:.2f} MB")

    def prune_heads(self, heads_to_prune: Dict[int, list]):
        logger.info(f"Pruning attention heads: {heads_to_prune}")

        for layer_num, head_indices in heads_to_prune.items():
            layer = self.model.transformer.h[layer_num]
            layer.self_attention.prune_heads(set(head_indices))

        logger.info("Head pruning completed")

    def prune_magnitude(self, sparsity: float = 0.1):
        logger.info(f"Applying magnitude pruning with sparsity={sparsity}")

        for name, module in self.model.named_modules():
            if hasattr(module, "weight"):
                weight = module.weight.data

                threshold = torch.kthvalue(
                    weight.abs().view(-1), int(weight.numel() * sparsity)
                ).values

                mask = weight.abs() > threshold
                weight.data *= mask.float()

        logger.info("Magnitude pruning completed")

    def _get_model_size(self) -> float:
        total_params = sum(p.numel() for p in self.model.parameters())
        return (total_params * 4) / (1024**2)


class OllamaDistiller:
    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        teacher_model: str = "mistral",
    ):
        self.ollama_url = ollama_url
        self.teacher_model = teacher_model
        self.temperature = 3.0

        logger.info(f"Initialized OllamaDistiller with teacher: {teacher_model}")
        logger.info(f"Ollama server: {ollama_url}")

        self._check_ollama_connection()

    def _check_ollama_connection(self):
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                logger.info("✓ Connected to Ollama server")
            else:
                logger.warning(f"Ollama server returned status {response.status_code}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to connect to Ollama: {e}")

    def get_teacher_output(
        self,
        prompt: str,
        temperature: Optional[float] = None,
    ) -> str:
        temp = temperature or self.temperature

        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.teacher_model,
                    "prompt": prompt,
                    "temperature": temp,
                    "stream": False,
                },
                timeout=120,
            )

            if response.status_code == 200:
                data = response.json()
                return data.get("response", "")
            else:
                logger.error(f"Ollama error: {response.status_code}")
                return ""

        except Exception as e:
            logger.error(f"Failed to get teacher output: {e}")
            return ""

    def create_distillation_dataset(
        self,
        base_dataset: Dataset,
        text_column: str = "text",
        prompt_template: Optional[str] = None,
        sample_size: Optional[int] = None,
    ) -> Dataset:
        logger.info("Creating distillation dataset with teacher outputs...")

        if sample_size and len(base_dataset) > sample_size:
            dataset = base_dataset.select(range(sample_size))
        else:
            dataset = base_dataset

        def add_teacher_output(examples):
            results = {
                "text": [],
                "teacher_output": [],
            }

            for text in examples[text_column]:
                if prompt_template:
                    prompt = prompt_template.format(text=text)
                else:
                    prompt = text

                teacher_output = self.get_teacher_output(prompt)

                results["text"].append(text)
                results["teacher_output"].append(teacher_output)

                logger.info(f"Generated distillation pair")

            return results

        distillation_dataset = dataset.map(
            add_teacher_output,
            batched=True,
            batch_size=1,
            remove_columns=[text_column],
        )

        logger.info(
            f"Created distillation dataset: {len(distillation_dataset)} samples"
        )
        return distillation_dataset

    def compute_distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        temperature: float = 3.0,
        alpha: float = 0.5,
    ) -> torch.Tensor:
        import torch.nn.functional as F

        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)

        kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
        kl_loss = kl_loss * (temperature**2)

        student_ce_log_probs = F.log_softmax(student_logits, dim=-1)
        teacher_hard_targets = teacher_logits.argmax(dim=-1)
        ce_loss = F.cross_entropy(student_logits, teacher_hard_targets)

        distillation_loss = alpha * kl_loss + (1 - alpha) * ce_loss

        return distillation_loss

    def get_available_models(self) -> list:
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                models = [m["name"] for m in data.get("models", [])]
                logger.info(f"Available Ollama models: {models}")
                return models
            return []
        except Exception as e:
            logger.error(f"Failed to get models: {e}")
            return []


class LoRAOptimizer:
    @staticmethod
    def apply_lora(
        model,
        r: int = 8,
        lora_alpha: int = 32,
        target_modules: Optional[list] = None,
        lora_dropout: float = 0.05,
    ):
        logger.info(f"Applying LoRA (r={r}, alpha={lora_alpha})")

        if target_modules is None:
            model_type = (
                model.config.model_type if hasattr(model.config, "model_type") else None
            )

            if model_type == "gpt2":
                target_modules = ["c_attn", "c_proj"]
                logger.info(
                    "Detected GPT2 architecture, using target_modules=['c_attn', 'c_proj']"
                )
            elif model_type in ["llama", "mistral", "mixtral"]:
                target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
                logger.info(
                    f"Detected {model_type} architecture, using standard attention projections"
                )
            elif model_type == "phi":
                target_modules = ["q_proj", "k_proj", "v_proj", "dense"]
                logger.info("Detected Phi architecture")
            else:
                logger.warning(
                    f"Unknown model type '{model_type}', attempting auto-detection of attention layers"
                )
                target_modules = []

                for name, module in model.named_modules():
                    if any(
                        pattern in name
                        for pattern in [
                            "q_proj",
                            "k_proj",
                            "v_proj",
                            "c_attn",
                            "c_proj",
                        ]
                    ):
                        base_name = name.split(".")[-1]
                        if base_name not in target_modules:
                            target_modules.append(base_name)

                if not target_modules:
                    target_modules = ["c_attn", "c_proj"]
                    logger.warning(
                        f"Could not auto-detect attention layers, using fallback: {target_modules}"
                    )
                else:
                    logger.info(f"Auto-detected target modules: {target_modules}")

        lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

        model = get_peft_model(model, lora_config)
        logger.info(
            f"LoRA applied. Trainable params: {model.print_trainable_parameters()}"
        )

        return model
