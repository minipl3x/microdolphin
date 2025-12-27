import os
from pathlib import Path
from typing import Optional, Dict, Any, List
import logging
import numpy as np

try:
    import tensorflow as tf

    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    tf = None

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TFAutoModelForCausalLM,
    AutoConfig,
    GPT2Config,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset
import torch

from optimizers import LoRAOptimizer

logger = logging.getLogger(__name__)


class LLMTrainer:
    def __init__(
        self,
        model_name: str,
        output_dir: str = "./output/model",
        device: str = "auto",
        use_torch: bool = True,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        from_scratch: bool = True,
        base_tokenizer: str = "gpt2",
        model_config: Optional[Dict[str, Any]] = None,
    ):
        self.model_name = model_name
        self.output_dir = output_dir
        self.device = (
            device
            if device != "auto"
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_torch = use_torch
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit
        self.from_scratch = from_scratch
        self.base_tokenizer = base_tokenizer
        self.model_config = model_config or {}

        os.makedirs(output_dir, exist_ok=True)

        self.tokenizer = None
        self.model = None
        self.trainer = None

        logger.info(f"Initializing LLMTrainer with model: {model_name}")
        logger.info(f"Device: {self.device}, Use PyTorch: {use_torch}")
        logger.info(f"Training from scratch: {from_scratch}")

        self._load_model()

    def _load_model(self):
        try:
            if self.from_scratch:
                logger.info("Initializing model from scratch with random weights")
                self._init_from_scratch()
            else:
                logger.info("Loading pretrained model from HuggingFace")
                self._load_pretrained()

            logger.info(f"Model initialized: {self.model_name}")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _init_from_scratch(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_tokenizer,
            trust_remote_code=True,
            padding_side="left",
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info(f"Loaded tokenizer from {self.base_tokenizer}")

        default_n_positions = getattr(self.tokenizer, "model_max_length", 1024)
        if default_n_positions > 4096:
            logger.warning(
                f"Tokenizer max length {default_n_positions} is very large, capping to 2048 for memory efficiency"
            )
            default_n_positions = 2048

        default_config = {
            "vocab_size": len(self.tokenizer),
            "n_positions": default_n_positions,
            "n_embd": 768,
            "n_layer": 12,
            "n_head": 12,
            "activation_function": "gelu_new",
            "resid_pdrop": 0.1,
            "embd_pdrop": 0.1,
            "attn_pdrop": 0.1,
            "layer_norm_epsilon": 1e-5,
            "initializer_range": 0.02,
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        default_config.update(self.model_config)

        logger.info(f"Model config: {default_config}")
        if self.use_torch:
            config = GPT2Config(**default_config)
            self.model = GPT2LMHeadModel(config)

            if self.device == "cuda":
                self.model = self.model.to(torch.float16).cuda()
            else:
                self.model = self.model.to(self.device)

            logger.info(
                f"Initialized GPT2 model with {self.model.num_parameters():,} parameters"
            )
        else:
            raise NotImplementedError(
                "TensorFlow from-scratch training not yet implemented"
            )

    def _load_pretrained(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="left",
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        tokenizer_max_length = getattr(self.tokenizer, "model_max_length", "unknown")
        logger.info(
            f"Loaded tokenizer for {self.model_name} (max_length: {tokenizer_max_length})"
        )

        if self.use_torch:
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16
                if self.device == "cuda"
                else torch.float32,
            }

            if self.load_in_8bit or self.load_in_4bit:
                from transformers import BitsAndBytesConfig

                if self.load_in_4bit:
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )
                else:
                    bnb_config = BitsAndBytesConfig(load_in_8bit=True)

                model_kwargs["quantization_config"] = bnb_config
                model_kwargs["device_map"] = "auto"

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, **model_kwargs
            )

            if hasattr(self.model, "config"):
                model_max_length = getattr(
                    self.model.config, "max_position_embeddings", "unknown"
                )
                logger.info(f"Model max_position_embeddings: {model_max_length}")
        else:
            self.model = TFAutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )

        logger.info(f"Loaded pretrained model: {self.model_name}")

    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        warmup_steps: int = 500,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        save_strategy: str = "epoch",
        logging_steps: int = 10,
        gradient_checkpointing: bool = True,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        bf16: bool = False,
        max_steps: Optional[int] = None,
        max_train_samples: Optional[int] = None,
        dataloader_num_workers: int = 4,
        torch_compile: bool = False,
        post_quantize: bool = False,
        post_quantize_type: str = "4bit",
        export_gguf: bool = False,
        gguf_type: str = "q4_0",
        **kwargs,
    ) -> Dict[str, Any]:
        logger.info("Starting training...")

        try:
            os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        except Exception:
            pass

        if not self.use_torch:
            return self._train_tensorflow(
                train_dataset,
                eval_dataset,
                epochs,
                batch_size,
                learning_rate,
                warmup_steps,
                **kwargs,
            )

        if gradient_checkpointing and hasattr(
            self.model, "gradient_checkpointing_enable"
        ):
            try:
                self.model.gradient_checkpointing_enable()
                logger.info(
                    "Enabled model gradient checkpointing to reduce memory usage"
                )
            except Exception as e:
                logger.warning(f"Failed to enable gradient checkpointing: {e}")

        if use_lora:
            try:
                try:
                    from peft import prepare_model_for_kbit_training

                    if self.load_in_4bit or self.load_in_8bit:
                        prepare_model_for_kbit_training(self.model)
                except Exception:
                    pass

                self.model = LoRAOptimizer.apply_lora(
                    self.model,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                )
                logger.info("LoRA applied to model for memory-efficient fine-tuning")
            except Exception as e:
                logger.warning(f"Failed to apply LoRA: {e}")

        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                logger.info(
                    f"CUDA memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved"
                )
        except Exception as e:
            logger.warning(f"Failed to clear CUDA cache: {e}")

        if max_train_samples is not None:
            try:
                ds = (
                    train_dataset["train"]
                    if isinstance(train_dataset, dict)
                    else train_dataset
                )
                if hasattr(ds, "__len__") and len(ds) > max_train_samples:
                    logger.info(
                        f"Selecting first {max_train_samples} samples from training dataset to speed up run"
                    )
                    if isinstance(train_dataset, dict):
                        train_dataset["train"] = ds.select(range(max_train_samples))
                    else:
                        train_dataset = ds.select(range(max_train_samples))
            except Exception as e:
                logger.warning(f"Could not limit dataset samples: {e}")

        if torch_compile:
            if gradient_checkpointing or use_lora:
                logger.warning(
                    "Skipping torch.compile because gradient_checkpointing or LoRA is enabled (may be incompatible with CUDA graphs)."
                )
            else:
                try:
                    if hasattr(torch, "compile"):
                        try:
                            self.model = torch.compile(
                                self.model, mode="reduce-overhead"
                            )
                        except TypeError:
                            self.model = torch.compile(self.model)
                        logger.info(
                            "Compiled model with torch.compile to reduce overhead"
                        )
                except Exception as e:
                    logger.warning(f"torch.compile failed: {e}")

        use_fp16 = self.device == "cuda" and not bf16
        use_bf16 = bf16 and self.device == "cuda"
        try:
            if use_bf16 and hasattr(torch.cuda, "is_bf16_supported"):
                if not torch.cuda.is_bf16_supported():
                    logger.warning("bf16 not supported on this GPU; disabling bf16")
                    use_bf16 = False
        except Exception:
            use_bf16 = False

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size if eval_dataset else 1,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_grad_norm=max_grad_norm,
            save_strategy=save_strategy,
            logging_steps=logging_steps,
            save_total_limit=2,
            fp16=use_fp16,
            bf16=use_bf16,
            gradient_checkpointing=gradient_checkpointing,
            dataloader_num_workers=dataloader_num_workers,
            max_steps=max_steps if max_steps is not None else -1,
            remove_unused_columns=False,
            report_to="none",
            **kwargs,
        )

        import gc
        import psutil
        import os
        from transformers import TrainerCallback

        class MemoryMonitoringCallback(TrainerCallback):
            def __init__(self):
                self.max_memory_seen = 0

            def on_step_end(self, args, state, control, **kwargs):
                try:
                    if torch.cuda.is_available():
                        allocated = torch.cuda.memory_allocated() / 1024**3
                        reserved = torch.cuda.memory_reserved() / 1024**3

                        if allocated > self.max_memory_seen:
                            self.max_memory_seen = allocated

                        if state.global_step % 50 == 0:
                            logger.info(
                                f"Step {state.global_step}: GPU memory - allocated: {allocated:.2f}GB, reserved: {reserved:.2f}GB"
                            )

                        if allocated > 8.0:
                            logger.warning(
                                f"High CUDA memory usage detected ({allocated:.2f}GB). Running cleanup..."
                            )
                            gc.collect()
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()

                            allocated_after = torch.cuda.memory_allocated() / 1024**3
                            logger.info(
                                f"After cleanup: {allocated_after:.2f}GB allocated"
                            )

                            if allocated_after > 10.0:
                                logger.error(
                                    f"CRITICAL: Memory still high after cleanup ({allocated_after:.2f}GB). Training may fail!"
                                )

                except Exception as e:
                    logger.debug(f"Memory monitoring error: {e}")

        memory_callback = MemoryMonitoringCallback()

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer
            if self.tokenizer is not None
            else AutoTokenizer.from_pretrained(self.model_name),
            mlm=False,
        )

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            callbacks=[memory_callback],
        )

        try:
            results = self.trainer.train()
        except torch.OutOfMemoryError as oom:
            logger.error(
                "CUDA OOM during training. Consider enabling QLoRA (--qlora), "
                "reducing batch size, or lowering sequence length (env MICRODOLPHIN_MAX_LENGTH=256)."
            )
            try:
                import gc

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except Exception:
                pass
            raise
        logger.info(f"Training completed. Results: {results}")

        self.save_model()

        try:
            if post_quantize:
                from .optimizers import QuantizationOptimizer

                quant_out = QuantizationOptimizer.post_training_quantize(
                    input_dir=self.output_dir,
                    quantization_type=post_quantize_type,
                    gguf=export_gguf,
                    gguf_type=gguf_type,
                )
                logger.info(f"Post-training quantization output: {quant_out}")
        except Exception as e:
            logger.warning(f"Post-training quantization failed: {e}")

        try:
            return results.to_dict()
        except Exception:
            try:
                return results.__dict__
            except Exception:
                return {"train_output": str(results)}

    def _train_tensorflow(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset],
        epochs: int,
        batch_size: int,
        learning_rate: float,
        warmup_steps: int,
        **kwargs,
    ) -> Dict[str, Any]:
        if not HAS_TENSORFLOW:
            raise ImportError(
                "TensorFlow is not installed. Install it with: pip install tensorflow"
            )

        logger.info("Training with TensorFlow backend")

        tf_train_dataset = train_dataset.to_tf_dataset(
            columns=["input_ids", "attention_mask"],
            shuffle=True,
            batch_size=batch_size,
            collate_fn=DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer, mlm=False
            ),
        )

        optimizer = tf.python.keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(optimizer=optimizer, loss=self.model.hf_compute_loss)

        history = self.model.fit(
            tf_train_dataset,
            epochs=epochs,
            validation_data=eval_dataset.to_tf_dataset(
                columns=["input_ids", "attention_mask"],
                batch_size=batch_size,
            )
            if eval_dataset
            else None,
        )

        logger.info("TensorFlow training completed")
        return {"history": history.history if history else {}}

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        num_return_sequences: int = 1,
        **kwargs,
    ):
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs,
            )

        decoded = [self.tokenizer.decode(o, skip_special_tokens=True) for o in outputs]
        if num_return_sequences == 1:
            return decoded[0]
        return decoded

    def score_completion(self, prompt: str, completion: str) -> float:
        prompt_ids = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0].tolist()
        comp_ids = self.tokenizer(
            completion, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0].tolist()

        if not comp_ids:
            return float("-inf")

        input_ids = torch.tensor([prompt_ids + comp_ids], device=self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits

        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]

        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)

        prompt_len = len(prompt_ids)
        seq_len = input_ids.size(1)

        total_logprob = 0.0
        for t in range(prompt_len, seq_len):
            label_idx = shift_labels[0, t - 1].item()
            token_logprob = log_probs[0, t - 1, label_idx].item()
            total_logprob += token_logprob

        return float(total_logprob)

    def save_model(self, save_dir: Optional[str] = None):
        save_path = save_dir or self.output_dir
        os.makedirs(save_path, exist_ok=True)

        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)

        try:
            from peft import PeftModel

            if isinstance(self.model, PeftModel):
                adapter_config_path = Path(save_path) / "adapter_config.json"
                if adapter_config_path.exists():
                    import json

                    with open(adapter_config_path, "r") as f:
                        adapter_config = json.load(f)

                    if adapter_config.get("base_model_name_or_path") is None:
                        adapter_config["base_model_name_or_path"] = self.model_name

                        with open(adapter_config_path, "w") as f:
                            json.dump(adapter_config, f, indent=2)

                        logger.info(
                            f"Updated adapter config with base model: {self.model_name}"
                        )
        except ImportError:
            pass

        logger.info(f"Model saved to {save_path}")

    def get_model_summary(
        self, batch_size: int = 1, seq_len: Optional[int] = None
    ) -> str:
        try:
            from torchinfo import summary
        except ImportError:
            logger.warning("torchinfo not installed, cannot generate model summary")
            return "torchinfo not available"

        if self.model is None:
            return "No model loaded"

        if seq_len is None:
            if hasattr(self.model, "config") and hasattr(
                self.model.config, "max_position_embeddings"
            ):
                seq_len = self.model.config.max_position_embeddings
            else:
                seq_len = 512

        input_size = (batch_size, seq_len)

        try:
            dummy_input = torch.randint(0, self.tokenizer.vocab_size, input_size)
            if self.device != "cpu":
                dummy_input = dummy_input.to(self.device)

            model_summary = summary(
                self.model,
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

            return str(model_summary)

        except Exception as e:
            logger.warning(f"Could not generate model summary: {e}")
            return f"Error generating summary: {e}"

    def load_model(self, load_dir: str):
        self.tokenizer = AutoTokenizer.from_pretrained(load_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            load_dir,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device,
        )
        logger.info(f"Model loaded from {load_dir}")
