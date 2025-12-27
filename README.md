# miniplex/microdolphin

Miniplex's Microdolphin series are primarily closed-source models intended to be disastrously tiny and effective at certain small tasks such as keyword generation on embedded devices, with larger models optimized for complex tasks. This repository provides the framework used to fine-tune, distill, and deploy these models, along with small open-source models, like our flagship Microdolphin-4M.   
The Microdolphin frameworks use combined techniques of LoRA fine-tuning, model distillation, quantization, and QLoRA to achieve high performance in a small, single package, compiling to GGUF format using a base model, the fine-tuned weights, and the quantization method, applying LoRA adapters when specified.   
Microdolphin permits training and deployment on consumer hardware, including CPUs and GPUs with limited VRAM, and models, ensembles and tasks can be configured in one Lisp-like configuration file.

```
Hellings S. (2025). The Smallest of the Small: Combined LLM Fine-Tuning, Distillation, Quantization and QLoRA Techniques (version 0.1.0). URL: https://github.com/minipl3x/microdolphin
```

arXiv publication is totally in progress.