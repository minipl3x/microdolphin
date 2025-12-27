(defconf ^profile:dev
  {:device :cuda
   :epochs 2
   :batch-size 2
   :learning-rate "2e-5"
   :lora true
   :quantize :4bit
   :gradient-checkpointing true
   :torch-compile true
   :dataloader-workers 0})

(defmodel :microdolphin-4m
  {:from-scratch false
   :base-tokenizer "gpt2"
   :base-model "distilbert/distilgpt2"

   :training
   {:batch-size 1
    :gradient-checkpointing true
    :bf16 false
    :max-steps 5000
    :max-train-samples 5000
    :dataloader-workers 0
    :torch-compile false
    :gradient-accumulation-steps 4
    :use-lora true
    :post-quantize false
    :post-quantize-type "4bit"
    :export-gguf true
    :gguf-type "q4_0"
    :lora-r 16
    :lora-alpha 32
    :quantize "4bit"
    :qlora true}

   :ensemble :micromixture

   :architecture
   {:vocab-size 50257
    :n-positions 512
    :n-embd 96
    :n-layer 3
    :n-head 6
    :intermediate-size 384
    :activation-function "gelu_new"
    :resid-pdrop 0.1
    :embd-pdrop 0.1
    :attn-pdrop 0.1}

   :data
   {:path "data/dolphin/"
    :columns
    {:instruction "instruction"
     :question "input"
     :response "output"}}

   :evol-instruct
   {:enabled true
    :input-file "evol.jsonl"
    :provider "ollama"
    :ollama {:url "http://localhost:11434" :model "dolphin3:8b"}
    :strategies [:complexify :deepen]
    :sample-size nil
    :use-cot true
    :cot-sample-size nil
    :output-format "jsonl"
    :output-dir "data/evolved/"}

   :auto-evol-instruct
   {:enabled true
    :capability "general"
    :evol-model "dolphin3:8b"
    :optimizer-model "dolphin3:8b"
    :mini-batch-size 10
    :dev-set-size 50
    :max-optimization-steps 10
    :num-optimizations 5
    :evolution-rounds 1}})

(defmodel :microdolphin-8m
  {:from-scratch false
   :base-tokenizer "gpt2"
   :base-model "distilbert/distilgpt2"

   :training
   {:batch-size 1
    :gradient-checkpointing true
    :bf16 true
    :max-steps 10000
    :max-train-samples 10000
    :dataloader-workers 8
    :torch-compile true
    :gradient-accumulation-steps 8
    :use-lora true
    :post-quantize true
    :post-quantize-type "4bit"
    :export-gguf false
    :lora-r 16
    :lora-alpha 32
    :quantize "4bit"
    :qlora true}

   :ensemble :micromixture

   :architecture
   {:vocab-size 50257
    :n-positions 512
    :n-embd 128
    :n-layer 5
    :n-head 8
    :intermediate-size 512
    :activation-function "gelu_new"
    :resid-pdrop 0.1
    :embd-pdrop 0.1
    :attn-pdrop 0.1}

   :data
   {:path "data/dolphin/"
    :columns
    {:instruction "instruction"
     :question "input"
     :response "output"}}

   :evol-instruct
   {:enabled true
    :provider "ollama"
    :ollama {:url "http://localhost:11434" :model "dolphin3:8b"}
    :strategies [:complexify :deepen]
    :sample-size 5000
    :use-cot true
    :cot-paths ["cot/output/cot_generated/"]
    :cot-sample-size nil
    :output-format "jsonl"
    :output-dir "data/evolved/"}

   :auto-evol-instruct
   {:enabled true
    :capability "general"
    :evol-model "dolphin3:8b"
    :optimizer-model "dolphin3:8b"
    :mini-batch-size 10
    :dev-set-size 50
    :max-optimization-steps 10
    :num-optimizations 5
    :evolution-rounds 1}})

(defmodel :microdolphin-180m
  {:from-scratch false
   :base-tokenizer "gpt2"
   :base-model "distilbert/distilgpt2"

   :training
   {:batch-size 2
    :gradient-checkpointing true
    :bf16 true
    :max-steps 10000
    :max-train-samples 10000
    :dataloader-workers 8
    :torch-compile true
    :gradient-accumulation-steps 4
    :use-lora true
    :post-quantize true
    :post-quantize-type "4bit"
    :export-gguf true
    :gguf-type "q4_0"
    :lora-r 16
    :lora-alpha 32
    :quantize "4bit"
    :qlora true}

   :base-model-ensemble :micromixture

   :architecture
   {:vocab-size 50257
    :n-positions 1024
    :n-embd 896
    :n-layer 11
    :n-head 14
    :intermediate-size 3584
    :activation-function "gelu_new"
    :resid-pdrop 0.1
    :embd-pdrop 0.1
    :attn-pdrop 0.1}

   :data
   {:path "data/dolphin/"
    :columns
    {:instruction "instruction"
     :question "input"
     :response "output"}}

   :ensemble-data [{:ensemble :micromixture :weight 0.3}]

   :evol-instruct
   {:enabled true
    :provider "ollama"
    :ollama {:url "http://localhost:11434" :model "dolphin3:8b"}
    :strategies [:complexify :deepen :decompose]
    :sample-size 10000
    :use-cot true
    :cot-sample-size nil
    :output-format "jsonl"
    :output-dir "data/evolved/"}

   :auto-evol-instruct
   {:enabled false
    :capability "general"
    :evol-model "dolphin3:8b"
    :optimizer-model "dolphin3:8b"
    :mini-batch-size 10
    :dev-set-size 50
    :max-optimization-steps 10
    :num-optimizations 5
    :evolution-rounds 1}})

(defmodel :microdolphin-2b
  {:from-scratch false
   :base-tokenizer "gpt2"
   :base-model "distilbert/distilgpt2"

   :training
   {:batch-size 1
    :gradient-checkpointing true
    :bf16 true
    :max-steps 10000
    :max-train-samples 10000
    :dataloader-workers 8
    :torch-compile true
    :gradient-accumulation-steps 8
    :use-lora true
    :post-quantize true
    :post-quantize-type "4bit"
    :export-gguf false
    :lora-r 16
    :lora-alpha 32
    :quantize "4bit"
    :qlora true}

   :architecture
   {:vocab-size 50257
    :n-positions 1024
    :n-embd 2560
    :n-layer 19
    :n-head 20
    :intermediate-size 10240
    :activation-function "gelu_new"
    :resid-pdrop 0.1
    :embd-pdrop 0.1
    :attn-pdrop 0.1}

   :data
   {:path "data/dolphin/"
    :columns
    {:instruction "instruction"
     :question "input"
     :response "output"}}

   :cot-data
   [{:path "cot/output/cot_generated/" :type "cot" :weight 0.3}]

   :evol-instruct
   {:enabled true
    :provider "ollama"
    :ollama {:url "http://localhost:11434" :model "dolphin3:8b"}
    :strategies [:complexify :deepen :decompose]
    :sample-size 10000
    :use-cot true
    :cot-sample-size nil
    :output-format "jsonl"
    :output-dir "data/evolved/"}

   :auto-evol-instruct
   {:enabled false
    :capability "general"
    :evol-model "dolphin3:8b"
    :optimizer-model "dolphin3:8b"
    :mini-batch-size 10
    :dev-set-size 50
    :max-optimization-steps 10
    :num-optimizations 5
    :evolution-rounds 1}})

(defmodel :microdolphin-coder4b
  {:from-scratch false
   :base-tokenizer "gpt2"
   :base-model "sillykiwi/Gemma3-4B-CodeCenturion"
   
   :training
   {:batch-size 1
    :gradient-checkpointing true
    :bf16 true
    :max-steps 10000
    :max-train-samples 10000
    :dataloader-workers 8
    :torch-compile true
    :gradient-accumulation-steps 8
    :use-lora true
    :post-quantize true
    :post-quantize-type "4bit"
    :export-gguf false
    :lora-r 16
    :lora-alpha 32
    :quantize "4bit"
    :qlora true}
   
   :architecture
   {:vocab-size 50257
    :n-positions 1024
    :n-embd 2944
    :n-layer 27
    :n-head 23
    :intermediate-size 11776
    :activation-function "gelu_new"
    :resid-pdrop 0.1
    :embd-pdrop 0.1
    :attn-pdrop 0.1}
   
   :data {:path "data/dolphincoder/"}
   :cot-data [{:path "cot/output/cot_generated/" :type "cot" :weight 0.4}]
   :distill {:model "deepseek-coder:1.3b"}
   
   :data-columns
   {:instruction "system_prompt"
    :question "question"
    :response "response"}
   
   :evol-instruct
   {:enabled true
    :provider "ollama"
    :ollama {:url "http://localhost:11434" :model "deepseek-coder:1.3b"}
    :strategies [:complexify :constrain :decompose]
    :sample-size 10000
    :use-cot true
    :cot-sample-size nil
    :output-format "jsonl"
    :output-dir "data/evolved/"}
   
   :auto-evol-instruct
   {:enabled false
    :capability "code"
    :evol-model "deepseek-coder:1.3b"
    :optimizer-model "dolphin3:8b"
    :mini-batch-size 10
    :dev-set-size 50
    :max-optimization-steps 10
    :num-optimizations 5
    :evolution-rounds 1}})

(defmodel :microdolphin-reasoning4b
  {:reasoning "chain-4b.yaml"
   :from-scratch false
   :base-tokenizer "gpt2"
   :base-model "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

   :training
   {:batch-size 1
    :gradient-checkpointing true
    :bf16 true
    :max-steps 10000
    :max-train-samples 10000
    :dataloader-workers 8
    :torch-compile true
    :gradient-accumulation-steps 8
    :use-lora true
    :post-quantize true
    :post-quantize-type "4bit"
    :export-gguf false
    :lora-r 16
    :lora-alpha 32
    :quantize "4bit"
    :qlora true}

   :architecture
   {:vocab-size 50257
    :n-positions 1024
    :n-embd 2560
    :n-layer 30
    :n-head 20
    :intermediate-size 10240
    :activation-function "gelu_new"
    :resid-pdrop 0.1
    :embd-pdrop 0.1
    :attn-pdrop 0.1}

   :data {:path "data/dolphin"}
   :cot-data
   [{:path "cot/output/cot_generated/" :type "cot" :weight 0.3}
    {:path "cot/output/dolphin-r1" :type "jsonl" :weight 0.4}]
   :data-columns
   {:instruction "instruction"
    :question "input"
    :response "output"}

   :evol-instruct
   {:enabled true
    :provider "ollama"
    :ollama {:url "http://localhost:11434" :model "dolphin3:8b"}
    :strategies [:deepen :decompose :complexify]
    :sample-size 10000
    :use-cot true
    :cot-sample-size nil
    :output-format "jsonl"
    :output-dir "data/evolved/"}

   :auto-evol-instruct
   {:enabled false
    :capability "reasoning"
    :evol-model "dolphin3:8b"
    :optimizer-model "dolphin3:8b"
    :mini-batch-size 10
    :dev-set-size 50
    :max-optimization-steps 10
    :num-optimizations 5
    :evolution-rounds 1}})

(defmodel :microdolphin-8b
  {:from-scratch false
   :base-tokenizer "gpt2"
   :base-model "distilbert/distilgpt2"
   
   :training
   {:batch-size 1
    :gradient-checkpointing true
    :bf16 true
    :max-steps 10000
    :max-train-samples 10000
    :dataloader-workers 8
    :torch-compile true
    :gradient-accumulation-steps 16
    :use-lora true
    :post-quantize true
    :post-quantize-type "4bit"
    :export-gguf true
    :gguf-type "q4_0"
    :lora-r 32
    :lora-alpha 64
    :quantize "4bit"
    :qlora true}
   
   :base-model-ensemble :micromixture
   :ensemble-data [
    {:ensemble :micromixture :weight 0.4}
    {:ensemble :micromixture-coder :weight 0.3}]
   
   :architecture
   {:vocab-size 50257
    :n-positions 2048
    :n-embd 4352
    :n-layer 28
    :n-head 34
    :intermediate-size 17408
    :activation-function "gelu_new"
    :resid-pdrop 0.1
    :embd-pdrop 0.1
    :attn-pdrop 0.1}
   
   :data
   {:path "data/dolphin/"
    :columns
    {:instruction "instruction"
     :question "input"
     :response "output"}}
   
   :cot-data [
    {:path "cot/output/cot_generated/" :type "cot" :weight 0.3}
    {:path "cot/output/local_generated/" :type "cot" :weight 0.2}]
   
   :evol-instruct
   {:enabled true
    :provider "ollama"
    :ollama {:url "http://localhost:11434" :model "dolphin3:8b"}
    :strategies [:complexify :deepen :decompose :constrain]
    :sample-size 20000
    :use-cot true
    :cot-sample-size nil
    :output-format "jsonl"
    :output-dir "data/evolved/"}
   
   :auto-evol-instruct
   {:enabled false
    :capability "general"
    :evol-model "dolphin3:8b"
    :optimizer-model "dolphin3:8b"
    :mini-batch-size 10
    :dev-set-size 50
    :max-optimization-steps 10
    :num-optimizations 5
    :evolution-rounds 2}})

(defensemble :micromixture
  {:data
   [{:path "data/dolphin/" :type "parquet"
     :selectors {:system "instruction" :human "input" :assistant "output"}}
    {:path "data/dolphinshock/" :type "parquet"
     :selectors {:system "instruction" :human "input" :assistant "output"}}
    {:path "cot/output/cot_generated/" :type "cot"}]

   :training
   {:qlora true
    :use-lora true
    :lora-r 16
    :lora-alpha 32
    :quantize "4bit"
    :batch-size 1
    :epochs 3
    :max-steps 10000
    :learning-rate "2e-5"
    :gradient-checkpointing true
    :bf16 true
    :max-train-samples 10000
    :dataloader-workers 8
    :torch-compile true
    :gradient-accumulation-steps 8
    :post-quantize true
    :post-quantize-type "4bit"
    :export-gguf false}

   :optimization
   {:method "refine"
    :generate-from-web false
    :generate-from-topics []
    :split-parquet true
    :shard-size 10000}

   :members
   [{:model "HuggingFaceTB/SmolLM-1.7B" :weight 1.0}
    {:model "dphn/dolphin-2.9.4-gemma2-2b" :weight 0.5}]})

(defensemble :micromixture-coder
  {:data
   [{:path "data/dolphincoder/" :type "jsonl"
     :selectors {:system "system_prompt" :human "question" :assistant "response"}}]
   
   :training
   {:qlora true
    :use-lora true
    :lora-r 16
    :lora-alpha 32
    :quantize "4bit"
    :batch-size 1
    :epochs 3
    :max-steps 10000
    :learning-rate "2e-5"
    :gradient-checkpointing true
    :bf16 true
    :max-train-samples 10000
    :dataloader-workers 8
    :torch-compile true
    :gradient-accumulation-steps 8
    :post-quantize true
    :post-quantize-type "4bit"
    :export-gguf false}
   
   :optimization
   {:method "augment"
    :generate-from-web true
    :generate-from-topics ["programming" "algorithms" "data structures"]
    :split-parquet true
    :shard-size 10000}
   
   :members
   [{:model "sillykiwi/Gemma3-4B-CodeCenturion" :weight 1.0}
    {:model "deepseek-ai/deepseek-coder-1.3b-instruct" :weight 0.7}
    {:model "Qwen/Qwen2.5-Coder-1.5B" :weight 0.5}]})

(defensemble :micromixture-reasoning
  {:data
   [{:path "data/dolphin" :type "jsonl"}
    {:path "cot/output/cot_generated/" :type "cot"}]
   
   :training
   {:qlora true
    :use-lora true
    :lora-r 16
    :lora-alpha 32
    :quantize "4bit"
    :batch-size 1
    :epochs 3
    :max-steps 10000
    :learning-rate "2e-5"
    :gradient-checkpointing true
    :bf16 true
    :max-train-samples 10000
    :dataloader-workers 8
    :torch-compile true
    :gradient-accumulation-steps 8
    :post-quantize true
    :post-quantize-type "4bit"
    :export-gguf false}
   
   :optimization
   {:method "distill"
    :generate-from-web true
    :generate-from-topics ["mathematics" "logic" "reasoning" "science"]
    :split-parquet true
    :shard-size 10000}
   
   :members
   [{:model "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" :weight 1.0}
    {:model "microsoft/Phi-4-mini-reasoning" :weight 0.8}
    {:model "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" :weight 0.6}]})

(.cot ai {:topics "mathematics,programming,science,ai_ml,general"})
(.cot wikipedia {})
(.cot github {})

(.cot local {:model "output/microdolphin-4m" :dataset "data/dolphin/" :num-samples 100})

(.crunch ensemble :micromixture {:gguf true})
(.crunch ensemble :micromixture-coder {})
(.crunch ensemble :micromixture-reasoning {})

(.crunch model :microdolphin-4m {:gguf true})
(.crunch model :microdolphin-8m {})
(.crunch model :microdolphin-180m {:use-ensemble-data true})
(.crunch model :microdolphin-2b {})
(.crunch model :microdolphin-coder4b {})
(.crunch model :microdolphin-reasoning4b {})
(.crunch model :microdolphin-8b {:use-ensemble-data true})


(.crunch distillation :microdolphin-4m {
    :teacher "dolphin3:8b" :provider "ollama"})
(.crunch distillation :microdolphin-8m {
    :teacher "dolphin3:8b" :provider "ollama"})
(.crunch distillation :microdolphin-2b {
    :teacher "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" :provider "huggingface"})
(.crunch distillation :microdolphin-reasoning4b {
    :teacher "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" :provider "huggingface"})
(.crunch distillation :microdolphin-coder4b {
    :teacher "deepseek-ai/deepseek-coder-1.3b-instruct" :provider "huggingface"})