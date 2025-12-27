import logging
import requests
import json
from typing import List, Dict, Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class EvolInstructEvolver:
    def __init__(
        self,
        provider: str = "ollama",
        model: str = "dolphin3:8b",
        ollama_url: str = "http://localhost:11434",
        hf_api_token: Optional[str] = None,
        hf_model: str = "mistralai/Mistral-7B-Instruct-v0.2",
        temperature: float = 0.7,
        max_tokens: int = 512,
    ):
        self.provider = provider
        self.model = model
        self.ollama_url = ollama_url
        self.hf_api_token = hf_api_token
        self.hf_model = hf_model
        self.temperature = temperature
        self.max_tokens = max_tokens

        logger.info(
            f"Initialized EvolInstructEvolver with provider={provider}, model={model}"
        )

    def evolve_instruction(
        self,
        instruction: str,
        strategy: str = "complexify",
        input_text: Optional[str] = None,
        output_text: Optional[str] = None,
    ) -> Optional[str]:
        if strategy == "complexify":
            prompt = self._prompt_complexify(instruction, input_text, output_text)
        elif strategy == "simplify":
            prompt = self._prompt_simplify(instruction, input_text, output_text)
        elif strategy == "deepen":
            prompt = self._prompt_deepen(instruction, input_text, output_text)
        elif strategy == "decompose":
            prompt = self._prompt_decompose(instruction, input_text, output_text)
        elif strategy == "constrain":
            prompt = self._prompt_constrain(instruction, input_text, output_text)
        else:
            logger.warning(f"Unknown strategy: {strategy}, defaulting to complexify")
            prompt = self._prompt_complexify(instruction, input_text, output_text)

        try:
            if self.provider == "ollama":
                evolved = self._generate_ollama(prompt)
            elif self.provider == "huggingface":
                evolved = self._generate_huggingface(prompt)
            else:
                logger.error(f"Unknown provider: {self.provider}")
                return None

            if evolved:
                logger.debug(f"Evolved instruction ({strategy}): {evolved[:100]}...")
                return evolved
            else:
                logger.warning(f"Failed to evolve instruction: {instruction[:50]}...")
                return None
        except Exception as e:
            logger.error(f"Error during instruction evolution: {e}")
            return None

    def _generate_ollama(self, prompt: str) -> Optional[str]:
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                    "stream": False,
                },
                timeout=60,
            )

            if response.status_code == 200:
                result = response.json()
                text = result.get("response", "").strip()
                return text if text else None
            else:
                logger.error(f"Ollama API error: {response.status_code}")
                return None
        except Exception as e:
            logger.error(f"Ollama request failed: {e}")
            return None

    def _generate_huggingface(self, prompt: str) -> Optional[str]:
        try:
            import requests

            headers = {"Authorization": f"Bearer {self.hf_api_token}"}
            payload = {
                "inputs": prompt,
                "parameters": {
                    "temperature": self.temperature,
                    "max_new_tokens": self.max_tokens,
                    "do_sample": True,
                },
            }

            response = requests.post(
                f"https://api-inference.huggingface.co/models/{self.hf_model}",
                headers=headers,
                json=payload,
                timeout=60,
            )

            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    text = result[0].get("generated_text", "").strip()
                    if text.startswith(prompt):
                        text = text[len(prompt) :].strip()
                    return text if text else None
            else:
                logger.error(f"HuggingFace API error: {response.status_code}")
                return None
        except Exception as e:
            logger.error(f"HuggingFace request failed: {e}")
            return None

    def generate_instruction_from_cot(
        self, cot_text: str, style: Optional[str] = None
    ) -> Optional[str]:
        prompt = f"""You are an expert instruction writer. Given the following chain-of-thought reasoning and final answer, write a concise instruction that, when given to an assistant, would cause it to produce the reasoning and answer shown.

CoT example:
{cot_text}

Requirements:
- Produce a single, clear instruction.
- Keep it concise (one or two sentences) and actionable.
- If applicable, include input/output format and any constraints.

Provide ONLY the instruction, nothing else."""

        try:
            if self.provider == "ollama":
                return self._generate_ollama(prompt)
            elif self.provider == "huggingface":
                return self._generate_huggingface(prompt)
            else:
                logger.error(f"Unknown provider: {self.provider}")
                return None
        except Exception as e:
            logger.error(f"Failed to generate instruction from CoT: {e}")
            return None

    def _prompt_complexify(
        self, instruction: str, input_text: Optional[str], output_text: Optional[str]
    ) -> str:
        prompt = f"""You are an expert instruction writer. Make the following instruction more complex, detailed, and challenging while keeping it clear and achievable.

Original instruction:
{instruction}

Requirements for the evolved instruction:
1. Add specific constraints or requirements
2. Request more detailed analysis or reasoning
3. Increase the scope or depth of the task
4. Make it more technical or domain-specific
5. Add edge cases or special considerations

Provide ONLY the evolved instruction, nothing else."""

        if input_text or output_text:
            prompt += f"\n\nExample context:"
            if input_text:
                prompt += f"\nInput: {input_text}"
            if output_text:
                prompt += f"\nDesired output: {output_text}"

        return prompt

    def _prompt_simplify(
        self, instruction: str, input_text: Optional[str], output_text: Optional[str]
    ) -> str:
        prompt = f"""You are an expert instruction writer. Simplify and clarify the following instruction to make it more accessible.

Original instruction:
{instruction}

Requirements for the evolved instruction:
1. Use simpler language and terminology
2. Break complex ideas into simpler parts
3. Be more direct and clear
4. Remove unnecessary jargon
5. Make it suitable for a broader audience

Provide ONLY the evolved instruction, nothing else."""

        if input_text or output_text:
            prompt += f"\n\nExample context:"
            if input_text:
                prompt += f"\nInput: {input_text}"
            if output_text:
                prompt += f"\nDesired output: {output_text}"

        return prompt

    def _prompt_deepen(
        self, instruction: str, input_text: Optional[str], output_text: Optional[str]
    ) -> str:
        prompt = f"""You are an expert instruction writer. Deepen the reasoning requirements in the following instruction.

Original instruction:
{instruction}

Requirements for the evolved instruction:
1. Request step-by-step reasoning or explanation
2. Ask for justification of answers
3. Request analysis of multiple approaches
4. Demand deeper understanding of concepts
5. Include meta-cognitive elements (explain your thinking)

Provide ONLY the evolved instruction, nothing else."""

        if input_text or output_text:
            prompt += f"\n\nExample context:"
            if input_text:
                prompt += f"\nInput: {input_text}"
            if output_text:
                prompt += f"\nDesired output: {output_text}"

        return prompt

    def _prompt_decompose(
        self, instruction: str, input_text: Optional[str], output_text: Optional[str]
    ) -> str:
        prompt = f"""You are an expert instruction writer. Decompose the following instruction into clear sub-tasks.

Original instruction:
{instruction}

Requirements for the evolved instruction:
1. Identify natural sub-steps or phases
2. Require completion of multiple objectives
3. Create a workflow or sequence
4. Make intermediate outputs explicit
5. Build complexity through composition

Provide ONLY the evolved instruction, nothing else."""

        if input_text or output_text:
            prompt += f"\n\nExample context:"
            if input_text:
                prompt += f"\nInput: {input_text}"
            if output_text:
                prompt += f"\nDesired output: {output_text}"

        return prompt

    def _prompt_constrain(
        self, instruction: str, input_text: Optional[str], output_text: Optional[str]
    ) -> str:
        prompt = f"""You are an expert instruction writer. Add specific constraints to the following instruction.

Original instruction:
{instruction}

Requirements for the evolved instruction:
1. Add word/length limits
2. Require specific format or structure
3. Add style or tone requirements
4. Include resource constraints (time, space)
5. Add quality or accuracy thresholds

Provide ONLY the evolved instruction, nothing else."""

        if input_text or output_text:
            prompt += f"\n\nExample context:"
            if input_text:
                prompt += f"\nInput: {input_text}"
            if output_text:
                prompt += f"\nDesired output: {output_text}"

        return prompt


class EvolInstructProcessor:
    def __init__(self, evolver: EvolInstructEvolver):
        self.evolver = evolver

    def evolve_dataset(
        self,
        examples: List[Dict[str, str]],
        instruction_key: str = "instruction",
        input_key: Optional[str] = "input",
        output_key: Optional[str] = "output",
        strategies: List[str] = None,
        sample_size: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        if strategies is None:
            strategies = ["complexify", "deepen"]

        examples_to_evolve = examples
        if sample_size and len(examples) > sample_size:
            import random

            examples_to_evolve = random.sample(examples, sample_size)

        evolved_examples = []
        total = len(examples_to_evolve)

        for i, example in enumerate(examples_to_evolve):
            instruction = example.get(instruction_key, "")
            input_text = example.get(input_key) if input_key else None
            output_text = example.get(output_key) if output_key else None

            if not instruction:
                continue

            strategy = strategies[i % len(strategies)]

            logger.info(f"Evolving example {i + 1}/{total} with strategy: {strategy}")

            evolved_instruction = self.evolver.evolve_instruction(
                instruction,
                strategy=strategy,
                input_text=input_text,
                output_text=output_text,
            )

            if evolved_instruction:
                evolved_example = example.copy()
                evolved_example[instruction_key] = evolved_instruction
                evolved_examples.append(evolved_example)

        logger.info(f"Successfully evolved {len(evolved_examples)}/{total} examples")

        return examples + evolved_examples

    def generate_instructions_from_cot(
        self,
        cot_examples: List[Dict[str, str]],
        instruction_key: str = "instruction",
        text_key: str = "text",
        overwrite: bool = False,
        sample_size: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        if sample_size and len(cot_examples) > sample_size:
            import random

            examples_to_process = random.sample(cot_examples, sample_size)
        else:
            examples_to_process = cot_examples

        generated = []
        total = len(examples_to_process)

        for i, ex in enumerate(examples_to_process):
            cot_text = ex.get(text_key, "")
            if not cot_text:
                continue

            if instruction_key in ex and ex[instruction_key] and not overwrite:
                continue

            logger.info(f"Generating instruction from CoT example {i + 1}/{total}")

            try:
                instr = self.evolver.generate_instruction_from_cot(cot_text)
                if instr:
                    ex[instruction_key] = instr
                    generated.append(ex)
            except Exception as e:
                logger.error(f"Failed to generate instruction from CoT: {e}")
                continue

        logger.info(
            f"Generated {len(generated)}/{total} instructions from CoT examples"
        )
        return cot_examples

    def save_evolved_dataset(
        self,
        evolved_examples: List[Dict[str, str]],
        output_path: str,
        format: str = "jsonl",
    ) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "jsonl":
            with open(output_path, "w", encoding="utf-8") as f:
                for example in evolved_examples:
                    f.write(json.dumps(example, ensure_ascii=False) + "\n")
        elif format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(evolved_examples, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved {len(evolved_examples)} evolved examples to {output_path}")


class AutoEvolInstructor:
    def __init__(
        self,
        evol_provider: str = "ollama",
        evol_model: str = "dolphin3:8b",
        optimizer_provider: str = "ollama",
        optimizer_model: str = "dolphin3:8b",
        ollama_url: str = "http://localhost:11434",
        hf_api_token: Optional[str] = None,
        hf_model: str = "mistralai/Mistral-7B-Instruct-v0.2",
    ):
        self.evol_evolver = EvolInstructEvolver(
            provider=evol_provider,
            model=evol_model,
            ollama_url=ollama_url,
            hf_api_token=hf_api_token,
            hf_model=hf_model,
            temperature=0.0,
            max_tokens=1024,
        )

        self.optimizer_evolver = EvolInstructEvolver(
            provider=optimizer_provider,
            model=optimizer_model,
            ollama_url=ollama_url,
            hf_api_token=hf_api_token,
            hf_model=hf_model,
            temperature=0.6,
            max_tokens=512,
        )

        logger.info(
            f"Initialized Auto Evol-Instruct: "
            f"evol_lm={evol_model}, optimizer_lm={optimizer_model}"
        )

    def analyze_evolution_trajectory(
        self,
        trajectory: List[Dict[str, str]],
        instruction_key: str = "instruction",
    ) -> Dict[str, Any]:
        if not trajectory or len(trajectory) < 2:
            return {"issues": [], "feedback": "Insufficient trajectory data"}

        trajectory_str = "Evolution Trajectory:\n"
        for i, example in enumerate(trajectory):
            instr = example.get(instruction_key, "")
            trajectory_str += f"Step {i}: {instr}\n"

        analysis_prompt = f"""Analyze this instruction evolution trajectory and identify issues:

{trajectory_str}

Check for these common issues:
1. Stagnant Complexity: Did the instruction become harder/more detailed?
2. Insufficient Qualification: Are important details missing?
3. Loss of Key Information: Was critical content removed?
4. Logical Consistency: Are evolutions logically connected?
5. Clarity: Is the instruction still clear and understandable?

Provide structured feedback on what worked and what needs improvement."""

        try:
            feedback = (
                self.optimizer_evolver._generate_ollama(analysis_prompt)
                if self.optimizer_evolver.provider == "ollama"
                else self.optimizer_evolver._generate_huggingface(analysis_prompt)
            )

            return {
                "issues": self._extract_issues(feedback),
                "feedback": feedback,
            }
        except Exception as e:
            logger.error(f"Failed to analyze trajectory: {e}")
            return {"issues": [], "feedback": f"Analysis failed: {e}"}

    def _extract_issues(self, feedback: str) -> List[str]:
        issues = []
        issue_keywords = [
            "stagnant",
            "insufficient",
            "loss",
            "unclear",
            "disconnected",
            "inconsistent",
            "unrealistic",
            "contradictory",
            "missing",
        ]

        feedback_lower = feedback.lower()
        for keyword in issue_keywords:
            if keyword in feedback_lower:
                issues.append(keyword)

        return list(set(issues))

    def optimize_evolving_method(
        self,
        current_method: str,
        feedback: str,
        capability: str = "general",
    ) -> str:
        optimization_prompt = f"""Current Evolving Method:
{current_method}

Issues Identified:
{feedback}

Capability Focus: {capability}

Based on the identified issues, provide an IMPROVED evolving method prompt that:
1. Addresses the specific issues mentioned
2. Ensures consistent complexity increase
3. Preserves original information
4. Maintains logical consistency
5. Works well for {capability} tasks

Provide ONLY the improved method, no explanation."""

        try:
            optimized = (
                self.optimizer_evolver._generate_ollama(optimization_prompt)
                if self.optimizer_evolver.provider == "ollama"
                else self.optimizer_evolver._generate_huggingface(optimization_prompt)
            )

            if optimized:
                logger.info(f"Optimized evolving method for {capability}")
                return optimized
            else:
                logger.warning("Failed to optimize, returning current method")
                return current_method
        except Exception as e:
            logger.error(f"Failed to optimize method: {e}")
            return current_method

    def detect_evolution_failure(self, response: str) -> bool:
        response_lower = response.lower()

        if any(
            phrase in response_lower
            for phrase in [
                "understood",
                "thank you",
                "i can help",
                "sure",
            ]
        ) and response.rstrip().endswith("?"):
            return True

        if any(
            phrase in response_lower
            for phrase in [
                "please provide",
                "missing",
                "need more",
                "unclear",
            ]
        ):
            return True

        if "contradict" in response_lower or "conflict" in response_lower:
            return True

        return False

    def auto_optimize_dataset(
        self,
        examples: List[Dict[str, str]],
        instruction_key: str = "instruction",
        input_key: Optional[str] = "input",
        output_key: Optional[str] = "output",
        capability: str = "general",
        mini_batch_size: int = 10,
        dev_set_size: int = 50,
        max_optimization_steps: int = 10,
        num_optimizations: int = 5,
        evolution_rounds: int = 1,
    ) -> Dict[str, Any]:
        if len(examples) < dev_set_size + mini_batch_size:
            logger.warning(
                f"Dataset too small ({len(examples)} examples) for Auto Evol-Instruct. "
                f"Need at least {dev_set_size + mini_batch_size}."
            )
            processor = EvolInstructProcessor(self.evol_evolver)
            evolved = processor.evolve_dataset(
                examples,
                instruction_key=instruction_key,
                input_key=input_key,
                output_key=output_key,
                strategies=["complexify", "deepen"],
                sample_size=None,
            )
            return {
                "optimized_method": "Standard Evol-Instruct (dataset too small for auto)",
                "evolved_examples": evolved,
                "optimization_steps": 0,
            }

        current_method = self._get_initial_evolving_method(capability)
        processor = EvolInstructProcessor(self.evol_evolver)

        best_failure_rate = float("inf")
        optimization_history = []

        logger.info(f"Starting Auto Evol-Instruct for {capability} task")
        logger.info(f"Max optimization steps: {max_optimization_steps}")

        for step in range(max_optimization_steps):
            logger.info(f"\nOptimization step {step + 1}/{max_optimization_steps}")

            import random

            mini_batch = random.sample(examples, min(mini_batch_size, len(examples)))

            logger.info(f"Evolving {len(mini_batch)} examples...")
            evolved_batch = processor.evolve_dataset(
                mini_batch,
                instruction_key=instruction_key,
                input_key=input_key,
                output_key=output_key,
                strategies=["complexify"],
                sample_size=None,
            )

            logger.info("Analyzing evolution trajectories...")
            trajectories = [
                [
                    ex
                    for ex in evolved_batch
                    if ex.get(instruction_key, "").startswith(
                        mini_batch[i].get(instruction_key, "")[:20]
                    )
                ]
                for i in range(min(3, len(mini_batch)))
            ]

            analysis = self.analyze_evolution_trajectory(
                trajectories[0] if trajectories else evolved_batch,
                instruction_key=instruction_key,
            )

            logger.info(f"Issues detected: {analysis['issues']}")

            optimized_methods = []
            for opt_idx in range(num_optimizations):
                logger.info(f"Optimization attempt {opt_idx + 1}/{num_optimizations}")

                optimized = self.optimize_evolving_method(
                    current_method,
                    analysis["feedback"],
                    capability=capability,
                )

                if optimized != current_method:
                    optimized_methods.append(optimized)

            if optimized_methods:
                current_method = optimized_methods[0]
                logger.info("Method optimized")
            else:
                logger.info("No improvements found, keeping current method")

            if len(analysis["issues"]) == 0:
                logger.info("No issues detected, converged!")
                break

            optimization_history.append(
                {
                    "step": step,
                    "issues": analysis["issues"],
                    "method": current_method[:200] + "...",
                }
            )

        logger.info(f"\nOptimization complete after {step + 1} steps")
        logger.info(f"Final method ready for full dataset evolution")

        logger.info(
            f"Applying optimized method to full dataset ({len(examples)} examples)..."
        )
        full_evolved = processor.evolve_dataset(
            examples,
            instruction_key=instruction_key,
            input_key=input_key,
            output_key=output_key,
            strategies=["complexify"],
            sample_size=None,
        )

        return {
            "optimized_method": current_method,
            "evolved_examples": full_evolved,
            "optimization_steps": step + 1,
            "optimization_history": optimization_history,
        }

    def _get_initial_evolving_method(self, capability: str = "general") -> str:
        base_method = """You are an expert instruction writer. Make the following instruction more complex and challenging:

Steps:
1. Carefully read the instruction and identify key elements
2. List all possible methods to make this instruction more complex (e.g., add constraints, increase scope, add conditions)
3. Design a comprehensive plan to enhance complexity
4. Implement the plan to generate the evolved instruction
5. Review and refine the evolved instruction to ensure it's realistic and maintains original meaning

Provide ONLY the evolved instruction."""

        if capability == "code":
            return """You are an expert code instruction writer. Make the following code instruction more complex:

Steps:
1. Read the instruction and identify requirements
2. List methods to increase complexity (e.g., time/space constraints, edge cases, optimizations)
3. Design a plan for enhancement
4. Generate evolved instruction with specific constraints
5. Ensure code can be implemented and tested

Provide ONLY the evolved instruction."""

        elif capability == "math":
            return """You are an expert math problem writer. Make the following math instruction more complex:

Steps:
1. Analyze the original problem structure
2. Identify variables, operations, and relationships
3. Plan complexity increase (more variables, advanced concepts, multi-step reasoning)
4. Generate evolved problem maintaining logical consistency
5. Verify the problem is solvable and mathematically correct

Provide ONLY the evolved problem."""

        elif capability == "reasoning":
            return """You are an expert in reasoning tasks. Make the following instruction require deeper reasoning:

Steps:
1. Understand the core reasoning requirement
2. Identify how to deepen reasoning (more steps, sub-problems, justification)
3. Plan for multi-step solution requirement
4. Generate instruction requiring deeper analysis
5. Ensure reasoning is necessary and valuable

Provide ONLY the evolved instruction."""

        else:
            return base_method
