"""Apply the evaluation harness's answer-only turn after the GRPO tool budget."""

import os

from trl import GRPOTrainer
from trl.chat_template_utils import parse_response

from engram_repro.env.agent import FORCE_ANSWER
from engram_repro.env.prompts import EVIDENCE_FINAL, FINAL_FORMAT
from engram_repro.env.workspace_env import final_answer


class BudgetedGRPOTrainer(GRPOTrainer):
    """Text-only Qwen3.5 rollouts on one worker, with vLLM supplying sampled token logprobs."""

    def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs,
                        sampling_mask, images, multimodal_fields):
        result = super()._tool_call_loop(prompts, prompt_ids, completion_ids, completions, logprobs,
                                        sampling_mask, images, multimodal_fields)
        mask, completions, ids, logprobs, sampling_mask, _, _, _ = result
        if self.accelerator.num_processes != 1 or images is not None:
            raise ValueError("The answer-only turn requires one worker and text-only rollouts")

        evidence_mode = bool(os.environ.get("CH_EVIDENCE_DB"))
        user_turn = {"role": "user", "content": EVIDENCE_FINAL if evidence_mode else FORCE_ANSWER}
        text = self._tokenizer.apply_chat_template([user_turn], tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
        # The regular Qwen turn ends with <|im_end|>. The template inserts a newline after it.
        instruction = self._tokenizer.encode("\n" + text, add_special_tokens=False)
        pending = [i for i, messages in enumerate(completions)
                   if messages and (messages[-1].get("tool_calls")
                                    or (evidence_mode and not FINAL_FORMAT.search(final_answer(messages))))
                   and len(ids[i]) + len(instruction) < self.max_completion_length]
        if not pending:
            return result

        prefixes = [prompt_ids[i] + ids[i] + instruction for i in pending]
        answers, answer_lps, answer_masks = self._generate_single_turn(prefixes, None, {}, num_generations=1)
        for k, i in enumerate(pending):
            remaining = self.max_completion_length - len(ids[i]) - len(instruction)
            answer = answers[k][:remaining]
            if not answer:
                continue
            ids[i].extend(instruction + answer)
            mask[i].extend([0] * len(instruction) + [1] * len(answer))
            if logprobs is not None:
                logprobs[i].extend([0.0] * len(instruction) + answer_lps[k][:len(answer)])
            if sampling_mask is not None:
                sampling_mask[i].extend([[token] for token in instruction] + answer_masks[k][:len(answer)])
            completions[i].append(user_turn.copy())
            completions[i].append(parse_response(self._tokenizer, answer, prefix=prefixes[k], tools=self.tools))
        return result
