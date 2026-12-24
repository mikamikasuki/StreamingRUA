"""Frozen local causal LM marker interpreter. Load one instance per GPU lease."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
import re
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class FirstTokenClock:
    def __init__(self):
        self.prompt = True
        self.first = None
    def put(self, value):
        if self.prompt:
            self.prompt = False
        elif self.first is None:
            torch.cuda.synchronize()
            self.first = time.perf_counter()
    def end(self):
        pass

class MarkerModel:
    def __init__(self, model_id, revision, dtype=torch.float16):
        torch.set_num_threads(3)
        self.model_id, self.revision = model_id, revision
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, trust_remote_code=False, local_files_only=True, dtype=dtype).to("cuda").eval()
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def interpret(self, instruction, max_new_tokens=8):
        messages = [{"role": "user", "content": "Interpret the following instruction. Reply with exactly one marker: A, B, C, or D.\n" + instruction}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        clock = FirstTokenClock()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, streamer=clock, pad_token_id=self.tokenizer.eos_token_id)
        torch.cuda.synchronize()
        end = time.perf_counter()
        ids = result[0, inputs.input_ids.shape[1]:]
        raw = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
        clean = raw.strip(" []().!")
        return {"marker": clean if clean in ("A", "B", "C", "D") else None, "raw": raw, "prompt_tokens": inputs.input_ids.shape[1], "generated_tokens": len(ids), "first_token_ms": ((clock.first or end)-start)*1000, "total_ms": (end-start)*1000, "tokens_per_second": len(ids)/(end-start), "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "model_id": self.model_id, "revision": self.revision}
