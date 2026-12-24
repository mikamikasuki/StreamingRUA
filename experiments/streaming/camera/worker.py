"""Resident JSONL marker worker. One process owns the GPU lease until EOF."""
import os
os.environ["OMP_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
import contextlib
import json
import sys
import time
sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

def emit(obj):
    print(json.dumps(obj, ensure_ascii=True), flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    t = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        from marker_model import MarkerModel
        m = MarkerModel(args.model, args.revision)
    emit({"type": "ready", "model_id": args.model, "revision": args.revision,
          "parameters": sum(p.numel() for p in m.model.parameters()),
          "dtype": str(next(m.model.parameters()).dtype),
          "context_length": getattr(m.model.config, "max_position_embeddings", None),
          "tokenizer": type(m.tokenizer).__name__,
          "load_ms": (time.perf_counter()-t)*1000})
    for line in sys.stdin:
        req = {}
        try:
            req = json.loads(line)
            instruction = req["instruction"]
            if not isinstance(instruction, str):
                raise ValueError("instruction must be a string")
            limit = int(req.get("max_new_tokens", 8))
            if not 1 <= limit <= 64:
                raise ValueError("max_new_tokens must be in 1..64")
            with contextlib.redirect_stdout(sys.stderr):
                answer = m.interpret(instruction, limit)
            emit({"type": "result", "id": req.get("id"), **answer})
        except Exception as exc:
            emit({"type": "error", "id": req.get("id"), "error": repr(exc)})

if __name__ == "__main__":
    main()
