"""Optional ONNX Runtime mean-pooling encoder and export/quantization helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


class OnnxSentenceEncoder:
    """Mean-pooling sentence encoder for exported MiniLM-style token embeddings."""
    def __init__(self, model_dir: str | Path, intra_op_threads: int = 0):
        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as exc: raise RuntimeError("ONNX inference requires onnxruntime and transformers") from exc
        self.model_dir = Path(model_dir)
        metadata = json.loads((self.model_dir / "onnx_metadata.json").read_text(encoding="utf-8"))
        self.model_name = metadata["model_name"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        options = ort.SessionOptions()
        if intra_op_threads > 0: options.intra_op_num_threads = intra_op_threads
        model_path = self.model_dir / metadata.get("onnx_file", "encoder.onnx")
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.metadata = metadata

    def encode(self, texts: Sequence[str], batch_size: int = 32, normalize_embeddings: bool = True, convert_to_numpy: bool = True, **_: Any) -> np.ndarray:
        if batch_size < 1: raise ValueError("batch_size must be positive")
        output: list[np.ndarray] = []
        input_names = {item.name for item in self.session.get_inputs()}
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            encoded = self.tokenizer(batch, padding=True, truncation=True, max_length=int(self.metadata.get("max_sequence_length", 256)), return_tensors="np")
            feeds = {name: encoded[name].astype(np.int64) for name in input_names if name in encoded}
            token_embeddings = self.session.run(None, feeds)[0]
            mask = encoded["attention_mask"].astype(np.float32)[..., None]
            pooled = (token_embeddings * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
            if normalize_embeddings:
                pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            output.append(pooled.astype(np.float32))
        dimension = int(self.metadata["dimension"])
        return np.concatenate(output, axis=0) if output else np.empty((0, dimension), dtype=np.float32)


def export_transformer_to_onnx(model_name: str, output_dir: str | Path, max_sequence_length: int = 256, opset: int = 17) -> dict[str, Any]:
    """Export AutoModel token embeddings with dynamic batch/sequence axes.

    Export is explicit because it loads model weights and writes several hundred MB of files.
    """
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
        import onnx
    except ImportError as exc: raise RuntimeError("Install torch, transformers, and onnx before explicit ONNX export") from exc
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, low_cpu_mem_usage=True).cpu().eval()
    sample = tokenizer(["VeriRAG ONNX export."], padding=True, truncation=True, max_length=max_sequence_length, return_tensors="pt")
    class TokenEmbedding(torch.nn.Module):
        def __init__(self, wrapped: Any): super().__init__(); self.wrapped = wrapped
        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            return self.wrapped(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    wrapper = TokenEmbedding(model).eval()
    model_file = output / "encoder.onnx"
    with torch.inference_mode():
        torch.onnx.export(wrapper, (sample["input_ids"], sample["attention_mask"]), str(model_file), input_names=["input_ids", "attention_mask"], output_names=["token_embeddings"], dynamic_axes={"input_ids": {0:"batch",1:"sequence"}, "attention_mask": {0:"batch",1:"sequence"}, "token_embeddings": {0:"batch",1:"sequence"}}, opset_version=opset, dynamo=False)
    tokenizer.save_pretrained(output)
    config = {"model_name": model_name, "dimension": int(model.config.hidden_size), "max_sequence_length": max_sequence_length, "opset": opset, "onnx_file": model_file.name, "pooling": "attention-mask mean pooling", "normalization": "L2"}
    (output / "onnx_metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    onnx.checker.check_model(str(model_file))
    return {**config, "size_bytes": model_file.stat().st_size}


def quantize_dynamic_int8(model_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc: raise RuntimeError("ONNX Runtime quantization tools are unavailable") from exc
    model_path, output_path = Path(model_path), Path(output_path)
    quantize_dynamic(str(model_path), str(output_path), weight_type=QuantType.QInt8)
    return {"input_bytes": model_path.stat().st_size, "output_bytes": output_path.stat().st_size, "size_ratio": output_path.stat().st_size / model_path.stat().st_size}

