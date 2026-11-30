# -*- coding: utf-8 -*-
"""ruri-v3-310m（ModernBERT・平均プーリング・768 次元）を onnxruntime で動かす。

torch も sentence-transformers も要らない（フックの 2 秒予算のため・Windows でも pip だけ）。
ONNX は `python -m unbidden model` で一度だけ書き出す（書き出しには別 venv の optimum が要る）。

プレフィックスは ruri v3 の決まり: 文書は「検索文書: 」・問いは「検索クエリ: 」。
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from . import config

DOC_PREFIX = "検索文書: "
QUERY_PREFIX = "検索クエリ: "
MAX_TOKENS = 1024


class Encoder:
    def __init__(self, model_dir: Path | None = None, threads: int = 0):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = model_dir or config.model_dir()
        onnx = d / "model.onnx"
        tok = d / "tokenizer.json"
        if not onnx.exists() or not tok.exists():
            raise FileNotFoundError(
                f"ruri の ONNX が {d} にありません。`python -m unbidden model` で書き出してください"
                "（UNBIDDEN_MODEL_DIR で置き場を変えられます）"
            )
        self.dir = d
        self.tok = Tokenizer.from_file(str(tok))
        self.tok.enable_truncation(MAX_TOKENS)
        self.tok.no_padding()
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def _run(self, texts: list[str]) -> np.ndarray:
        encs = self.tok.encode_batch(texts)
        n = max(len(e.ids) for e in encs)
        ids = np.zeros((len(encs), n), dtype=np.int64)
        mask = np.zeros((len(encs), n), dtype=np.int64)
        for i, e in enumerate(encs):
            ids[i, : len(e.ids)] = e.ids
            mask[i, : len(e.ids)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = self.sess.run(None, feed)[0]                      # (B, T, 768)
        m = mask[:, :, None].astype(np.float32)
        pooled = (out * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-6)
        norm = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.maximum(norm, 1e-9)

    def encode_docs(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        return list(self._run([DOC_PREFIX + t for t in texts]))

    def encode_doc(self, text: str) -> np.ndarray:
        return self.encode_docs([text])[0]

    def encode_query(self, text: str) -> np.ndarray:
        return self._run([QUERY_PREFIX + text])[0]


def pack(vec: np.ndarray) -> bytes:
    v = np.asarray(vec, dtype=np.float32).ravel()
    return struct.pack(f"{len(v)}f", *v.tolist())


def unpack(blob: bytes) -> np.ndarray:
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


def cos_from_l2(distance: float) -> float:
    """正規化済みベクトル同士の L2 距離 → cos 類似度。"""
    return 1.0 - (distance * distance) / 2.0


def embed_source(layer: str, heading: str | None, quote: str | None, content: str) -> str:
    """何をベクトルにするか（①-7）。"""
    body = (content or "")[: config.EMBED_MAX_CHARS]
    if layer == "raw":
        return body
    parts = [p for p in (heading, quote) if p]
    parts.append(body)
    return "\n".join(parts)


def export_model(model_name: str = config.MODEL_NAME, out_dir: Path | None = None,
                 python: str | None = None) -> Path:
    """optimum で ONNX に書き出す。`python` は optimum-onnx が入った別の Python（無ければ今の Python）。"""
    import shutil
    import subprocess
    import sys

    out = out_dir or config.model_dir()
    out.mkdir(parents=True, exist_ok=True)
    py = python or sys.executable
    cli = Path(py).parent / ("optimum-cli.exe" if sys.platform == "win32" else "optimum-cli")
    if not cli.exists():
        cli_s = shutil.which("optimum-cli")
        if not cli_s:
            raise RuntimeError("optimum-cli が見つかりません。`pip install optimum-onnx` の入った Python を --python で渡してください")
        cli = Path(cli_s)
    subprocess.run([str(cli), "export", "onnx", "--model", model_name, "--task", "feature-extraction", str(out)],
                   check=True)
    return out
