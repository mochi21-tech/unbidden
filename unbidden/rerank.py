"""並べ直す係（リランカー）。近さで集めた候補を、今の言葉と札の本文を一緒に読んで「関係あるか」で採点し直す。

9/23 夜: 近さ（cos）は当たりと外れを分けていなかった（使った札も外れも 0.86〜0.91）。
4,725 枚の平均ベクトルの長さが 0.93＝どの札も同じ向きなので、何を入れても 0.8 台が出る。
ruri-v3-reranker-310m を ONNX に書き出して 8 ビットに圧縮（1.2GB→316MB・当たりは同じ）。
候補 10 枚で 0.5〜0.75 秒（スレッド 8）。どの札とも関係のない入力には、全部 0.01 以下を付ける。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config

MAX_TOKENS = 512
TEXT_MAX_CHARS = 350   # 札 1 枚を係に読ませる長さ（見出し＋本文の先頭）。800 だと技術の札で 1.4 秒・350 で 0.6 秒・当たりは同じ（9/23）


def rerank_dir() -> Path:
    return config.model_dir().parent / config.RERANK_MODEL_NAME.split("/")[-1]


class Reranker:
    """ONNX の並べ直す係。無ければ FileNotFoundError（先回りは係なしで動く）。"""

    def __init__(self, model_dir: Path | None = None, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = model_dir or rerank_dir()
        onnx = d / config.RERANK_ONNX
        tok = d / "tokenizer.json"
        if not onnx.exists() or not tok.exists():
            raise FileNotFoundError(f"並べ直す係の ONNX が {d} にありません。`python -m unbidden model --rerank` で書き出してください")
        self.tok = Tokenizer.from_file(str(tok))
        self.tok.enable_truncation(MAX_TOKENS)
        self.tok.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or config.RERANK_THREADS
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def score(self, query: str, texts: list[str]) -> list[float]:
        """0〜1。高いほど今の言葉に関係がある。"""
        if not texts:
            return []
        encs = self.tok.encode_batch([(query, t[:TEXT_MAX_CHARS]) for t in texts])
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        am = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": am}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        logits = self.sess.run(None, feed)[0].reshape(-1).astype(np.float64)
        return (1.0 / (1.0 + np.exp(-logits))).tolist()


def export_model(out_dir: Path | None = None, python: str | None = None) -> Path:
    """optimum-cli で text-classification として書き出し、8 ビットに圧縮（`onnx` パッケージが要る）。"""
    import shutil
    import subprocess
    import sys

    out = out_dir or rerank_dir()
    out.mkdir(parents=True, exist_ok=True)
    py = python or sys.executable
    cli = Path(py).parent / ("optimum-cli.exe" if sys.platform == "win32" else "optimum-cli")
    if not cli.exists():
        cli_s = shutil.which("optimum-cli")
        if not cli_s:
            raise RuntimeError("optimum-cli が見つかりません。`pip install optimum-onnx onnx` の入った Python を --python で渡してください")
        cli = Path(cli_s)
    subprocess.run([str(cli), "export", "onnx", "--model", config.RERANK_MODEL_NAME, "--task", "text-classification", str(out)], check=True)
    code = ("from onnxruntime.quantization import quantize_dynamic, QuantType; "
            f"quantize_dynamic({str(out / 'model.onnx')!r}, {str(out / config.RERANK_ONNX)!r}, weight_type=QuantType.QInt8)")
    subprocess.run([py, "-c", code], check=True)
    (out / "model.onnx").unlink(missing_ok=True)   # 圧縮版だけ残す（1.2GB は要らない）
    return out
