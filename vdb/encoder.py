"""Query/passage encoder shared by the offline corpus encoding and the online server, so both
produce identical vectors. bge-small-en-v1.5: CLS pooling + L2 normalisation, no instruction
prefix (Quora is a symmetric question-to-question task)."""
import threading

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .config import ENC_MAX_LEN, ENC_MODEL


class Encoder:
    def __init__(self):
        self.model = AutoModel.from_pretrained(ENC_MODEL).eval()
        self._local = threading.local()   # HF fast tokenizers are not thread-safe: one per thread

    def _tok(self):
        if not hasattr(self._local, "tok"):
            self._local.tok = AutoTokenizer.from_pretrained(ENC_MODEL)
        return self._local.tok

    @torch.inference_mode()
    def encode(self, texts) -> np.ndarray:
        b = self._tok()(texts, padding=True, truncation=True, max_length=ENC_MAX_LEN,
                        return_tensors="pt")
        cls = self.model(**b).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls, dim=-1).numpy().astype(np.float32)
