"""PaliGemma prompt tokenizer."""

from __future__ import annotations

import logging

import numpy as np
import sentencepiece

import openpi.shared.download as download


class PaligemmaTokenizer:
    def __init__(self, max_len: int = 48):
        self._max_len = max_len
        path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with path.open("rb") as handle:
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=handle.read())

    def tokenize(self, prompt: str, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            discretized = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
            state_text = " ".join(map(str, discretized))
            full_prompt = f"Task: {cleaned_text}, State: {state_text};\nAction: "
            tokens = self._tokenizer.encode(full_prompt, add_bos=True)
        else:
            tokens = self._tokenizer.encode(cleaned_text, add_bos=True) + self._tokenizer.encode("\n")

        token_count = len(tokens)
        if token_count < self._max_len:
            tokens = tokens + [False] * (self._max_len - token_count)
            mask = [True] * token_count + [False] * (self._max_len - token_count)
        else:
            if token_count > self._max_len:
                logging.warning(
                    "Token length (%d) exceeds max length (%d); truncating",
                    token_count,
                    self._max_len,
                )
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len
        return np.asarray(tokens), np.asarray(mask)
