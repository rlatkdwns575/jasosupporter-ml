"""Qwen chat 문자열에서 assistant 본문만 학습 라벨로 남긴다."""

from __future__ import annotations

from typing import Any, Protocol

ASSISTANT_HEADER = "<|im_start|>assistant\n"
END_TOKEN = "<|im_end|>"


class OffsetTokenizer(Protocol):
    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
        truncation: bool = False,
    ) -> dict[str, Any]: ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str: ...

    def convert_ids_to_tokens(self, index: int) -> str: ...


def assistant_char_spans(text: str) -> list[tuple[int, int]]:
    """assistant 본문과 그 턴의 `<|im_end|>` 문자 구간.

    `<|im_start|>assistant\\n` 헤더는 생성 프롬프트가 이미 붙이므로 제외한다.
    """
    spans: list[tuple[int, int]] = []
    cursor = 0
    while True:
        header_at = text.find(ASSISTANT_HEADER, cursor)
        if header_at < 0:
            break
        content_start = header_at + len(ASSISTANT_HEADER)
        end_at = text.find(END_TOKEN, content_start)
        if end_at < 0:
            break
        spans.append((content_start, end_at + len(END_TOKEN)))
        cursor = end_at + len(END_TOKEN)
    return spans


def _piece_for_token(tokenizer: OffsetTokenizer, token_id: int) -> str:
    piece = tokenizer.decode([token_id], skip_special_tokens=False)
    if piece:
        return piece
    converted = tokenizer.convert_ids_to_tokens(token_id)
    return converted if isinstance(converted, str) else ""


def repair_offsets(
    tokenizer: OffsetTokenizer,
    text: str,
    input_ids: list[int],
    offsets: list[tuple[int, int]],
) -> list[tuple[int, int] | None]:
    """특수 토큰의 (0, 0) 오프셋을 원문 위치로 되돌린다."""
    repaired: list[tuple[int, int] | None] = []
    cursor = 0
    for token_id, (start, end) in zip(input_ids, offsets):
        if end > start:
            repaired.append((start, end))
            cursor = max(cursor, end)
            continue
        piece = _piece_for_token(tokenizer, token_id)
        if piece and text.startswith(piece, cursor):
            repaired.append((cursor, cursor + len(piece)))
            cursor += len(piece)
            continue
        found = text.find(piece, cursor) if piece else -1
        if piece and found >= 0 and found - cursor <= 2:
            repaired.append((found, found + len(piece)))
            cursor = found + len(piece)
            continue
        repaired.append(None)
    return repaired


def encode_with_assistant_labels(
    tokenizer: OffsetTokenizer,
    text: str,
) -> dict[str, list[int]] | None:
    """assistant 구간 밖 라벨은 -100. 학습할 토큰이 없으면 None."""
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    input_ids = list(encoded["input_ids"])
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    if len(input_ids) != len(offsets):
        raise ValueError("offset mapping length does not match input ids")
    spans = assistant_char_spans(text)
    if not spans:
        return None
    positions = repair_offsets(tokenizer, text, input_ids, offsets)
    labels: list[int] = []
    for token_id, span in zip(input_ids, positions):
        if span is None:
            labels.append(-100)
            continue
        start, end = span
        inside = any(start >= left and end <= right for left, right in spans)
        labels.append(token_id if inside else -100)
    if not any(label != -100 for label in labels):
        return None
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
    }
