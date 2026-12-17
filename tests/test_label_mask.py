"""assistant 라벨 마스크. 토크나이저 다운로드 없이 문자 단위로 확인한다."""

from sft.label_mask import assistant_char_spans, encode_with_assistant_labels, repair_offsets


class CharTokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True, truncation=False):
        return {
            "input_ids": [ord(char) for char in text],
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
        }

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(chr(token_id) for token_id in token_ids)

    def convert_ids_to_tokens(self, index):
        return chr(index)


def test_two_assistant_turns_keep_only_answers():
    text = (
        "<|im_start|>user\n질문<|im_end|>\n"
        "<|im_start|>assistant\n첫 답<|im_end|>\n"
        "<|im_start|>user\n이어서<|im_end|>\n"
        "<|im_start|>assistant\n둘째 답<|im_end|>\n"
    )
    spans = assistant_char_spans(text)
    assert len(spans) == 2
    encoded = encode_with_assistant_labels(CharTokenizer(), text)
    assert encoded is not None
    for start, end in spans:
        for index in range(start, end):
            assert encoded["labels"][index] == ord(text[index])
    labeled = [index for index, label in enumerate(encoded["labels"]) if label != -100]
    assert labeled[0] == spans[0][0]
    assert labeled[-1] == spans[1][1] - 1
    assert encoded["labels"][text.index("질문")] == -100
    assert encoded["labels"][text.index("이어서")] == -100


def test_missing_assistant_header_returns_none():
    assert encode_with_assistant_labels(CharTokenizer(), "plain text") is None


def test_zero_offset_special_token_is_placed_back():
    text = "가<|im_end|>"

    class HoleTokenizer:
        def decode(self, token_ids, skip_special_tokens=False):
            if token_ids == [7]:
                return "<|im_end|>"
            return ""

        def convert_ids_to_tokens(self, index):
            return "<|im_end|>" if index == 7 else ""

    positions = repair_offsets(HoleTokenizer(), text, [ord("가"), 7], [(0, 1), (0, 0)])
    assert positions[0] == (0, 1)
    assert positions[1] == (1, 1 + len("<|im_end|>"))
