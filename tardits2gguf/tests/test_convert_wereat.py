"""Regression tests for the Tesseract GGUF converter.

The Android app and llama-cli both need `tokenizer.chat_template` in the file:
the tesseract SFT corpus is object-oriented ChatML (`other`/`self`), and a GGUF
without the key makes the Android example fall back to raw (unformatted) prompts.
"""
from types import SimpleNamespace

from tardits2gguf.convert_wereat import CHAT_TEMPLATE, write_tokenizer


class RecordingWriter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def __getattr__(self, name):  # noqa: ANN001 - test double
        def record(*args):
            self.calls.append((name, args))
        return record


def test_chat_template_uses_the_trained_roles():
    assert CHAT_TEMPLATE.startswith("{%")
    assert "<|im_start|>" in CHAT_TEMPLATE
    assert "<|im_end|>" in CHAT_TEMPLATE
    assert "add_generation_prompt" in CHAT_TEMPLATE
    assert "'self'" in CHAT_TEMPLATE
    assert "'other'" in CHAT_TEMPLATE
    # The tesseract format has no system role.
    assert "'system'" not in CHAT_TEMPLATE


def test_write_tokenizer_writes_the_chat_template():
    writer = RecordingWriter()
    tokenizer = SimpleNamespace(
        pre="smollm",
        tokens=["<unk>", "<s>", "</s>"],
        token_types=[0, 1, 1],
        merges=[],
        bos_id=1,
        eos_id=2,
        unk_id=0,
        add_bos=True,
        add_eos=False,
    )

    write_tokenizer(writer, tokenizer)

    templates = [args for name, args in writer.calls if name == "add_chat_template"]
    assert len(templates) == 1
    assert templates[0] == (CHAT_TEMPLATE,)
