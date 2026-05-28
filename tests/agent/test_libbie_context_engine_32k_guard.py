from __future__ import annotations

from pathlib import Path

from agent.model_metadata import estimate_messages_tokens_rough
from plugins.context_engine.libbie import LibbieContextEngine


def _make_home(tmp_path: Path, trigger: int = 32000, target: int = 32000) -> Path:
    home = tmp_path / "hermes_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "\n".join(
            [
                "context:",
                f"  hard_cap_tokens: 272000",
                f"  target_tokens: {target}",
                f"  compression_trigger_tokens: {trigger}",
            ]
        ),
        encoding="utf-8",
    )
    return home


def test_should_compress_uses_configured_trigger(tmp_path: Path):
    engine = LibbieContextEngine()
    home = _make_home(tmp_path, trigger=32000, target=32000)
    engine.on_session_start("s1", hermes_home=home)
    engine.update_model("x", context_length=272000)

    assert engine.should_compress(31999) is False
    assert engine.should_compress(32000) is True


def test_compress_hard_trims_tail_to_target_budget(tmp_path: Path, monkeypatch):
    engine = LibbieContextEngine()
    home = _make_home(tmp_path, trigger=32000, target=32000)
    engine.on_session_start("s1", hermes_home=home)
    engine.update_model("x", context_length=272000)

    monkeypatch.setattr(
        "plugins.context_engine.libbie._run_prethought",
        lambda *_args, **_kwargs: "## Objective\ncompact codon packet\n\n## Next Action\nassistant NEEDS libbie",
    )

    # Large user/assistant tail that would blow past 32k unless trimmed.
    big = "x" * 20000
    messages = [
        {"role": "system", "content": "core system prompt"},
        {"role": "user", "content": big},
        {"role": "assistant", "content": big},
        {"role": "user", "content": big},
        {"role": "assistant", "content": big},
        {"role": "user", "content": "final ask"},
    ]

    out = engine.compress(messages, current_tokens=200000)
    approx = estimate_messages_tokens_rough(out)

    assert approx <= 32000
    assert any(m.get("role") == "assistant" and "LIBBIE_CONTEXT_PACKET" in str(m.get("content") or "") for m in out)


def test_compress_keeps_tail_when_already_under_target(tmp_path: Path, monkeypatch):
    engine = LibbieContextEngine()
    home = _make_home(tmp_path, trigger=32000, target=32000)
    engine.on_session_start("s1", hermes_home=home)
    engine.update_model("x", context_length=272000)

    monkeypatch.setattr(
        "plugins.context_engine.libbie._run_prethought",
        lambda *_args, **_kwargs: "## Objective\ncompact codon packet",
    )

    messages = [
        {"role": "system", "content": "core"},
        {"role": "user", "content": "small one"},
        {"role": "assistant", "content": "small two"},
        {"role": "user", "content": "small three"},
    ]

    out = engine.compress(messages, current_tokens=40000)

    # 1 system + 1 packet + full non-system tail (3)
    assert len(out) == 5
