from agent.memory_manager import build_memory_context_block


def test_build_memory_context_block_supports_custom_note():
    result = build_memory_context_block(
        "[Libbie Working Set]\n## Next Action\n- do the thing",
        note="[System note: custom priority note]",
    )
    assert result.startswith("<memory-context>")
    assert "custom priority note" in result
    assert "[Libbie Working Set]" in result
    assert result.rstrip().endswith("</memory-context>")
