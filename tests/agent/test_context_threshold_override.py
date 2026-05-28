from agent.context_compressor import ContextCompressor


def test_threshold_tokens_override_honored_below_64k_floor(monkeypatch):
    monkeypatch.setattr(
        'agent.context_compressor.get_model_context_length',
        lambda *args, **kwargs: 1_048_576,
    )
    compressor = ContextCompressor(
        model='test/model',
        quiet_mode=True,
        threshold_tokens_override=32_000,
    )
    assert compressor.threshold_tokens == 32_000
    assert compressor.tail_token_budget == 6_400


def test_threshold_tokens_override_updates_on_model_change(monkeypatch):
    monkeypatch.setattr(
        'agent.context_compressor.get_model_context_length',
        lambda *args, **kwargs: 1_048_576,
    )
    compressor = ContextCompressor(
        model='test/model',
        quiet_mode=True,
        threshold_tokens_override=32_000,
    )
    compressor.update_model('test/other', 200_000)
    assert compressor.threshold_tokens == 32_000
