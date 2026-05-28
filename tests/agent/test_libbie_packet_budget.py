from pathlib import Path
import importlib.util
import tempfile


PLUGIN_PATH = Path('/home/ziggibot/.hermes/plugins/libbie/__init__.py')


def _load_provider_module():
    spec = importlib.util.spec_from_file_location('libbie_provider_test_module', PLUGIN_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_format_working_packet_is_bounded():
    mod = _load_provider_module()
    packet = "\n".join([
        "## Objective",
        *[f"objective line {i}" for i in range(20)],
        "## Active",
        *[f"active line {i}" for i in range(40)],
        "## Facts",
        *[f"fact line {i}" for i in range(40)],
        "## Next Action",
        *[f"next action {i}" for i in range(20)],
    ])
    rendered = mod._format_working_packet(packet)
    assert rendered.startswith('[Libbie Working Set]')
    assert len(rendered) <= mod._PACKET_CHAR_BUDGET


def test_prefetch_packet_stays_bounded_in_provider_smoke():
    mod = _load_provider_module()
    provider = mod.LibbieMemoryProvider()
    with tempfile.TemporaryDirectory() as tmp:
        provider.initialize('bounded_packet', hermes_home=tmp)
        provider.sync_turn(
            'track the active thread and keep continuity tight',
            'understood, i will track continuity and next action',
            session_id='bounded_packet',
        )
        packet = provider.prefetch('what matters right now?', session_id='bounded_packet')
    assert packet.startswith('[Libbie Working Set]')
    assert len(packet) <= mod._PACKET_CHAR_BUDGET
