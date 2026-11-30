import sys
import types


def test_load_preset_empty_yaml_uses_defaults(tmp_path, monkeypatch):
    shared = types.ModuleType("modules.shared")
    shared.user_data_dir = tmp_path
    shared.portable = False
    shared.args = types.SimpleNamespace(loader="llama.cpp", portable=False)
    monkeypatch.setitem(sys.modules, "modules.shared", shared)

    loaders = types.ModuleType("modules.loaders")
    loaders.loaders_samplers = {"llama.cpp": []}
    monkeypatch.setitem(sys.modules, "modules.loaders", loaders)

    logging_colors = types.ModuleType("modules.logging_colors")
    logging_colors.logger = types.SimpleNamespace(
        error=lambda *a: None, info=lambda *a: None
    )
    monkeypatch.setitem(sys.modules, "modules.logging_colors", logging_colors)

    from modules import presets

    preset_dir = tmp_path / "presets"
    preset_dir.mkdir()
    (preset_dir / "empty.yaml").write_text("", encoding="utf-8")

    result = presets.load_preset("empty")

    assert result == presets.default_preset()
