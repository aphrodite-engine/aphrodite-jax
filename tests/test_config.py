from aphrodite_jax.config import _resolve_model


def test_resolve_model_uses_local_directory(tmp_path):
    model_path = tmp_path / "model"
    model_path.mkdir()

    resolved, model_id = _resolve_model(str(model_path))

    assert resolved == str(model_path)
    assert model_id == str(model_path)


def test_resolve_model_downloads_hf_id(monkeypatch):
    def fake_snapshot_download(*, repo_id, allow_patterns):
        assert repo_id == "Qwen/Qwen3-0.6B"
        assert "*.safetensors" in allow_patterns
        return "/cache/qwen3"

    monkeypatch.setattr("aphrodite_jax.config.snapshot_download", fake_snapshot_download)

    resolved, model_id = _resolve_model("Qwen/Qwen3-0.6B")

    assert resolved == "/cache/qwen3"
    assert model_id == "Qwen/Qwen3-0.6B"
