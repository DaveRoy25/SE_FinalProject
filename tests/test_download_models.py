"""Tests for the pretrained model setup command."""

from unittest.mock import Mock

from framework import embedding, nli
from framework.download_models import main


def test_download_models_success(monkeypatch, capsys):
    """Download configured models and verify inference without real downloads."""
    embedding_loader = Mock()
    nli_loader = Mock()
    encode_text = Mock()
    predict_nli = Mock()

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", embedding_loader)
    monkeypatch.setattr("sentence_transformers.CrossEncoder", nli_loader)
    monkeypatch.setattr(embedding, "encode_text", encode_text)
    monkeypatch.setattr(nli, "predict_nli", predict_nli)
    monkeypatch.setattr(embedding, "unload_model", Mock())
    monkeypatch.setattr(nli, "unload_model", Mock())

    assert main() == 0

    embedding_loader.assert_called_once_with(
        embedding.get_model_name(),
        revision=embedding.get_model_revision(),
        device="cpu",
        local_files_only=False,
    )
    nli_loader.assert_called_once_with(
        nli.get_model_name(),
        revision=nli.get_model_revision(),
        device="cpu",
        local_files_only=False,
    )

    encode_text.assert_called_once()
    predict_nli.assert_called_once()

    assert "All required models are ready." in capsys.readouterr().out


def test_download_models_failure(monkeypatch, capsys):
    """A failed model download returns a nonzero exit code."""
    embedding_loader = Mock(side_effect=OSError("Download failed"))

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", embedding_loader)

    assert main() == 1

    captured = capsys.readouterr()
    assert "Model setup failed" in captured.err
    assert "Download failed" in captured.err
    assert "All required models are ready." not in captured.out
