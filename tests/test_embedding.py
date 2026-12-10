"""Tests for the Embedding Model Service."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from framework.embedding import (
    _EXPECTED_DIMENSION,
    _validate_embedding,
    _validate_embeddings_batch,
    encode_batch,
    encode_text,
    get_embedding_dimension,
    get_model_name,
    get_model_revision,
    get_preprocessing_version,
    is_model_loaded,
    unload_model,
)


class TestEmbeddingValidation:
    """Tests for embedding validation functions."""

    def test_validate_embedding_valid(self) -> None:
        """Valid embedding passes validation."""
        embedding = np.random.randn(_EXPECTED_DIMENSION).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        result = _validate_embedding(embedding)
        assert result.shape == (_EXPECTED_DIMENSION,)
        assert result.dtype == np.float32
        assert np.isclose(np.linalg.norm(result), 1.0)

    def test_validate_embedding_wrong_dimension(self) -> None:
        """Wrong dimension raises ValueError."""
        embedding = np.random.randn(100).astype(np.float32)
        with pytest.raises(ValueError, match="Expected embedding dimension 384"):
            _validate_embedding(embedding)

    def test_validate_embedding_non_finite(self) -> None:
        """Non-finite values raise ValueError."""
        embedding = np.ones(_EXPECTED_DIMENSION, dtype=np.float32)
        embedding[0] = np.nan
        with pytest.raises(ValueError, match="non-finite values"):
            _validate_embedding(embedding)

        embedding[0] = np.inf
        with pytest.raises(ValueError, match="non-finite values"):
            _validate_embedding(embedding)

    def test_validate_embedding_zero_norm(self) -> None:
        """Zero norm raises ValueError."""
        embedding = np.zeros(_EXPECTED_DIMENSION, dtype=np.float32)
        with pytest.raises(ValueError, match="zero norm"):
            _validate_embedding(embedding)

    def test_validate_embedding_wrong_type(self) -> None:
        """Non-numpy array raises ValueError."""
        with pytest.raises(ValueError, match="Expected numpy array"):
            _validate_embedding([1.0] * _EXPECTED_DIMENSION)

    def test_validate_embedding_wrong_ndim(self) -> None:
        """Wrong number of dimensions raises ValueError."""
        embedding = np.random.randn(_EXPECTED_DIMENSION, 1).astype(np.float32)
        with pytest.raises(ValueError, match="Expected 1D embedding"):
            _validate_embedding(embedding)

    def test_validate_embeddings_batch_valid(self) -> None:
        """Valid batch embeddings pass validation."""
        n_samples = 5
        embeddings = np.random.randn(n_samples, _EXPECTED_DIMENSION).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms
        result = _validate_embeddings_batch(embeddings)
        assert result.shape == (n_samples, _EXPECTED_DIMENSION)
        assert result.dtype == np.float32
        assert np.allclose(np.linalg.norm(result, axis=1), 1.0)

    def test_validate_embeddings_batch_wrong_dimension(self) -> None:
        """Wrong dimension in batch raises ValueError."""
        embeddings = np.random.randn(3, 100).astype(np.float32)
        with pytest.raises(ValueError, match="Expected embedding dimension 384"):
            _validate_embeddings_batch(embeddings)

    def test_validate_embeddings_batch_non_finite(self) -> None:
        """Non-finite values in batch raise ValueError."""
        embeddings = np.ones((3, _EXPECTED_DIMENSION), dtype=np.float32)
        embeddings[0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite values"):
            _validate_embeddings_batch(embeddings)

    def test_validate_embeddings_batch_zero_norm(self) -> None:
        """Zero norm in batch raises ValueError."""
        embeddings = np.ones((3, _EXPECTED_DIMENSION), dtype=np.float32)
        embeddings[1] = 0
        with pytest.raises(ValueError, match="zero norm"):
            _validate_embeddings_batch(embeddings)

    def test_validate_embeddings_batch_wrong_type(self) -> None:
        """Non-numpy array in batch raises ValueError."""
        with pytest.raises(ValueError, match="Expected numpy array"):
            _validate_embeddings_batch([[1.0] * _EXPECTED_DIMENSION] * 3)

    def test_validate_embeddings_batch_wrong_ndim(self) -> None:
        """Wrong number of dimensions in batch raises ValueError."""
        embeddings = np.random.randn(3, _EXPECTED_DIMENSION, 1).astype(np.float32)
        with pytest.raises(ValueError, match="Expected 2D embeddings array"):
            _validate_embeddings_batch(embeddings)


class TestEmbeddingService:
    """Tests for the embedding service with mocked SentenceTransformer."""

    def setup_method(self) -> None:
        """Ensure model is unloaded before each test."""
        unload_model()

    def teardown_method(self) -> None:
        """Ensure model is unloaded after each test."""
        unload_model()

    def test_get_embedding_dimension(self) -> None:
        """Get embedding dimension returns correct value."""
        assert get_embedding_dimension() == _EXPECTED_DIMENSION

    def test_get_model_name(self) -> None:
        """Get model name returns correct value."""
        assert get_model_name() == "sentence-transformers/all-MiniLM-L6-v2"

    def test_get_model_revision(self) -> None:
        """Get model revision returns correct pinned revision."""
        assert get_model_revision() == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

    def test_get_preprocessing_version(self) -> None:
        """Get preprocessing version returns correct value."""
        assert get_preprocessing_version() == 1

    def test_is_model_loaded_initially_false(self) -> None:
        """Model is not loaded initially."""
        assert is_model_loaded() is False

    @patch("framework.embedding.SentenceTransformer")
    def test_encode_text_success(self, mock_st_class: MagicMock) -> None:
        """Encode text returns normalized embedding."""
        mock_model = MagicMock()
        mock_embedding = np.random.randn(_EXPECTED_DIMENSION).astype(np.float32)
        mock_model.encode.return_value = mock_embedding
        mock_st_class.return_value = mock_model

        result = encode_text("The system shall save data.")

        assert result.shape == (_EXPECTED_DIMENSION,)
        assert result.dtype == np.float32
        assert np.isclose(np.linalg.norm(result), 1.0)
        mock_model.encode.assert_called_once_with(
            "The system shall save data.", convert_to_numpy=True, normalize_embeddings=False
        )
        # Verify SentenceTransformer was called with correct args including revision
        mock_st_class.assert_called_once_with(
            "sentence-transformers/all-MiniLM-L6-v2",
            revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            local_files_only=True,
            device="cpu",
        )

    @patch("framework.embedding.SentenceTransformer")
    def test_encode_text_strips_whitespace(self, mock_st_class: MagicMock) -> None:
        """Encode text strips leading/trailing whitespace."""
        mock_model = MagicMock()
        mock_embedding = np.random.randn(_EXPECTED_DIMENSION).astype(np.float32)
        mock_model.encode.return_value = mock_embedding
        mock_st_class.return_value = mock_model

        encode_text("  The system shall save data.  ")

        mock_model.encode.assert_called_once_with(
            "The system shall save data.", convert_to_numpy=True, normalize_embeddings=False
        )

    def test_encode_text_empty_raises(self) -> None:
        """Empty text raises ValueError."""
        with pytest.raises(ValueError, match="cannot be empty"):
            encode_text("")

        with pytest.raises(ValueError, match="cannot be empty"):
            encode_text("   ")

    def test_encode_text_non_string_raises(self) -> None:
        """Non-string input raises TypeError."""
        with pytest.raises(TypeError, match="Expected string"):
            encode_text(123)

        with pytest.raises(TypeError, match="Expected string"):
            encode_text(None)

    @patch("framework.embedding.SentenceTransformer")
    def test_encode_batch_success(self, mock_st_class: MagicMock) -> None:
        """Encode batch returns normalized embeddings."""
        mock_model = MagicMock()
        mock_embeddings = np.random.randn(3, _EXPECTED_DIMENSION).astype(np.float32)
        mock_model.encode.return_value = mock_embeddings
        mock_st_class.return_value = mock_model

        texts = [
            "The system shall save data.",
            "The system shall load data.",
            "The system shall delete data.",
        ]
        result = encode_batch(texts)

        assert result.shape == (3, _EXPECTED_DIMENSION)
        assert result.dtype == np.float32
        assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
        mock_model.encode.assert_called_once_with(
            texts, convert_to_numpy=True, normalize_embeddings=False
        )

    @patch("framework.embedding.SentenceTransformer")
    def test_encode_batch_strips_whitespace(self, mock_st_class: MagicMock) -> None:
        """Encode batch strips whitespace from each text."""
        mock_model = MagicMock()
        mock_embeddings = np.random.randn(2, _EXPECTED_DIMENSION).astype(np.float32)
        mock_model.encode.return_value = mock_embeddings
        mock_st_class.return_value = mock_model

        texts = ["  Text one  ", "  Text two  "]
        encode_batch(texts)

        mock_model.encode.assert_called_once_with(
            ["Text one", "Text two"], convert_to_numpy=True, normalize_embeddings=False
        )

    def test_encode_batch_empty_list_raises(self) -> None:
        """Empty list raises ValueError."""
        with pytest.raises(ValueError, match="cannot be empty"):
            encode_batch([])

    def test_encode_batch_non_list_raises(self) -> None:
        """Non-list input raises TypeError."""
        with pytest.raises(TypeError, match="Expected list"):
            encode_batch("not a list")

        with pytest.raises(TypeError, match="Expected list"):
            encode_batch(123)

    def test_encode_batch_non_string_element_raises(self) -> None:
        """Non-string element in list raises TypeError."""
        with pytest.raises(TypeError, match="Expected string at index 1"):
            encode_batch(["valid text", 123])

        with pytest.raises(TypeError, match="Expected string at index 0"):
            encode_batch([None, "valid text"])

    def test_encode_batch_empty_string_element_raises(self) -> None:
        """Empty string element in list raises ValueError."""
        with pytest.raises(ValueError, match="cannot be empty"):
            encode_batch(["valid text", ""])

        with pytest.raises(ValueError, match="cannot be empty"):
            encode_batch(["valid text", "   "])

    @patch("framework.embedding.SentenceTransformer")
    def test_model_reused_across_calls(self, mock_st_class: MagicMock) -> None:
        """Model is reused across multiple encode calls."""
        mock_model = MagicMock()
        mock_embedding_single = np.random.randn(_EXPECTED_DIMENSION).astype(np.float32)
        mock_embedding_batch = np.random.randn(2, _EXPECTED_DIMENSION).astype(np.float32)
        mock_model.encode.side_effect = [
            mock_embedding_single,
            mock_embedding_single,
            mock_embedding_batch,
        ]
        mock_st_class.return_value = mock_model

        # First call loads the model
        encode_text("Text one")
        # Subsequent calls should reuse the cached model
        encode_text("Text two")
        encode_batch(["Text three", "Text four"])

        # SentenceTransformer constructor should only be called once
        assert mock_st_class.call_count == 1
        # But encode should be called 3 times
        assert mock_model.encode.call_count == 3

    @patch("framework.embedding.SentenceTransformer")
    def test_unload_model_allows_reload(self, mock_st_class: MagicMock) -> None:
        """Unload model allows reloading on next call."""
        mock_model1 = MagicMock()
        mock_model2 = MagicMock()
        mock_embedding = np.random.randn(_EXPECTED_DIMENSION).astype(np.float32)
        mock_model1.encode.return_value = mock_embedding
        mock_model2.encode.return_value = mock_embedding
        mock_st_class.side_effect = [mock_model1, mock_model2]

        # First load
        encode_text("Text one")
        assert mock_st_class.call_count == 1

        # Unload
        unload_model()
        assert is_model_loaded() is False

        # Second load should create new model instance
        encode_text("Text two")
        assert mock_st_class.call_count == 2

    @patch("framework.embedding.SentenceTransformer")
    def test_encode_batch_validates_returned_count(self, mock_st_class: MagicMock) -> None:
        """Encode batch validates number of returned embeddings matches input."""
        mock_model = MagicMock()
        mock_st_class.return_value = mock_model

        # Test too few embeddings returned
        mock_model.encode.return_value = np.random.randn(2, _EXPECTED_DIMENSION).astype(np.float32)
        with pytest.raises(ValueError, match="Model returned 2 embeddings for 3 input texts"):
            encode_batch(["text1", "text2", "text3"])

        # Test too many embeddings returned
        mock_model.encode.return_value = np.random.randn(4, _EXPECTED_DIMENSION).astype(np.float32)
        with pytest.raises(ValueError, match="Model returned 4 embeddings for 3 input texts"):
            encode_batch(["text1", "text2", "text3"])

        # Test zero embeddings returned
        mock_model.encode.return_value = np.random.randn(0, _EXPECTED_DIMENSION).astype(np.float32)
        with pytest.raises(ValueError, match="Model returned 0 embeddings for 3 input texts"):
            encode_batch(["text1", "text2", "text3"])


class TestModelLoadingErrors:
    """Tests for model loading error handling."""

    def setup_method(self) -> None:
        """Ensure model is unloaded before each test."""
        unload_model()

    def teardown_method(self) -> None:
        """Ensure model is unloaded after each test."""
        unload_model()

    @patch("framework.embedding.SentenceTransformer")
    def test_model_load_failure_raises_clear_error(self, mock_st_class: MagicMock) -> None:
        """Model load failure raises clear error with instructions."""
        mock_st_class.side_effect = OSError("Model not found in cache")

        with pytest.raises(RuntimeError, match="Failed to load embedding model"):
            encode_text("test")

        # Verify error message contains helpful instructions
        try:
            encode_text("test")
        except RuntimeError as e:
            error_msg = str(e)
            assert "sentence-transformers/all-MiniLM-L6-v2" in error_msg
            assert "Hugging Face cache" in error_msg
            assert "Run model download during setup" in error_msg

    @patch("framework.embedding.SentenceTransformer")
    def test_import_error_raises_clear_error(self, mock_st_class: MagicMock) -> None:
        """Missing sentence-transformers raises clear error."""
        # Simulate ImportError when trying to instantiate SentenceTransformer
        # (this happens when the package is installed but model loading fails)
        mock_st_class.side_effect = ImportError("No module named 'sentence_transformers'")

        with pytest.raises(ImportError, match="No module named 'sentence_transformers'"):
            encode_text("test")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
