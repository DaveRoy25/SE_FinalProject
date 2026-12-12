"""Tests for the NLI Model Service."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from framework.nli import (
    _MODEL_NAME,
    _MODEL_REVISION,
    _validate_nli_scores,
    get_model_name,
    get_model_revision,
    is_model_loaded,
    predict_nli,
    predict_nli_batch,
    unload_model,
)


class TestNLIValidation:
    """Tests for NLI score validation."""

    def test_validate_nli_scores_valid(self) -> None:
        """Valid NLI scores pass validation."""
        scores = {"entailment": 0.7, "neutral": 0.2, "contradiction": 0.1}
        result = _validate_nli_scores(scores)
        assert result == scores

    def test_validate_nli_scores_wrong_keys(self) -> None:
        """Wrong keys raise ValueError."""
        scores = {"entailment": 0.7, "neutral": 0.2}
        with pytest.raises(ValueError, match="must have keys"):
            _validate_nli_scores(scores)

        scores = {"entailment": 0.7, "neutral": 0.2, "contradiction": 0.1, "extra": 0.0}
        with pytest.raises(ValueError, match="must have keys"):
            _validate_nli_scores(scores)

    def test_validate_nli_scores_out_of_range(self) -> None:
        """Scores outside [0, 1] raise ValueError."""
        scores = {"entailment": 1.5, "neutral": 0.2, "contradiction": 0.1}
        with pytest.raises(ValueError, match="must be in \\[0, 1\\]"):
            _validate_nli_scores(scores)

        scores = {"entailment": -0.1, "neutral": 0.2, "contradiction": 0.1}
        with pytest.raises(ValueError, match="must be in \\[0, 1\\]"):
            _validate_nli_scores(scores)

    def test_validate_nli_scores_not_summing_to_one(self) -> None:
        """Scores not summing to 1 raise ValueError."""
        scores = {"entailment": 0.5, "neutral": 0.2, "contradiction": 0.1}
        with pytest.raises(ValueError, match="must sum to 1.0"):
            _validate_nli_scores(scores)

    def test_validate_nli_scores_non_numeric(self) -> None:
        """Non-numeric scores raise ValueError."""
        scores = {"entailment": "high", "neutral": 0.2, "contradiction": 0.1}
        with pytest.raises(ValueError, match="must be a number"):
            _validate_nli_scores(scores)


class TestNLIService:
    """Tests for the NLI service with mocked CrossEncoder."""

    def setup_method(self) -> None:
        """Ensure model is unloaded before each test."""
        unload_model()

    def teardown_method(self) -> None:
        """Ensure model is unloaded after each test."""
        unload_model()

    def test_get_model_name(self) -> None:
        """Get model name returns correct value."""
        assert get_model_name() == _MODEL_NAME

    def test_get_model_revision(self) -> None:
        """Get model revision returns correct pinned revision."""
        assert get_model_revision() == _MODEL_REVISION

    def test_is_model_loaded_initially_false(self) -> None:
        """Model is not loaded initially."""
        assert is_model_loaded() is False

    @patch("framework.nli.CrossEncoder")
    def test_predict_nli_success(self, mock_ce_class: MagicMock) -> None:
        """Predict NLI returns validated scores with correct label mapping."""
        mock_model = MagicMock()
        # Mock logits for [contradiction, entailment, neutral] - actual model mapping
        # 0=contradiction, 1=entailment, 2=neutral
        mock_logits = np.array([[-1.0, 2.0, 0.5]], dtype=np.float32)
        mock_model.predict.return_value = mock_logits
        # Mock tokenizer for token count check
        mock_model.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        # Mock config with id2label
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.return_value = mock_model

        result = predict_nli("The system shall save data.", "The system must store data.")

        assert "entailment" in result
        assert "neutral" in result
        assert "contradiction" in result
        assert abs(sum(result.values()) - 1.0) < 0.01
        # With logits [-1.0, 2.0, 0.5], entailment (index 1) should be highest
        assert result["entailment"] > result["neutral"]
        assert result["entailment"] > result["contradiction"]
        mock_model.predict.assert_called_once()

    @patch("framework.nli.CrossEncoder")
    def test_predict_nli_strips_whitespace(self, mock_ce_class: MagicMock) -> None:
        """Predict NLI strips leading/trailing whitespace."""
        mock_model = MagicMock()
        mock_logits = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
        mock_model.predict.return_value = mock_logits
        mock_model.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.return_value = mock_model

        predict_nli("  Premise  ", "  Hypothesis  ")

        # Verify the model was called with stripped text
        call_args = mock_model.predict.call_args[0][0]
        assert call_args[0][0] == "Premise"
        assert call_args[0][1] == "Hypothesis"

    def test_predict_nli_empty_premise_raises(self) -> None:
        """Empty premise raises ValueError."""
        with pytest.raises(ValueError, match="Premise cannot be empty"):
            predict_nli("", "Hypothesis")

        with pytest.raises(ValueError, match="Premise cannot be empty"):
            predict_nli("   ", "Hypothesis")

    def test_predict_nli_empty_hypothesis_raises(self) -> None:
        """Empty hypothesis raises ValueError."""
        with pytest.raises(ValueError, match="Hypothesis cannot be empty"):
            predict_nli("Premise", "")

        with pytest.raises(ValueError, match="Hypothesis cannot be empty"):
            predict_nli("Premise", "   ")

    def test_predict_nli_non_string_raises(self) -> None:
        """Non-string inputs raise TypeError."""
        with pytest.raises(TypeError, match="Premise must be a string"):
            predict_nli(123, "Hypothesis")

        with pytest.raises(TypeError, match="Hypothesis must be a string"):
            predict_nli("Premise", 123)

    @patch("framework.nli.CrossEncoder")
    def test_predict_nli_batch_success(self, mock_ce_class: MagicMock) -> None:
        """Predict NLI batch returns list of validated scores with correct label mapping."""
        mock_model = MagicMock()
        # Mock logits for 3 pairs with actual model mapping:
        # 0=contradiction, 1=entailment, 2=neutral
        mock_logits = np.array(
            [
                [-1.0, 2.0, 0.5],  # entailment highest
                [0.5, -1.0, 2.0],  # neutral highest
                [2.0, 0.5, -1.0],  # contradiction highest
            ],
            dtype=np.float32,
        )
        mock_model.predict.return_value = mock_logits
        mock_model.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.return_value = mock_model

        pairs = [
            ("Premise 1", "Hypothesis 1"),
            ("Premise 2", "Hypothesis 2"),
            ("Premise 3", "Hypothesis 3"),
        ]
        results = predict_nli_batch(pairs)

        assert len(results) == 3
        for result in results:
            assert "entailment" in result
            assert "neutral" in result
            assert "contradiction" in result
            assert abs(sum(result.values()) - 1.0) < 0.01

        # Verify correct label mapping for each pair
        # Pair 0: entailment highest (index 1)
        assert results[0]["entailment"] > results[0]["neutral"]
        assert results[0]["entailment"] > results[0]["contradiction"]
        # Pair 1: neutral highest (index 2)
        assert results[1]["neutral"] > results[1]["entailment"]
        assert results[1]["neutral"] > results[1]["contradiction"]
        # Pair 2: contradiction highest (index 0)
        assert results[2]["contradiction"] > results[2]["entailment"]
        assert results[2]["contradiction"] > results[2]["neutral"]

    @patch("framework.nli.CrossEncoder")
    def test_predict_nli_batch_strips_whitespace(self, mock_ce_class: MagicMock) -> None:
        """Predict NLI batch strips whitespace from each pair."""
        mock_model = MagicMock()
        mock_logits = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
        mock_model.predict.return_value = mock_logits
        mock_model.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.return_value = mock_model

        pairs = [("  Premise  ", "  Hypothesis  ")]
        predict_nli_batch(pairs)

        call_args = mock_model.predict.call_args[0][0]
        assert call_args[0][0] == "Premise"
        assert call_args[0][1] == "Hypothesis"

    def test_predict_nli_batch_empty_list_raises(self) -> None:
        """Empty list raises ValueError."""
        with pytest.raises(ValueError, match="Pairs list cannot be empty"):
            predict_nli_batch([])

    def test_predict_nli_batch_non_list_raises(self) -> None:
        """Non-list input raises TypeError."""
        with pytest.raises(TypeError, match="Expected list of pairs"):
            predict_nli_batch("not a list")

    def test_predict_nli_batch_invalid_pair_raises(self) -> None:
        """Invalid pair in list raises TypeError/ValueError."""
        with pytest.raises(TypeError, match="Premise at index 0 must be a string"):
            predict_nli_batch([(123, "Hypothesis")])

        with pytest.raises(TypeError, match="Hypothesis at index 0 must be a string"):
            predict_nli_batch([("Premise", 123)])

        with pytest.raises(ValueError, match="Premise at index 0 cannot be empty"):
            predict_nli_batch([("", "Hypothesis")])

        with pytest.raises(ValueError, match="Hypothesis at index 0 cannot be empty"):
            predict_nli_batch([("Premise", "")])

    @patch("framework.nli.CrossEncoder")
    def test_model_reused_across_calls(self, mock_ce_class: MagicMock) -> None:
        """Model is reused across multiple predict calls."""
        mock_model = MagicMock()
        mock_logits = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
        mock_model.predict.return_value = mock_logits
        mock_model.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.return_value = mock_model

        predict_nli("Premise 1", "Hypothesis 1")
        predict_nli("Premise 2", "Hypothesis 2")
        predict_nli_batch([("Premise 3", "Hypothesis 3")])

        # CrossEncoder constructor should only be called once
        assert mock_ce_class.call_count == 1
        # But predict should be called 3 times
        assert mock_model.predict.call_count == 3

    @patch("framework.nli.CrossEncoder")
    def test_unload_model_allows_reload(self, mock_ce_class: MagicMock) -> None:
        """Unload model allows reloading on next call."""
        mock_model1 = MagicMock()
        mock_model2 = MagicMock()
        mock_logits = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
        mock_model1.predict.return_value = mock_logits
        mock_model2.predict.return_value = mock_logits
        mock_model1.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        mock_model2.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        mock_model1.config = MagicMock()
        mock_model1.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_model2.config = MagicMock()
        mock_model2.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.side_effect = [mock_model1, mock_model2]

        # First load
        predict_nli("Premise", "Hypothesis")
        assert mock_ce_class.call_count == 1

        # Unload
        unload_model()
        assert is_model_loaded() is False

        # Second load should create new model instance
        predict_nli("Premise", "Hypothesis")
        assert mock_ce_class.call_count == 2

    @patch("framework.nli.CrossEncoder")
    def test_model_load_failure_raises_clear_error(self, mock_ce_class: MagicMock) -> None:
        """Model load failure raises clear error with instructions."""
        mock_ce_class.side_effect = OSError("Model not found in cache")

        with pytest.raises(RuntimeError, match="Failed to load NLI model"):
            predict_nli("Premise", "Hypothesis")

        # Verify error message contains helpful instructions
        try:
            predict_nli("Premise", "Hypothesis")
        except RuntimeError as e:
            error_msg = str(e)
            assert _MODEL_NAME in error_msg
            assert "Hugging Face cache" in error_msg
            assert "Run model download during setup" in error_msg

    @patch("framework.nli.CrossEncoder")
    def test_predict_nli_exceeds_token_limit_raises(self, mock_ce_class: MagicMock) -> None:
        """Predict NLI rejects inputs exceeding token limit."""
        mock_model = MagicMock()
        mock_model.tokenizer.return_value = {"input_ids": list(range(600))}  # Exceeds 512
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.return_value = mock_model

        with pytest.raises(ValueError, match="exceeds model's maximum token limit"):
            predict_nli("Premise", "Hypothesis")

    @patch("framework.nli.CrossEncoder")
    def test_predict_nli_batch_exceeds_token_limit_raises(self, mock_ce_class: MagicMock) -> None:
        """Predict NLI batch rejects inputs exceeding token limit."""
        mock_model = MagicMock()
        # First pair is fine, second exceeds limit
        mock_model.tokenizer.side_effect = [
            {"input_ids": [1, 2, 3]},  # OK
            {"input_ids": list(range(600))},  # Exceeds 512
        ]
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.return_value = mock_model

        pairs = [
            ("Premise 1", "Hypothesis 1"),
            ("Premise 2", "Hypothesis 2"),
        ]
        with pytest.raises(ValueError, match="exceeds model's maximum token limit"):
            predict_nli_batch(pairs)

    @patch("framework.nli.CrossEncoder")
    def test_predict_nli_invalid_output_shape_raises(self, mock_ce_class: MagicMock) -> None:
        """Predict NLI raises error on unexpected output shape."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[1.0, 2.0]], dtype=np.float32)  # Wrong shape
        mock_model.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.return_value = mock_model

        with pytest.raises(ValueError, match="Unexpected model output shape"):
            predict_nli("Premise", "Hypothesis")

    @patch("framework.nli.CrossEncoder")
    def test_predict_nli_non_finite_logits_raises(self, mock_ce_class: MagicMock) -> None:
        """Predict NLI raises error on non-finite logits."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[np.inf, 1.0, 0.5]], dtype=np.float32)
        mock_model.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_ce_class.return_value = mock_model

        with pytest.raises(ValueError, match="non-finite logits"):
            predict_nli("Premise", "Hypothesis")

    @patch("framework.nli.CrossEncoder")
    def test_predict_nli_unexpected_label_mapping_raises(self, mock_ce_class: MagicMock) -> None:
        """Predict NLI raises error on unexpected label mapping."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
        mock_model.tokenizer.return_value = {"input_ids": [1, 2, 3, 4, 5]}
        mock_model.config = MagicMock()
        mock_model.config.id2label = {0: "foo", 1: "bar", 2: "baz"}  # Unexpected labels
        mock_ce_class.return_value = mock_model

        with pytest.raises(RuntimeError, match="Model label mapping missing required labels"):
            predict_nli("Premise", "Hypothesis")


class TestNLIModelLoadingErrors:
    """Tests for model loading error handling."""

    def setup_method(self) -> None:
        """Ensure model is unloaded before each test."""
        unload_model()

    def teardown_method(self) -> None:
        """Ensure model is unloaded after each test."""
        unload_model()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
