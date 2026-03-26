"""
Tests for endpoints.py

Covers:
- _hf_headers: raises RuntimeError when HF_API_KEY is absent
- hf_chat_completion: timeout, connection error, HTTP error, missing key, success
- hf_rerank: score count mismatch, missing key, success, zero-length input
- claude_chat_completion: missing key early-exit, timeout, auth error, success
"""
from unittest.mock import patch, MagicMock

import pytest
import requests
import anthropic

import endpoints
from endpoints import (
    _hf_headers,
    hf_chat_completion,
    hf_rerank,
    claude_chat_completion,
    _USER_ERROR_MSG,
)


# ── _hf_headers ───────────────────────────────────────────────────────────────

class TestHfHeaders:
    def test_raises_when_key_absent(self):
        with patch.object(endpoints, "_HF_API_KEY", None):
            with pytest.raises(RuntimeError, match="HF_API_KEY"):
                _hf_headers()

    def test_returns_correct_header_when_key_present(self):
        with patch.object(endpoints, "_HF_API_KEY", "test-key-abc"):
            headers = _hf_headers()
        assert headers["Authorization"] == "Bearer test-key-abc"
        assert headers["Content-Type"] == "application/json"


# ── hf_chat_completion ────────────────────────────────────────────────────────

class TestHfChatCompletion:
    _messages = [{"role": "user", "content": "テスト"}]

    def _mock_response(self, content: str) -> MagicMock:
        mock = MagicMock()
        mock.json.return_value = {
            "choices": [{"message": {"content": content}}]
        }
        return mock

    def test_missing_hf_key_returns_error_message(self):
        with patch.object(endpoints, "_HF_API_KEY", None):
            result = hf_chat_completion(self._messages)
        assert result["message"]["content"] == _USER_ERROR_MSG

    def test_timeout_returns_error_message(self):
        with patch.object(endpoints, "_HF_API_KEY", "key"), \
             patch("endpoints.requests.post", side_effect=requests.exceptions.Timeout()):
            result = hf_chat_completion(self._messages)
        assert result["message"]["content"] == _USER_ERROR_MSG

    def test_connection_error_returns_error_message(self):
        with patch.object(endpoints, "_HF_API_KEY", "key"), \
             patch("endpoints.requests.post", side_effect=requests.exceptions.ConnectionError()):
            result = hf_chat_completion(self._messages)
        assert result["message"]["content"] == _USER_ERROR_MSG

    def test_http_error_returns_error_message(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 503
        with patch.object(endpoints, "_HF_API_KEY", "key"), \
             patch("endpoints.requests.post", side_effect=requests.exceptions.HTTPError(response=mock_resp)):
            result = hf_chat_completion(self._messages)
        assert result["message"]["content"] == _USER_ERROR_MSG

    def test_successful_response_returned(self):
        with patch.object(endpoints, "_HF_API_KEY", "key"), \
             patch("endpoints.requests.post", return_value=self._mock_response("回答です")):
            result = hf_chat_completion(self._messages)
        assert result["message"]["content"] == "回答です"

    def test_no_str_e_in_error_response(self):
        """Error messages must never contain str(e) or stack details."""
        with patch.object(endpoints, "_HF_API_KEY", "key"), \
             patch("endpoints.requests.post", side_effect=requests.exceptions.ConnectionError("secret host:1234")):
            result = hf_chat_completion(self._messages)
        assert "secret" not in result["message"]["content"]
        assert "1234" not in result["message"]["content"]


# ── hf_rerank ─────────────────────────────────────────────────────────────────

class TestHfRerank:
    _query = "テスト"
    _docs = ["doc1", "doc2", "doc3"]

    def test_empty_documents_returns_empty(self):
        assert hf_rerank(self._query, []) == []

    def test_missing_hf_key_returns_zeros(self):
        with patch.object(endpoints, "_HF_API_KEY", None):
            result = hf_rerank(self._query, self._docs)
        assert result == [0.0, 0.0, 0.0]

    def test_score_count_mismatch_returns_zeros(self):
        """If the API returns fewer scores than documents, all default to 0.0."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = [0.9, 0.8]   # only 2 scores for 3 docs
        with patch.object(endpoints, "_HF_API_KEY", "key"), \
             patch("endpoints.requests.post", return_value=mock_resp):
            result = hf_rerank(self._query, self._docs)
        assert result == [0.0, 0.0, 0.0]

    def test_successful_scores_returned(self):
        mock_resp = MagicMock()
        mock_resp.json.return_value = [0.9, 0.5, 0.1]
        with patch.object(endpoints, "_HF_API_KEY", "key"), \
             patch("endpoints.requests.post", return_value=mock_resp):
            result = hf_rerank(self._query, self._docs)
        assert result == pytest.approx([0.9, 0.5, 0.1])

    def test_dict_score_format_parsed(self):
        mock_resp = MagicMock()
        mock_resp.json.return_value = [
            {"label": "LABEL_0", "score": 0.95},
            {"label": "LABEL_0", "score": 0.40},
            {"label": "LABEL_0", "score": 0.12},
        ]
        with patch.object(endpoints, "_HF_API_KEY", "key"), \
             patch("endpoints.requests.post", return_value=mock_resp):
            result = hf_rerank(self._query, self._docs)
        assert result == pytest.approx([0.95, 0.40, 0.12])

    def test_timeout_returns_zeros(self):
        with patch.object(endpoints, "_HF_API_KEY", "key"), \
             patch("endpoints.requests.post", side_effect=requests.exceptions.Timeout()):
            result = hf_rerank(self._query, self._docs)
        assert result == [0.0, 0.0, 0.0]


# ── claude_chat_completion ────────────────────────────────────────────────────

class TestClaudeChatCompletion:
    _messages = [
        {"role": "system", "content": "あなたはアシスタントです。"},
        {"role": "user", "content": "質問です"},
    ]

    def test_missing_api_key_returns_error_message(self):
        with patch.dict("os.environ", {}, clear=True):
            result = claude_chat_completion(self._messages)
        assert result["message"]["content"] == _USER_ERROR_MSG

    def test_timeout_returns_error_message(self):
        with patch("endpoints.os.getenv", return_value="fake-key"), \
             patch("endpoints.anthropic.Anthropic") as mock_client:
            mock_client.return_value.messages.create.side_effect = (
                anthropic.APITimeoutError(request=MagicMock())
            )
            result = claude_chat_completion(self._messages)
        assert result["message"]["content"] == _USER_ERROR_MSG

    def test_auth_error_returns_error_message(self):
        with patch("endpoints.os.getenv", return_value="bad-key"), \
             patch("endpoints.anthropic.Anthropic") as mock_client:
            mock_client.return_value.messages.create.side_effect = (
                anthropic.AuthenticationError(
                    message="auth", response=MagicMock(), body={}
                )
            )
            result = claude_chat_completion(self._messages)
        assert result["message"]["content"] == _USER_ERROR_MSG

    def test_successful_response_returned(self):
        mock_content = MagicMock()
        mock_content.text = "テストの回答です。"
        mock_response = MagicMock()
        mock_response.content = [mock_content]

        with patch("endpoints.os.getenv", return_value="real-key"), \
             patch("endpoints.anthropic.Anthropic") as mock_client:
            mock_client.return_value.messages.create.return_value = mock_response
            result = claude_chat_completion(self._messages)
        assert result["message"]["content"] == "テストの回答です。"

    def test_no_str_e_in_error_response(self):
        with patch("endpoints.os.getenv", return_value="key"), \
             patch("endpoints.anthropic.Anthropic") as mock_client:
            mock_client.return_value.messages.create.side_effect = (
                anthropic.APIConnectionError(
                    message="connection refused to internal-host:9999",
                    request=MagicMock(),
                )
            )
            result = claude_chat_completion(self._messages)
        assert "internal-host" not in result["message"]["content"]
        assert "9999" not in result["message"]["content"]
