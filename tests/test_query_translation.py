"""Verify translation, query routing and editable UI previews without a live LLM."""

import json
import unicodedata
import unittest
from unittest.mock import Mock, patch

import numpy as np
import requests

from src.query_translation import OllamaQueryTranslator, TranslationError
import test_search_workspace as workspace_fixtures


def response(translation="a man wearing a red shirt next to a refrigerator", **extra):
    result = Mock(status_code=200)
    result.json.return_value = {"done": True, "done_reason": "stop",
                               "message": {"content": json.dumps({"translation": translation})}, **extra}
    return result


class QueryTranslatorTests(unittest.TestCase):
    def setUp(self):
        self.http = Mock()
        self.http.post.return_value = response()
        self.translator = OllamaQueryTranslator(session=self.http)

    def test_local_request_preserves_query_and_caches_normalized_text(self):
        original = "Người đàn ông mặc áo đỏ cạnh tủ lạnh"
        expected = "a man wearing a red shirt next to a refrigerator"
        self.assertEqual(self.translator.translate(original), expected)
        self.assertEqual(self.translator.translate(" " + unicodedata.normalize("NFD", original) + " "), expected)
        self.http.post.assert_called_once()
        args, kwargs = self.http.post.call_args
        self.assertEqual(args[0], "http://127.0.0.1:11434/api/chat")
        payload = kwargs["json"]
        self.assertEqual(payload["messages"][1]["content"], original)
        self.assertEqual(payload["options"]["num_gpu"], 0)
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["format"], "json")
        self.assertFalse(kwargs["allow_redirects"])

    def test_invalid_input_does_not_call_the_model(self):
        for query in ("", "   ", "a" * 1501):
            with self.assertRaises(ValueError):
                self.translator.translate(query)
        self.http.post.assert_not_called()

    def test_local_session_does_not_use_environment_proxies(self):
        translator = OllamaQueryTranslator()
        self.addCleanup(translator.http.close)
        self.assertFalse(translator.http.trust_env)

    def test_failure_is_actionable_and_does_not_poison_cache(self):
        self.http.post.side_effect = [requests.ConnectionError(), response("a red shirt")]
        with self.assertRaisesRegex(TranslationError, "Ollama"):
            self.translator.translate("áo đỏ")
        self.assertEqual(self.translator.translate("áo đỏ"), "a red shirt")
        self.assertEqual(self.http.post.call_count, 2)

    def test_bad_and_truncated_responses_are_not_used_as_queries(self):
        invalid = [response(""), response(3), response(done=False), response(done_reason="length")]
        malformed = response()
        malformed.json.return_value["message"]["content"] = "not JSON"
        invalid.append(malformed)
        for item in invalid:
            self.http.post.return_value = item
            with self.assertRaises(TranslationError):
                self.translator.translate("áo đỏ")
        self.http.post.return_value = Mock(status_code=404)
        with self.assertRaisesRegex(TranslationError, "qwen2.5:3b"):
            self.translator.translate("áo đỏ")


class TranslatedSearchTests(unittest.TestCase):
    # Reuse the existing real SQLite fixtures without inheriting their test methods.
    setUp = workspace_fixtures.SearchServiceTests.setUp

    def test_vietnamese_is_translated_before_real_bm25(self):
        self.service._translator = Mock()
        self.service._translator.translate.return_value = "red shirt"
        hits = self.service.search_text("người mặc áo đỏ", branch="lexical", translate_vi=True)
        self.service._translator.translate.assert_called_once_with("người mặc áo đỏ")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["imageID"], self.rows[0]["imageID"])
        self.assertEqual(self.service.last_text_query["lexical_query"], "red shirt")

    def test_hybrid_uses_translated_bm25_but_original_dense_query(self):
        self.service._translator = Mock()
        self.service._translator.translate.return_value = "red shirt"
        encoder = Mock()
        encoder.text_features.return_value = np.array([[1, 0]], dtype=np.float32)
        with patch("src.search_service.embedding_config", return_value=self.config), \
                patch("src.search_service.Siglip2Encoder", return_value=encoder):
            hits = self.service.search_text("người mặc áo đỏ", translate_vi=True)
        encoder.text_features.assert_called_once_with(["người mặc áo đỏ"])
        self.assertTrue(hits)
        self.assertTrue(self.service.last_text_query["translated"])

    def test_manual_english_and_dense_only_bypass_translation(self):
        self.service._translator = Mock()
        self.service._translator.translate.side_effect = AssertionError("Should not translate")
        self.service.search_text("người mặc áo đỏ", branch="lexical", lexical_query="blue stove", translate_vi=True)
        self.assertEqual(self.service.last_text_query["lexical_query"], "blue stove")
        self.service.search_text("red shirt", branch="lexical", translate_vi=False)
        encoder = Mock()
        encoder.text_features.return_value = np.array([[1, 0]], dtype=np.float32)
        with patch("src.search_service.embedding_config", return_value=self.config), \
                patch("src.search_service.Siglip2Encoder", return_value=encoder):
            self.service.search_text("người mặc áo đỏ", branch="dense", translate_vi=True)
        self.service._translator.translate.assert_not_called()

    def test_translation_failure_stops_search_instead_of_using_untranslated_bm25(self):
        self.service._translator = Mock()
        self.service._translator.translate.side_effect = TranslationError("Ollama unavailable")
        with patch("src.search_service.bm25_search") as search:
            with self.assertRaises(TranslationError):
                self.service.search_text("áo đỏ", branch="lexical", translate_vi=True)
        search.assert_not_called()


class TranslationUITests(unittest.TestCase):
    setUp = workspace_fixtures.CompetitionUITests.setUp

    def test_preview_is_editable_and_generated_text_is_cleared_when_query_changes(self):
        self.service.translate_query = Mock(return_value="a red shirt")
        self.ui.query.value = "áo đỏ"
        self.ui.translate_button.click()
        self.assertEqual(self.ui.lexical_query.value, "a red shirt")
        self.assertIn("a red shirt", self.ui.translation_preview.value)
        self.ui.query.value = "áo xanh"
        self.assertEqual(self.ui.lexical_query.value, "")
        self.ui.lexical_query.value = "blue shirt"
        self.ui.text_button.click()
        self.service.search_text.assert_called_once_with("áo xanh", 20, "hybrid", "blue shirt", translate_vi=True)

    def test_auto_translation_after_search_is_visible_and_disabled_for_dense(self):
        self.service.last_text_query = {"query": "áo đỏ", "lexical_query": "red shirt", "translated": True}
        self.ui.query.value = "áo đỏ"
        self.ui.text_button.click()
        self.assertEqual(self.ui.lexical_query.value, "red shirt")
        self.ui.translate_vi.value = False
        self.assertEqual(self.ui.lexical_query.value, "")
        self.assertTrue(self.ui.translate_button.disabled)
        self.ui.translate_vi.value = True
        self.ui.branch.value = "dense"
        self.assertTrue(self.ui.translate_button.disabled)

    def test_error_is_visible_and_does_not_overwrite_manual_query(self):
        self.service.translate_query = Mock(side_effect=TranslationError("Ollama unavailable"))
        self.ui.query.value = "áo đỏ"
        self.ui.lexical_query.value = "red shirt"
        self.ui.translate_button.click()
        self.assertIn("Ollama unavailable", self.ui.translation_preview.value)
        self.assertEqual(self.ui.lexical_query.value, "red shirt")
        self.assertFalse(self.ui.text_button.disabled)


if __name__ == "__main__":
    unittest.main()
