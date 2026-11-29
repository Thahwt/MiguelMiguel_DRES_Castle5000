"""Excluded test cards must not consume top K or shift metadata/vector alignment."""

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import test_search_workspace as workspace_fixtures
from src.bm25 import search as bm25_search
from src.dense_store import search as dense_search
from src.image_exclusions import load_excluded_ids
from src.lexical_store import connect
from src.search_service import SearchService


class ImageExclusionTests(unittest.TestCase):
    def setUp(self):
        workspace_fixtures.SearchServiceTests.setUp(self)
        self.config_path = self.root / "configs/excluded_images.json"
        self.config_path.parent.mkdir()
        self.config = {"schema_version": 1, "enabled": True, "images": [
            {"imageID": self.rows[0]["imageID"], "sha256": self.rows[0]["sha256"], "reason": "test_pattern"}]}
        self.write_config()
        self.service = SearchService(self.root)
        self.excluded = {self.rows[0]["imageID"]}

    def write_config(self):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")

    def test_config_is_hash_checked_and_can_be_disabled_or_absent(self):
        self.assertEqual(load_excluded_ids(self.config_path, self.rows), self.excluded)
        self.config["enabled"] = False
        self.write_config()
        self.assertEqual(load_excluded_ids(self.config_path, self.rows), set())
        self.assertEqual(load_excluded_ids(self.root / "absent.json"), set())
        self.assertEqual(len(SearchService(self.root).rows), 3)

    def test_stale_duplicate_and_malformed_config_are_rejected(self):
        self.config["images"][0]["sha256"] = "stale"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "manifest"):
            SearchService(self.root)
        self.config["images"][0]["sha256"] = self.rows[0]["sha256"]
        self.config["images"].append(dict(self.config["images"][0]))
        self.write_config()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_excluded_ids(self.config_path)
        self.config_path.write_text("not JSON", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exclusions"):
            load_excluded_ids(self.config_path)

    def test_bm25_excludes_before_limit_and_backfills_results(self):
        with connect(self.root / "artifacts/lexical.sqlite") as db:
            hits = bm25_search(db, "red blue shirt stove", top_k=2, excluded_ids=self.excluded)
        db.close()
        self.assertEqual({h["imageID"] for h in hits}, {r["imageID"] for r in self.rows[1:]})
        hits = self.service.search_text("red blue shirt stove", branch="lexical", top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertFalse(self.excluded & {h["imageID"] for h in hits})

    def test_dense_and_hybrid_keep_original_vectors_and_full_eligible_top_k(self):
        encoder = Mock()
        encoder.text_features.return_value = np.array([[1, 0]], dtype=np.float32)
        with patch("src.search_service.embedding_config", return_value=self.config_for_vectors), \
                patch("src.search_service.Siglip2Encoder", return_value=encoder):
            for branch in ("dense", "hybrid"):
                hits = self.service.search_text("red blue shirt stove", branch=branch, top_k=2)
                self.assertEqual({h["imageID"] for h in hits}, {r["imageID"] for r in self.rows[1:]})
        self.assertEqual(self.service._dense[2].shape, (3, 2))
        self.assertEqual(len(self.service.rows), 3)

    @property
    def config_for_vectors(self):
        return {"revision": "test", "inference_dtype": "float32", "dimension": 2}

    def test_image_search_filters_each_strategy_without_shifting_rows(self):
        workspace_fixtures.SearchServiceTests.image_index(self)
        for strategy in ("mean_embedding", "per_reference_rrf"):
            hits = self.service.search_images(["08_002"], top_k=2, strategy=strategy)
            self.assertEqual([h["imageID"] for h in hits], [self.rows[2]["imageID"]])
            self.assertEqual(hits[0]["file_path"], self.rows[2]["file_path"])
            expected_score = float(self.vectors[1, 1] / np.linalg.norm(self.vectors[1]))
            self.assertAlmostEqual(hits[0]["siglip_score"], expected_score, places=6)
        self.assertEqual(self.service._image_retriever.siglip_embeddings.shape, (3, 2))
        self.assertEqual(len(self.service._image_retriever.metadata), 3)

    def test_excluded_references_and_qa_images_are_rejected_before_loading_models(self):
        self.service._qa_suggester = Mock()
        with self.assertRaisesRegex(ValueError, "test pattern"):
            self.service.search_images(["08_001.jpg"])
        with self.assertRaisesRegex(ValueError, "test pattern"):
            self.service.suggest_answer("How many?", self.rows[0]["imageID"])
        self.service._qa_suggester.suggest.assert_not_called()
        self.assertIsNone(self.service._image_retriever)

    def test_shared_search_defaults_protect_older_notebooks(self):
        with connect(self.root / "artifacts/lexical.sqlite") as db:
            with patch("src.bm25.load_excluded_ids", return_value=self.excluded):
                hits = bm25_search(db, "red blue shirt stove", top_k=2)
        db.close()
        self.assertEqual(len(hits), 2)
        self.assertFalse(self.excluded & {h["imageID"] for h in hits})
        with patch("src.dense_store.load_excluded_ids", return_value=self.excluded):
            hits = dense_search(self.rows, self.vectors, np.array([1, 0]), top_k=2)
        self.assertEqual([h["imageID"] for h in hits], [r["imageID"] for r in self.rows[1:]])
        workspace_fixtures.SearchServiceTests.image_index(self)
        import pandas as pd
        from src.image2image import ImageToImageRetriever

        with patch("src.image2image.load_excluded_ids", return_value=self.excluded):
            retriever = ImageToImageRetriever(pd.read_csv(self.index_dir / "metadata.csv"), self.vectors, self.vectors)
        self.assertEqual([h["image_id"] for h in retriever.retrieve("08_002", top_k=2)], ["08_003"])
        with self.assertRaisesRegex(ValueError, "excluded"):
            retriever.retrieve("08_001", top_k=2)


class ExcludedSubmissionUITests(unittest.TestCase):
    setUp = workspace_fixtures.CompetitionUITests.setUp

    def test_manual_test_card_id_cannot_be_prepared_for_kis(self):
        self.service.excluded_ids = {self.rows[0]["imageID"]}
        self.ui.image_id.value = self.rows[0]["imageID"]
        self.ui.prepare_button.click()
        self.client.prepare.assert_not_called()
        self.client.submit.assert_not_called()
        self.assertTrue(self.ui.submit_button.disabled)


if __name__ == "__main__":
    unittest.main()
