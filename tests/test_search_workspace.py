"""Exercise the unified search/submission flow without contacting DRES."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.bm25 import build_index
from src.competition_ui import CompetitionUI
from src.dense_store import connect as dense_connect, save_vectors, set_config
from src.dres_client import PreparedSubmission
from src.lexical_store import connect, save_caption
from src.search_service import SearchService, fuse_rankings


class SearchServiceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "artifacts").mkdir()
        self.index_dir = self.root / "data/indexes"
        self.index_dir.mkdir(parents=True)
        self.rows = [{"imageID": f"day1_Kitchen_08_00{i}", "file_path": f"Batch2/Batch2/08_00{i}.jpg",
                      "sha256": f"hash{i}"} for i in range(1, 4)]
        with (self.root / "artifacts/manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        with connect(self.root / "artifacts/lexical.sqlite") as db:
            for row, caption in zip(self.rows, ("red shirt", "blue stove", "red stove")):
                save_caption(db, row, caption)
            build_index(db, self.rows)
        db.close()
        self.vectors = np.array([[1, 0], [.99, .1], [0, 1]], dtype=np.float32)
        self.config = {"revision": "test", "inference_dtype": "float32", "dimension": 2}
        with dense_connect(self.root / "artifacts/dense.sqlite") as db:
            set_config(db, self.config)
            save_vectors(db, self.rows, self.vectors, 2)
        db.close()
        self.service = SearchService(self.root)

    def image_index(self):
        with (self.index_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image_id", "file_name", "image_path"])
            writer.writeheader()
            for i in range(1, 4):
                writer.writerow({"image_id": f"08_00{i}", "file_name": f"08_00{i}.jpg",
                                 "image_path": f"Z:/old-machine/08_00{i}.jpg"})
        for name in ("siglip", "dinov2"):
            np.save(self.index_dir / f"{name}_embeddings.npy", self.vectors)

    def test_bm25_is_readonly_and_does_not_load_a_model(self):
        with patch("src.search_service.Siglip2Encoder") as encoder:
            hits = self.service.search_text("red", branch="lexical")
        self.assertEqual({hit["imageID"] for hit in hits}, {self.rows[i]["imageID"] for i in (0, 2)})
        encoder.assert_not_called()
        self.assertIsNone(self.service._dense)

    def test_hybrid_and_dense_reuse_encoder_and_match_manifest(self):
        encoder = Mock()
        encoder.text_features.return_value = np.array([[1, 0]], dtype=np.float32)
        with patch("src.search_service.embedding_config", return_value=self.config), \
                patch("src.search_service.Siglip2Encoder", return_value=encoder) as factory:
            hits = self.service.search_text("red", top_k=2)
            dense_hits = self.service.search_text("red", branch="dense", top_k=1)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0]["imageID"], self.rows[0]["imageID"])
        self.assertEqual(dense_hits[0]["imageID"], self.rows[0]["imageID"])
        factory.assert_called_once()
        self.assertEqual(encoder.text_features.call_count, 2)

    def test_stale_caption_is_rejected(self):
        with connect(self.root / "artifacts/lexical.sqlite") as db:
            db.execute("UPDATE captions SET sha256='changed'")
        db.close()
        with self.assertRaisesRegex(ValueError, "BM25"):
            self.service.search_text("red", branch="lexical")

    def test_image_ids_paths_exclusion_and_reference_strategies(self):
        self.image_index()
        for strategy in ("mean_embedding", "per_reference_rrf"):
            hits = self.service.search_images(["08_001.jpg", self.rows[0]["imageID"]], top_k=2, strategy=strategy)
            self.assertEqual(len(hits), 2)
            self.assertNotIn(self.rows[0]["imageID"], [hit["imageID"] for hit in hits])
            for hit in hits:
                self.assertEqual(Path(hit["image_path"]), self.root / "data" / hit["file_path"])
        retriever = self.service._image_retriever
        self.service.search_images(["08_001", "08_002"], top_k=2)
        self.assertIs(self.service._image_retriever, retriever)

    def test_image_index_mismatch_and_nonfinite_vectors_are_rejected(self):
        self.image_index()
        np.save(self.index_dir / "siglip_embeddings.npy", np.ones((2, 2)))
        with self.assertRaisesRegex(ValueError, "vector"):
            self.service.search_images(["08_001"])
        matrix = self.vectors.copy()
        matrix[0, 0] = np.nan
        np.save(self.index_dir / "siglip_embeddings.npy", matrix)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.service.search_images(["08_001"])

    def test_empty_invalid_queries_and_unrecognized_references_are_rejected(self):
        for query in ("", "  "):
            with self.assertRaises(ValueError):
                self.service.search_text(query)
        for refs in ([], ["08_999"]):
            with self.assertRaises(ValueError):
                self.service.search_images(refs)
        with self.assertRaises(ValueError):
            self.service.search_images(["08_001"], strategy="typo")

    def test_rrf_keeps_branch_scores_and_rejects_conflicting_paths(self):
        a = dict(self.rows[0], bm25_score=-1)
        b = dict(self.rows[0], cosine_score=.9)
        hit = fuse_rankings([a], [b], {a["imageID"]: "caption"})[0]
        self.assertAlmostEqual(hit["rrf_score"], 2 / 61)
        self.assertEqual((hit["bm25_score"], hit["cosine_score"]), (-1, .9))
        with self.assertRaises(ValueError):
            fuse_rankings([a], [dict(b, file_path="wrong")], {})


class CompetitionUITests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = []
        for index in range(15):
            name = f"08_{index:03}.jpg"
            image = Image.new("RGB", (100, 60), "red")
            image.save(self.root / name)
            image.close()
            self.rows.append({"imageID": f"day1_Kitchen_08_{index:03}", "file_path": name})
        self.service = SimpleNamespace(root=self.root, data_root=self.root, rows=self.rows,
            rows_by_id={row["imageID"]: row for row in self.rows},
            search_text=Mock(return_value=self.rows), search_images=Mock(return_value=self.rows[1:]))
        self.client = Mock(base_url="https://example.test/api/v2", history_path=self.root / "history.jsonl")
        self.client.list_evaluations.return_value = [{"id": "eval-1", "name": "Practice", "status": "ACTIVE"}]
        self.client.current_task.return_value = {"taskType": "LSC Known-Item Search", "taskId": "kis-1", "name": "KIS01"}
        self.client.prepare.side_effect = lambda evaluation, label, kind, value: PreparedSubmission(
            evaluation, label, kind, json.dumps(self.client.current_task.return_value), value.strip())
        self.client.submit.return_value = {"http_status": 202, "submission": "INDETERMINATE", "state": "RECEIVED"}
        self.addCleanup(patch.stopall)
        patch("src.notebook_ui._display_evidence", Mock()).start()
        patch("src.competition_ui._display_evidence", Mock()).start()
        self.stdout = io.StringIO()
        patch("sys.stdout", self.stdout).start()
        self.ui = CompetitionUI(self.service, self.client)
        self.addCleanup(self.ui.close)

    def connect_task(self):
        self.ui.refresh_button.click()
        self.ui.evaluation.value = "eval-1"
        self.ui.task_button.click()

    def test_query_cards_pagination_and_multiple_reference_feedback(self):
        self.ui.query.value = "red shirt"
        self.ui.text_button.click()
        self.service.search_text.assert_called_once_with("red shirt", 20, "hybrid", None, translate_vi=True)
        self.assertEqual(len(self.ui.grid.children), 12)
        self.ui.grid.children[0].children[-1].children[0].click()
        self.assertEqual(self.ui.image_id.value, self.rows[0]["imageID"])
        self.ui.grid.children[0].children[-1].children[1].click()
        self.ui.grid.children[0].children[-1].children[1].click()
        self.ui.grid.children[1].children[-1].children[1].click()
        self.assertEqual(self.ui._reference_ids(), [row["imageID"] for row in self.rows[:2]])
        self.assertEqual(self.ui.search_tabs.selected_index, 1)
        self.ui.next_button.click()
        self.assertEqual(len(self.ui.grid.children), 3)
        self.ui.grid.children[0].children[-1].children[0].click()
        self.assertEqual(self.ui.image_id.value, self.rows[12]["imageID"])
        self.ui.image_button.click()
        self.service.search_images.assert_called_once_with([row["imageID"] for row in self.rows[:2]], 20, "mean_embedding")
        self.assertEqual(self.ui.image_id.value, "")
        self.client.submit.assert_not_called()

    def test_kis_requires_explicit_preview_and_submit_once(self):
        self.connect_task()
        self.ui._select(self.rows[0]["imageID"])
        self.ui.submit_button.click()
        self.client.submit.assert_not_called()
        self.ui.prepare_button.click()
        self.assertFalse(self.ui.submit_button.disabled)
        self.client.submit.assert_not_called()
        self.ui.submit_button.click()
        self.ui.submit_button.click()
        self.client.submit.assert_called_once()
        self.assertEqual(self.client.submit.call_args.args[0].value, self.rows[0]["imageID"])
        self.assertTrue(self.ui.submit_button.disabled)
        self.assertIn("đang chờ chấm", self.stdout.getvalue())

    def test_qa_answer_selection_and_task_changes_invalidate_preview(self):
        self.client.current_task.return_value = {"taskType": "LSC Question & Answer Text", "taskId": "qa-1", "name": "QA01"}
        self.connect_task()
        self.assertEqual(self.ui.kind.value, "QA")
        self.ui._select(self.rows[0]["imageID"])
        self.ui.answer.value = "red"
        self.ui.prepare_button.click()
        self.ui.answer.value = "blue"
        self.assertTrue(self.ui.submit_button.disabled)
        self.ui.prepare_button.click()
        self.ui._select(self.rows[1]["imageID"])
        self.assertEqual(self.ui.answer.value, "")
        self.assertTrue(self.ui.submit_button.disabled)
        self.ui.answer.value = "green"
        self.ui.prepare_button.click()
        self.ui.submit_button.click()
        prepared = self.client.submit.call_args.args[0]
        self.assertEqual((prepared.kind, prepared.value), ("QA", "green"))
        self.client.current_task.return_value = {"taskType": "LSC Question & Answer Text", "taskId": "qa-2", "name": "QA02"}
        self.ui.task_button.click()
        self.assertEqual(self.ui.task_label.value, "QA02")
        self.assertEqual(self.ui.answer.value, "")
        self.assertEqual(self.ui.image_id.value, "")

    def test_evaluation_change_and_failed_search_clear_stale_submission(self):
        self.connect_task()
        self.ui._select(self.rows[0]["imageID"])
        self.ui.prepare_button.click()
        self.ui.evaluation.value = ""
        self.assertTrue(self.ui.submit_button.disabled)
        self.assertEqual(self.ui.task_label.value, "")
        self.service.search_text.side_effect = ValueError("missing index")
        self.ui.text_button.click()
        self.assertIn("missing index", self.ui.search_status.value)
        self.assertFalse(self.ui.text_button.disabled)
        self.assertEqual(self.ui.grid.children, ())

    def test_type_only_task_refresh_clears_manual_answer(self):
        self.client.current_task.return_value = {"taskType": "LSC Question & Answer Text"}
        self.connect_task()
        self.ui.task_label.value = "QA01"
        self.ui.answer.value = "red"
        self.ui.task_button.click()
        self.assertEqual(self.ui.task_label.value, "")
        self.assertEqual(self.ui.answer.value, "")

    def test_login_clears_password_and_failed_login_cannot_use_old_session(self):
        self.connect_task()
        self.ui.password.value = "private-password"
        new_client = Mock()
        new_client.login.side_effect = ValueError("Login failed")
        with patch("src.competition_ui.DresClient", return_value=new_client):
            self.ui.login_button.click()
        self.assertEqual(self.ui.password.value, "")
        self.assertEqual(self.ui.evaluation.value, "")
        self.assertTrue(self.ui.submit_button.disabled)
        self.assertIs(self.ui.client, new_client)
        self.assertNotIn("private-password", self.ui.login_status.value)
        self.client.submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
