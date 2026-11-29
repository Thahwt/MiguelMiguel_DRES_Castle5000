"""Durable ranks, isolated exam sessions and evaluation against teacher-provided IDs."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.search_history import (
    SearchHistory, evaluate_searches, flatten_results, parse_ground_truth_csv, records_csv,
)


def hits(*ids):
    return [{"imageID": value, "file_path": value + ".jpg", "rrf_score": 1 / (60 + i)}
            for i, value in enumerate(ids, 1)]


class SearchHistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "history.sqlite"
        self.history = SearchHistory(self.path)
        self.session = self.history.create_session("Practice")

    def save(self, query="person", ids=("08_001", "08_002", "08_003"), task="KIS01", top_k=100):
        key = self.history.start_search(self.session, task, "text", query=query, top_k=top_k,
            question="Where is the person?", parameters={"branch": "hybrid", "translate_vi": True})
        self.history.finish_search(key, hits(*ids), .25, "a person")
        return key

    def test_ranked_results_and_original_translation_survive_reopen(self):
        ids = tuple(f"08_{i:03}" for i in range(1, 26))
        key = self.save(query="người mặc áo đỏ", ids=ids)
        record = SearchHistory(self.path).searches(self.session)[0]
        self.assertEqual(record["id"], key)
        self.assertEqual(record["query"], "người mặc áo đỏ")
        self.assertEqual(record["actual_lexical_query"], "a person")
        self.assertEqual([r["rank"] for r in record["results"]], list(range(1, 26)))
        self.assertEqual(record["results"][24]["imageID"], "day1_Kitchen_08_025")

    def test_running_failed_and_empty_searches_remain_distinguishable(self):
        running = self.history.start_search(self.session, "", "text", query="unfinished")
        failed = self.history.start_search(self.session, "KIS01", "text", query="invalid")
        self.history.fail_search(failed, ValueError("private-password session=private-token"))
        self.save(ids=())
        records = self.history.searches(self.session)
        self.assertEqual([r["status"] for r in records], ["RUNNING", "ERROR", "OK"])
        self.assertEqual(records[1]["error_type"], "ValueError")
        self.assertEqual(records[2]["results"], [])
        self.assertEqual(records[0]["id"], running)
        self.assertNotIn("private-token", json.dumps(records))

    def test_only_search_fields_are_stored_and_duplicate_rank_ids_are_rejected(self):
        key = self.history.start_search(self.session, "KIS01", "text", query="red",
            parameters={"branch": "lexical", "password": "secret", "session": "private"})
        self.history.finish_search(key, [dict(hits("08_001")[0], password="secret")], .1)
        text = json.dumps(self.history.searches(self.session))
        self.assertNotIn("secret", text)
        self.assertNotIn("private", text)
        duplicate = self.history.start_search(self.session, "KIS01", "text")
        with self.assertRaises(ValueError):
            self.history.finish_search(duplicate, hits("08_001", "08_001.jpg"), .1)
        self.assertEqual(self.history.searches(self.session)[1]["status"], "RUNNING")

    def test_task_tag_edits_do_not_rewrite_rankings_or_original_tag(self):
        key = self.save(task="")
        before = self.history.searches(self.session)[0]["results"]
        self.history.tag_search(self.session, key, "KIS02")
        record = self.history.searches(self.session)[0]
        self.assertEqual(record["task_label"], "KIS02")
        self.assertEqual(record["original_task_label"], "")
        self.assertEqual(record["results"], before)
        other = self.history.create_session("Other exam")
        with self.assertRaises(ValueError):
            self.history.tag_search(other, key, "Wrong session")

    def test_sessions_and_ground_truth_updates_are_isolated(self):
        self.save()
        other = self.history.create_session("Final exam")
        self.history.save_ground_truth(self.session, {"KIS01": {"08_001"}, "KIS02": {"08_003"}})
        self.history.save_ground_truth(other, {"KIS01": {"08_002"}})
        self.history.save_ground_truth(self.session, {"KIS01": {"08_004"}})
        self.assertEqual(self.history.searches(other), [])
        self.assertEqual(self.history.ground_truth(other)["KIS01"], {"day1_Kitchen_08_002"})
        self.assertEqual(self.history.ground_truth(self.session)["KIS02"], {"day1_Kitchen_08_003"})

    def test_csv_preserves_leading_zeros_multiple_answers_and_rejects_wrong_session(self):
        text = "\ufefftask_label,imageID\nKIS01,08_00102.jpg\nKIS01,day1_Kitchen_08_102\n"
        truth = parse_ground_truth_csv(text)
        self.assertEqual(truth["KIS01"], {"day1_Kitchen_08_00102", "day1_Kitchen_08_102"})
        for bad in ("imageID\n08_1", "task_label,imageID\n,08_001", "task_label,imageID\nKIS01,nope"):
            with self.assertRaises(ValueError):
                parse_ground_truth_csv(bad)
        with self.assertRaises(ValueError):
            parse_ground_truth_csv("task_label,imageID,session_id\nKIS01,08_001,other", self.session)

    def test_best_rank_per_query_and_task_are_different_and_recall_uses_all_correct_ids(self):
        first = self.save(query="first", ids=("08_009", "08_001", "08_008"), top_k=3)
        best = self.save(query="second", ids=("08_003", "08_001"), top_k=3)
        self.save(query="miss", ids=("08_007",), top_k=3)
        self.history.save_ground_truth(self.session, {"KIS01": {"08_001", "08_003"}, "KIS02": {"08_010"}})
        report = evaluate_searches(self.history.searches(self.session), self.history.ground_truth(self.session), (1, 3, 5))
        self.assertEqual([r["best_rank"] for r in report["per_search"]], [2, 1, None])
        self.assertEqual(report["per_search"][0]["search_id"], first)
        task = report["per_task"][0]
        self.assertEqual((task["best_rank"], task["best_search_id"]), (1, best))
        self.assertEqual(task["recall@1"], .5)
        self.assertEqual(task["recall@3"], 1)
        self.assertIsNone(task["hit@5"])
        self.assertEqual(report["tasks_without_search"], 1)
        self.assertEqual(report["mrr_logged"], .5)
        self.assertEqual(report["metrics"][2]["eligible_tasks"], 0)

    def test_failed_searches_are_not_scored_and_two_exam_sessions_cannot_be_mixed(self):
        self.save(ids=())
        other = self.history.create_session("Other")
        key = self.history.start_search(other, "KIS01", "text")
        self.history.fail_search(key, RuntimeError("failed"))
        with self.assertRaises(ValueError):
            evaluate_searches(self.history.searches(self.session) + self.history.searches(other), {"KIS01": {"08_001"}})
        report = evaluate_searches(self.history.searches(self.session), {"KIS01": {"08_001"}})
        self.assertEqual(report["per_search"][0]["reciprocal_rank"], 0)

    def test_export_contains_all_ranks_and_zero_result_searches(self):
        self.save(ids=("08_001", "08_002"))
        self.save(ids=())
        data = records_csv(flatten_results(self.history.searches(self.session)))
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["rank"], "2")
        self.assertEqual(rows[2]["imageID"], "")

    def test_reused_task_names_across_dres_evaluations_are_not_silently_merged(self):
        for evaluation in ("practice", "final"):
            key = self.history.start_search(self.session, "KIS01", "text", evaluation_id=evaluation)
            self.history.finish_search(key, hits("08_001"), .1)
        with self.assertRaisesRegex(ValueError, "DRES"):
            evaluate_searches(self.history.searches(self.session), {"KIS01": {"08_001"}})

    def test_reset_only_selected_session_and_backup_retains_previous_data(self):
        self.save()
        self.history.save_ground_truth(self.session, {"KIS01": {"08_001"}})
        other = self.history.create_session("Exam")
        key = self.history.start_search(other, "KIS01", "text", query="exam")
        self.history.finish_search(key, hits("08_002"), .1)
        backup_path = self.history.reset_session(self.session)
        self.assertEqual(self.history.searches(self.session), [])
        self.assertEqual(self.history.ground_truth(self.session), {})
        self.assertEqual(len(self.history.searches(other)), 1)
        self.assertEqual(len(self.history.sessions()), 2)
        backup = SearchHistory(backup_path)
        self.assertEqual(len(backup.searches(self.session)), 1)
        self.assertEqual(backup.ground_truth(self.session)["KIS01"], {"day1_Kitchen_08_001"})

    def test_backup_failure_keeps_existing_log(self):
        from unittest.mock import patch

        self.save()
        with patch("src.search_history.Path.open", side_effect=OSError("Backup unavailable")):
            with self.assertRaises(OSError):
                self.history.reset_session(self.session)
        self.assertEqual(len(self.history.searches(self.session)), 1)


if __name__ == "__main__":
    unittest.main()
