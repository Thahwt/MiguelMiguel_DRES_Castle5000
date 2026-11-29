"""Run actual Streamlit reruns using AppTest and fake model/DRES backends."""

import importlib.util
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from src.dres_client import DEFAULT_URL, PreparedSubmission, to_item_name
from src.search_history import SearchHistory


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Install streamlit for AppTest")
class StreamlitUITests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        import src.streamlit_ui as ui

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = []
        for i in range(15):
            name = f"08_{i:03}.jpg"
            with Image.new("RGB", (100, 60), "red") as image:
                image.save(self.root / name)
            self.rows.append({"imageID": to_item_name(name), "file_path": name})
        self.service = SimpleNamespace(root=self.root, data_root=self.root, rows=self.rows,
            rows_by_id={r["imageID"]: r for r in self.rows}, excluded_ids=set(), last_text_query=None)
        self.service.require_searchable = lambda value: to_item_name(value)
        self.hits = [dict(r, rrf_score=.03) for r in self.rows]
        def search(query, top_k, branch, lexical_query, translate_vi=False):
            self.service.last_text_query = {"lexical_query": lexical_query or "red shirt"}
            return self.hits[:top_k]
        self.service.search_text = Mock(side_effect=search)
        self.service.search_images = Mock(return_value=self.hits)
        self.service.translate_query = Mock(return_value="red shirt")
        self.service.suggest_answer = Mock(return_value={"answerable": True, "answer": "4", "evidence": "Four visible people."})
        self.runtime = SimpleNamespace(service=self.service, lock=threading.RLock(), fingerprint="fixture-gallery")
        self.client = Mock(base_url=DEFAULT_URL, history_path=self.root / "dres_history.jsonl")
        self.client.list_evaluations.return_value = [{"id": "eval-1", "name": "Practice", "status": "ACTIVE"}]
        self.client.current_task.return_value = {"taskType": "LSC Known-Item Search", "taskId": "kis-1", "name": "KIS01"}
        self.client.prepare.side_effect = lambda evaluation, label, kind, value: PreparedSubmission(
            evaluation, label, kind, '{"taskId":"kis-1"}', to_item_name(value) if kind == "KIS" else value)
        self.client.submit.return_value = {"http_status": 202, "submission": "INDETERMINATE", "state": "RECEIVED"}
        self.addCleanup(patch.stopall)
        patch.object(ui, "get_runtime", return_value=self.runtime).start()
        patch.object(ui, "DresClient", return_value=self.client).start()
        patch.dict("os.environ", {"DRES_PROJECT_ROOT": str(self.root)}).start()
        self.AppTest = AppTest
        self.entry = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        self.app = AppTest.from_file(str(self.entry), default_timeout=15).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.checkbox(key="record_searches").value)
        self.app.checkbox(key="record_searches").check().run()

    def click(self, label):
        button = next(b for b in self.app.button if b.label == label)
        button.click().run()
        self.assertFalse(self.app.exception)

    def history(self):
        return SearchHistory(self.root / "artifacts/search_history.sqlite")

    def search(self):
        self.app.text_input(key="task_label").set_value("KIS01")
        self.app.text_area(key="text_query").set_value("người mặc áo đỏ")
        self.app.button(key="search").click().run()
        self.assertFalse(self.app.exception)

    def test_search_logs_full_results_once_and_pagination_does_not_search_again(self):
        self.search()
        session = self.app.session_state["log_session"]
        records = self.history().searches(session)
        self.assertEqual(len(records), 1)
        self.assertEqual(len(records[0]["results"]), 15)
        self.assertEqual(records[0]["actual_lexical_query"], "red shirt")
        self.click("Sau →")
        self.assertEqual(self.service.search_text.call_count, 1)
        self.assertEqual(len(self.history().searches(session)), 1)
        self.app.radio(key="workspace_page").set_value("Lịch sử search").run()
        self.assertFalse(self.app.exception)
        self.app.radio(key="workspace_page").set_value("Tìm kiếm & nộp bài").run()
        self.assertEqual(self.app.text_area(key="text_query").value, "người mặc áo đỏ")

    def test_failed_search_keeps_error_record(self):
        self.service.search_text.side_effect = ValueError("Missing test index")
        self.search()
        record = self.history().searches(self.app.session_state["log_session"])[0]
        self.assertEqual(record["status"], "ERROR")
        self.assertTrue(self.app.error)

    def test_qa_basket_joint_suggestion_adoption_and_reference_search(self):
        self.search()
        self.app.button(key="qa_0").click().run()
        self.app.button(key="qa_1").click().run()
        self.app.text_area(key="question").set_value("How many people?").run()
        self.app.button(key="suggest").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.service.suggest_answer.call_args.args[1], [r["imageID"] for r in self.rows[:2]])
        self.click("Dùng gợi ý")
        self.assertEqual(self.app.text_area(key="answer").value, "4")
        self.client.submit.assert_not_called()
        self.app.button(key="ref_0").click().run()
        self.assertEqual(self.app.radio(key="search_mode").value, "image")
        self.app.button(key="search").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.history().searches(self.app.session_state["log_session"])[-1]["mode"], "image")

    def test_ground_truth_import_and_rank_evaluation_uses_saved_snapshot(self):
        self.search()
        self.service.search_text.reset_mock()
        self.app.radio(key="workspace_page").set_value("Đối chiếu đáp án").run()
        self.app.text_input(key="truth_task").set_value("KIS01")
        self.app.text_area(key="truth_ids").set_value("08_002.jpg")
        self.click("Lưu đáp án task")
        tables = [table.value for table in self.app.dataframe]
        task_table = next(table for table in tables if "best_search_id" in table.columns)
        self.assertEqual(task_table.iloc[0]["best_rank"], 3)
        self.service.search_text.assert_not_called()
        reopened = self.AppTest.from_file(str(self.entry), default_timeout=15).run()
        self.assertFalse(reopened.exception)
        self.assertEqual(len(self.history().searches(reopened.session_state["log_session"])), 1)

    def test_dres_preview_dirty_invalidation_and_explicit_submit(self):
        self.app.text_input(key="login_username").set_value("member")
        self.app.text_input(key="login_password").set_value("private-password")
        self.click("Đăng nhập")
        self.click("Tải buổi thi")
        self.app.selectbox(key="evaluation_id").set_value("eval-1").run()
        self.click("Cập nhật task")
        self.assertEqual(self.app.text_input(key="task_label").value, "KIS01")
        self.app.text_input(key="active_image").set_value("08_000.jpg").run()
        self.app.button(key="prepare").click().run()
        self.assertFalse(self.app.exception)
        self.client.submit.assert_not_called()
        self.assertFalse(self.app.button(key="submit").disabled)
        self.app.text_input(key="active_image").set_value("08_001.jpg").run()
        self.assertTrue(self.app.button(key="submit").disabled)
        self.app.button(key="prepare").click().run()
        self.app.button(key="submit").click().run()
        self.assertFalse(self.app.exception)
        self.client.submit.assert_called_once()
        self.assertTrue(self.app.button(key="submit").disabled)

    def test_new_exam_session_keeps_previous_log_and_accepts_csv_answers(self):
        self.search()
        previous = self.app.session_state["log_session"]
        field = next(t for t in self.app.text_input if t.label == "Tên phiên")
        field.set_value("Final exam")
        self.click("Tạo phiên")
        current = self.app.session_state["log_session"]
        self.assertNotEqual(previous, current)
        self.assertEqual(len(self.history().searches(previous)), 1)
        self.assertEqual(self.history().searches(current), [])
        self.search()
        self.app.radio(key="workspace_page").set_value("Đối chiếu đáp án").run()
        self.app.text_area(key="truth_csv").set_value("task_label,imageID\nKIS01,08_003.jpg")
        self.click("Nạp đáp án CSV")
        self.assertEqual(self.history().ground_truth(current), {"KIS01": {"day1_Kitchen_08_003"}})
        self.assertEqual(self.history().ground_truth(previous), {})

    def test_unwritable_log_stops_before_model_search(self):
        with patch.object(SearchHistory, "start_search", side_effect=OSError("Log write failed")):
            self.search()
        self.service.search_text.assert_not_called()
        self.assertTrue(self.app.error)

    def test_disabled_logging_keeps_search_results_in_memory_without_writing_queries(self):
        self.app.checkbox(key="record_searches").uncheck().run()
        with patch.object(SearchHistory, "start_search", side_effect=AssertionError("Must not log")):
            self.search()
        self.assertEqual(len(self.app.session_state["results"]), 15)
        self.assertEqual(self.app.session_state["result_log_id"], "")
        self.assertFalse(self.app.session_state["result_context"]["logged"])
        self.assertEqual(self.history().searches(self.app.session_state["log_session"]), [])
        self.click("Sau →")
        self.assertEqual(self.service.search_text.call_count, 1)

    def test_reset_requires_confirmation_and_preserves_other_sessions_with_backup(self):
        self.search()
        session = self.app.session_state["log_session"]
        history = self.history()
        history.save_ground_truth(session, {"KIS01": {"08_001"}})
        other = history.create_session("Actual exam")
        key = history.start_search(other, "KIS01", "text", query="real exam query")
        history.finish_search(key, self.hits[:1], .1)
        self.app.radio(key="workspace_page").set_value("Lịch sử search").run()
        self.assertTrue(self.app.button(key="reset_history").disabled)
        self.app.checkbox(key=f"confirm_reset_{session}").check().run()
        self.app.button(key="reset_history").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(history.searches(session), [])
        self.assertEqual(history.ground_truth(session), {})
        self.assertEqual(len(history.searches(other)), 1)
        backups = list((history.path.parent / "search_history_backups").glob("*.sqlite"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(len(SearchHistory(backups[0]).searches(session)), 1)
        self.assertFalse(self.app.checkbox(key=f"confirm_reset_{session}").value)


if __name__ == "__main__":
    unittest.main()
