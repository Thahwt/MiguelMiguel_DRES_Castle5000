"""Exercise visual QA suggestions and explicit user adoption without DRES calls."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import test_search_workspace as workspace_fixtures
from src.vlm_qa import QwenQASuggester, VLMQAError, parse_suggestion


SUGGESTION = {"answerable": True, "answer": "red", "evidence": "The visible shirt is red."}


class VLMQATests(unittest.TestCase):
    def test_strict_response_parsing_and_abstention(self):
        self.assertEqual(parse_suggestion("```json\n" + json.dumps(SUGGESTION) + "\n```"), SUGGESTION)
        unknown = parse_suggestion(json.dumps(dict(SUGGESTION, answerable=False, answer="guess")))
        self.assertEqual(unknown["answer"], "")
        for value in ("not JSON", "[]", '{}', json.dumps(dict(SUGGESTION, answerable="true")),
                      json.dumps(dict(SUGGESTION, answer="")), json.dumps(dict(SUGGESTION, evidence=""))):
            with self.subTest(value=value), self.assertRaises(VLMQAError):
                parse_suggestion(value)

    def test_invalid_question_does_not_load_model(self):
        model = QwenQASuggester("unused")
        with patch.object(model, "_load") as load:
            for question in ("", "   ", "a" * 2001):
                with self.assertRaises(ValueError):
                    model.suggest(question, Mock())
            with self.assertRaises(ValueError):
                model.suggest("Color?", Mock(), answer_language="invalid")
        load.assert_not_called()

    def test_lazy_offload_loader_uses_existing_caption_model_and_local_cache(self):
        import torch

        model = QwenQASuggester("cached-model", device="auto")
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "mem_get_info", return_value=(6 * 2**30, 8 * 2**30)), \
                patch("src.vlm_qa.QwenCaptioner", return_value=Mock()) as loader:
            model._load()
            model._load()
        loader.assert_called_once()
        options = loader.call_args.kwargs
        self.assertTrue(options["local_files_only"])
        self.assertEqual(options["device_map"], "auto")
        self.assertEqual(options["max_memory"][0], int(4.5 * 2**30))

    def fake_model(self, max_new_tokens=192):
        import torch

        class Inputs(dict):
            def to(self, device):
                return self

        inputs = Inputs(input_ids=torch.tensor([[99]]))
        engine = SimpleNamespace(torch=torch, device="cpu", processor=Mock(), model=Mock())
        engine.processor.return_value = inputs
        engine.processor.batch_decode.return_value = [json.dumps(SUGGESTION)]
        engine.model.generation_config.eos_token_id = [9]
        engine.model.generate.return_value = torch.tensor([[99, 1, 2, 9]])
        model = QwenQASuggester("unused", max_new_tokens=max_new_tokens)
        model._engine = engine
        return model, engine

    def test_generation_uses_actual_image_question_language_and_crop_context(self):
        model, engine = self.fake_model()
        with Image.new("RGB", (100, 60)) as image:
            self.assertEqual(model.suggest("Áo màu gì?", image, "vi", cropped=True), SUGGESTION)
            engine.processor.assert_called_once()
            self.assertIs(engine.processor.call_args.kwargs["images"][0], image)
        messages = engine.processor.apply_chat_template.call_args.args[0]
        prompt = messages[0]["content"][1]["text"]
        self.assertIn("Áo màu gì?", prompt)
        self.assertIn("Vietnamese", prompt)
        self.assertIn("ONLY A CROP", prompt)
        self.assertFalse(engine.model.generate.call_args.kwargs["do_sample"])

    def test_token_truncation_is_rejected(self):
        import torch

        model, engine = self.fake_model(max_new_tokens=3)
        engine.model.generate.return_value = torch.tensor([[99, 1, 2, 3]])
        with self.assertRaisesRegex(VLMQAError, "token"):
            model.suggest("What color?", Mock())

    def test_multiple_images_are_jointly_encoded_once_with_matching_labels(self):
        model, engine = self.fake_model()
        images = [Mock(), Mock(), Mock(), Mock()]
        labels = ["08_527", "08_533", "08_534", "08_541"]
        self.assertEqual(model.suggest("How many people?", images, image_labels=labels), SUGGESTION)
        self.assertEqual(engine.processor.call_args.kwargs["images"], images)
        content = engine.processor.apply_chat_template.call_args.args[0][0]["content"]
        self.assertEqual(sum(item["type"] == "image" for item in content), 4)
        for index, label in enumerate(labels):
            self.assertIn(label, content[index * 2]["text"])
        self.assertIn("Do not add per-image people counts", content[-1]["text"])
        engine.model.generate.assert_called_once()

    def test_invalid_multi_image_requests_fail_before_loading_model(self):
        model = QwenQASuggester("unused")
        with patch.object(model, "_load") as load:
            for images, kwargs in (([], {}), ([Mock()] * 5, {}),
                                   ([Mock(), Mock()], {"cropped": True}),
                                   ([Mock(), Mock()], {"image_labels": ["one"]})):
                with self.assertRaises(ValueError):
                    model.suggest("How many?", images, **kwargs)
        load.assert_not_called()


class VLMSearchServiceTests(unittest.TestCase):
    def setUp(self):
        workspace_fixtures.SearchServiceTests.setUp(self)
        self.path = self.service.data_root / self.rows[0]["file_path"]
        self.path.parent.mkdir(parents=True)
        with Image.new("RGB", (100, 60), "red") as image:
            image.save(self.path)
        self.model = Mock()
        self.model.suggest.return_value = SUGGESTION
        self.service._qa_suggester = self.model

    def test_manifest_image_crop_and_question_are_routed_and_image_is_closed(self):
        self.service._encoder = Mock()
        result = self.service.suggest_answer("Color?", "08_001.jpg", crop=(0, 0, 20, 20), answer_language="en")
        self.assertEqual(result, SUGGESTION)
        args, kwargs = self.model.suggest.call_args
        self.assertEqual(args[0], "Color?")
        self.assertEqual(args[1].size, (20, 20))
        self.assertEqual(kwargs, {"answer_language": "en", "cropped": True})
        self.assertIsNone(self.service._encoder)
        with self.assertRaises(ValueError):
            args[1].getpixel((0, 0))

    def test_invalid_image_question_and_crop_do_not_run_vlm(self):
        for question, image_id, crop in (("", "08_001", None), ("Color?", "08_999", None),
                                         ("Color?", "08_001", (0, 0, 999, 999))):
            with self.assertRaises(ValueError):
                self.service.suggest_answer(question, image_id, crop)
        self.model.suggest.assert_not_called()

    def test_image_is_closed_on_model_failure_and_text_search_releases_vlm(self):
        self.model.suggest.side_effect = RuntimeError("Model error")
        with self.assertRaises(RuntimeError):
            self.service.suggest_answer("Color?", "08_001")
        image = self.model.suggest.call_args.args[1]
        with self.assertRaises(ValueError):
            image.getpixel((0, 0))
        encoder = Mock()
        encoder.text_features.return_value = np.array([[1, 0]], dtype=np.float32)
        with patch("src.search_service.embedding_config", return_value=self.config), \
                patch("src.search_service.Siglip2Encoder", return_value=encoder):
            self.service.search_text("red", branch="dense")
        self.model.unload.assert_called_once()

    def test_multiple_manifest_images_are_deduplicated_labeled_and_closed(self):
        other = self.service.data_root / self.rows[1]["file_path"]
        with Image.new("RGB", (80, 40), "blue") as image:
            image.save(other)
        self.service.suggest_answer("Color?", ["08_001", "08_001.jpg", "08_002"], answer_language="vi")
        args, kwargs = self.model.suggest.call_args
        self.assertEqual([im.size for im in args[1]], [(100, 60), (80, 40)])
        self.assertEqual(kwargs["image_labels"], [row["imageID"] for row in self.rows[:2]])
        for image in args[1]:
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))

    def test_multiple_images_reject_crop_and_close_opened_images_on_later_failure(self):
        with self.assertRaisesRegex(ValueError, "Crop"):
            self.service.suggest_answer("Count?", ["08_001", "08_002"], crop=(0, 0, 10, 10))
        from src.qa import evidence_image
        opened = []
        def read(*args):
            image = evidence_image(*args)
            opened.append(image)
            return image
        with patch("src.qa.evidence_image", side_effect=read), self.assertRaises(OSError):
            self.service.suggest_answer("Count?", ["08_001", "08_002"])
        self.assertEqual(len(opened), 1)
        with self.assertRaises(ValueError):
            opened[0].getpixel((0, 0))
        self.model.suggest.assert_not_called()


class VLMUITests(unittest.TestCase):
    def setUp(self):
        workspace_fixtures.CompetitionUITests.setUp(self)
        self.service.suggest_answer = Mock(return_value=dict(SUGGESTION))

    def ready(self):
        self.ui.kind.value = "QA"
        self.ui._select(self.rows[0]["imageID"])
        self.ui.question.value = "What color is the shirt?"

    def test_suggestion_does_not_overwrite_answer_and_adoption_never_submits(self):
        self.ready()
        self.ui.answer.value = "manual answer"
        self.ui.suggest_button.click()
        self.assertEqual(self.ui.answer.value, "manual answer")
        self.assertFalse(self.ui.use_suggestion_button.disabled)
        self.assertIn("red", self.ui.suggestion_preview.value)
        self.ui.use_suggestion_button.click()
        self.assertEqual(self.ui.answer.value, "red")
        self.assertTrue(self.ui.submit_button.disabled)
        self.client.prepare.assert_not_called()
        self.client.submit.assert_not_called()

    def test_context_changes_clear_suggestion_and_adopted_answer(self):
        self.ready()
        self.ui.suggest_button.click()
        self.ui.use_suggestion_button.click()
        self.ui.question.value = "How many people?"
        self.assertEqual(self.ui.answer.value, "")
        self.assertTrue(self.ui.use_suggestion_button.disabled)
        self.ui.use_suggestion_button.click()
        self.assertEqual(self.ui.answer.value, "")
        for field, value in ((self.ui.crop, "0,0,10,10"), (self.ui.answer_language, "vi"),
                              (self.ui.task_label, "QA02"), (self.ui.image_id, self.rows[1]["imageID"]),
                              (self.ui.kind, "KIS")):
            self.ui.suggest_button.click()
            field.value = value
            self.assertTrue(self.ui.use_suggestion_button.disabled)
            self.assertEqual(self.ui.suggestion_preview.value, "")

    def test_manual_edits_are_preserved_when_clearing_suggestion(self):
        self.ready()
        self.ui.suggest_button.click()
        self.ui.use_suggestion_button.click()
        self.ui.answer.value = "dark red"
        self.ui.question.value = "What color is the left person's shirt?"
        self.assertEqual(self.ui.answer.value, "dark red")
        self.assertTrue(self.ui.use_suggestion_button.disabled)

    def test_uncertain_or_failed_vlm_never_populates_an_answer(self):
        self.ready()
        self.service.suggest_answer.return_value = {"answerable": False, "answer": "", "evidence": "The fact is not visible."}
        self.ui.suggest_button.click()
        self.ui.use_suggestion_button.click()
        self.assertEqual(self.ui.answer.value, "")
        self.assertTrue(self.ui.use_suggestion_button.disabled)
        self.service.suggest_answer.side_effect = OSError("Model not in local cache")
        self.ui.answer.value = "manual"
        self.ui.suggest_button.click()
        self.assertIn("Model not in local cache", self.ui.suggestion_preview.value)
        self.assertEqual(self.ui.answer.value, "manual")

    def test_changed_context_during_generation_discards_stale_result(self):
        self.ready()
        def generate(*args, **kwargs):
            self.ui.question.value = "Changed question"
            return SUGGESTION
        self.service.suggest_answer.side_effect = generate
        self.ui.suggest_button.click()
        self.assertTrue(self.ui.use_suggestion_button.disabled)
        self.assertIn("đã đổi", self.ui.suggestion_preview.value)

    def test_kis_and_missing_inputs_do_not_call_vlm(self):
        self.ui.suggest_button.click()
        self.ui.kind.value = "QA"
        self.ui.suggest_button.click()
        self.ui.question.value = "Color?"
        self.ui.suggest_button.click()
        self.service.suggest_answer.assert_not_called()

    def test_add_remove_and_clear_qa_images_from_result_cards(self):
        self.ui.text_button.click()
        for index in (0, 1, 1):
            self.ui.grid.children[index].children[-1].children[2].click()
        self.assertEqual(self.ui.kind.value, "QA")
        self.assertEqual(self.ui.qa_image_ids, tuple(row["imageID"] for row in self.rows[:2]))
        self.ui.qa_images_box.children[0].children[-1].click()
        self.assertEqual(self.ui.qa_image_ids, (self.rows[1]["imageID"],))
        self.ui.clear_qa_button.click()
        self.assertEqual(self.ui.qa_image_ids, ())

    def test_joint_qa_uses_basket_without_requiring_active_single_image(self):
        for row in self.rows[:3]:
            self.ui._qa_from_card(row["imageID"])
        self.assertEqual(self.ui.image_id.value, "")
        self.ui.question.value = "How many people?"
        self.ui.suggest_button.click()
        self.service.suggest_answer.assert_called_once_with("How many people?",
            [row["imageID"] for row in self.rows[:3]], crop=None, answer_language="en")
        self.assertIn("3", self.ui.suggestion_preview.value)
        self.ui.use_suggestion_button.click()
        self.assertEqual(self.ui.answer.value, "red")
        self.ui._set_qa_images((self.rows[0]["imageID"],))
        self.assertEqual(self.ui.answer.value, "")
        self.assertTrue(self.ui.use_suggestion_button.disabled)
        self.client.submit.assert_not_called()

    def test_qa_basket_survives_search_but_clears_on_evaluation_change(self):
        self.ui._qa_from_card(self.rows[0]["imageID"])
        self.ui.query.value = "new query"
        self.ui.text_button.click()
        self.assertEqual(self.ui.qa_image_ids, (self.rows[0]["imageID"],))
        self.ui._evaluation_changed()
        self.assertEqual(self.ui.qa_image_ids, ())

    def test_limit_and_multi_image_crop_errors_preserve_selection(self):
        for row in self.rows[:5]:
            self.ui._qa_from_card(row["imageID"])
        self.assertEqual(len(self.ui.qa_image_ids), 4)
        self.assertIn("Tối đa", self.ui.qa_images_status.value)
        self.ui.question.value = "How many?"
        self.ui.crop.value = "0,0,10,10"
        self.ui.suggest_button.click()
        self.assertIn("Crop", self.ui.suggestion_preview.value)
        self.service.suggest_answer.assert_not_called()

    def test_excluded_images_cannot_be_added_to_qa(self):
        self.service.excluded_ids = {self.rows[0]["imageID"]}
        self.ui._qa_from_card(self.rows[0]["imageID"])
        self.assertEqual(self.ui.qa_image_ids, ())


if __name__ == "__main__":
    unittest.main()
