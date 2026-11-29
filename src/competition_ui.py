"""One notebook workspace for text/image search and explicit KIS/QA submission."""

import html
import io
import json
import re
import time

import ipywidgets as widgets
from IPython.display import display

from src.dres_client import DEFAULT_URL, DresClient, task_kind, task_marker, to_item_name
from src.notebook_ui import _display_evidence
from src.qa import evidence_image
from src.vlm_qa import MAX_QA_IMAGES


class CompetitionUI:
    PAGE_SIZE = 12

    def __init__(self, service, client=None):
        self.service = service
        self.client = client or DresClient(history_path=service.root / "artifacts/dres_history.jsonl")
        self.prepared = None
        self.hits = []
        self.page = 0
        self.task_identity = None
        self._generated_bm25 = None
        self._suggestion = None
        self._adopted_suggestion = None
        self.qa_image_ids = ()
        wide = widgets.Layout(width="100%")
        style = {"description_width": "105px"}

        def text(description, placeholder="", **kwargs):
            return widgets.Text(description=description, placeholder=placeholder,
                                layout=widgets.Layout(width="100%"), style=style, **kwargs)

        self.url = text("DRES API:", value=self.client.base_url)
        self.username = text("Tài khoản:")
        self.password = widgets.Password(description="Mật khẩu:", layout=wide, style=style)
        self.login_button = widgets.Button(description="Đăng nhập DRES", icon="sign-in", button_style="info")
        self.login_status = widgets.HTML("Có thể tìm kiếm trước khi đăng nhập.")
        login = widgets.Accordion(children=[widgets.VBox([
            self.url, self.username, self.password, self.login_button, self.login_status,
        ])], selected_index=None)
        login.set_title(0, "Kết nối DRES")

        self.evaluation = widgets.Dropdown(options=[("Chọn buổi thi", "")],
                                          description="Buổi thi:", layout=wide, style=style)
        self.refresh_button = widgets.Button(description="Tải buổi thi", icon="refresh")
        self.task_button = widgets.Button(description="Cập nhật task", icon="refresh")
        self.task_status = widgets.HTML("Chọn buổi thi và cập nhật task từ DRES.")
        self.task_label = text("Tên task:", "Tên trên Viewer, ví dụ KIS01 / QA01")
        self.kind = widgets.ToggleButtons(options=["KIS", "QA"], description="Loại bài:", style=style)

        self.query = widgets.Textarea(description="Query:", placeholder="Mô tả ảnh cần tìm…",
                                      layout=widgets.Layout(width="100%", height="85px"), style=style)
        self.lexical_query = text("BM25 (EN):", "Bản dịch sẽ hiện ở đây; có thể sửa hoặc nhập tiếng Anh để ghi đè")
        self.translate_vi = widgets.Checkbox(value=True, description="Dịch Việt → Anh cho BM25", indent=False)
        self.translate_button = widgets.Button(description="Dịch / xem trước", icon="language")
        self.translation_preview = widgets.HTML()
        self.branch = widgets.Dropdown(options=[("Hybrid: BM25 + SigLIP2", "hybrid"),
                                               ("BM25", "lexical"), ("SigLIP2", "dense")],
                                       description="Tìm bằng:", style=style, layout=wide)
        self.text_button = widgets.Button(description="Tìm bằng query", icon="search", button_style="primary")
        self.references = widgets.Textarea(description="Ảnh tham chiếu:",
            placeholder="08_527, 08_534 hoặc bấm + Tham chiếu ở ảnh kết quả",
            layout=widgets.Layout(width="100%", height="85px"), style=style)
        self.strategy = widgets.Dropdown(options=[("Trung bình embedding", "mean_embedding"),
                                                 ("RRF từng ảnh tham chiếu", "per_reference_rrf")],
                                         description="Kết hợp ảnh:", layout=wide, style=style)
        self.image_button = widgets.Button(description="Tìm ảnh tương tự", icon="picture-o", button_style="primary")
        self.clear_refs_button = widgets.Button(description="Xóa tham chiếu", icon="eraser")
        self.search_tabs = widgets.Tab(children=[
            widgets.VBox([self.query, widgets.HBox([self.translate_vi, self.translate_button]),
                          self.lexical_query, self.translation_preview, self.branch, self.text_button]),
            widgets.VBox([self.references, self.strategy,
                          widgets.HBox([self.image_button, self.clear_refs_button])]),
        ])
        self.search_tabs.set_title(0, "Tìm bằng chữ")
        self.search_tabs.set_title(1, "Tìm bằng ảnh")
        self.top_k = widgets.BoundedIntText(value=20, min=1, max=200, description="Top K:", style=style)
        excluded_count = len(getattr(service, "excluded_ids", set()))
        self.search_status = widgets.HTML(
            f"{len(service.rows_by_id) - excluded_count:,} ảnh tìm kiếm · "
            f"đã loại {excluded_count} ảnh test pattern. Nhập query hoặc ID ảnh để bắt đầu.")
        self.grid = widgets.GridBox(layout=widgets.Layout(
            grid_template_columns="repeat(auto-fit, minmax(240px, 1fr))", grid_gap="12px", width="100%"))
        self.previous_button = widgets.Button(description="Trang trước", icon="chevron-left", disabled=True)
        self.next_button = widgets.Button(description="Trang sau", icon="chevron-right", disabled=True)
        self.page_status = widgets.HTML()

        self.image_id = text("Ảnh xem/KIS:", "Chọn ở kết quả hoặc nhập HH_frame.jpg")
        self.crop = text("Crop:", "left,top,right,bottom (không bắt buộc)")
        self.preview_button = widgets.Button(description="Xem ảnh / crop", icon="expand")
        self.image_output = widgets.Output()
        self.question = widgets.Textarea(description="Câu hỏi QA:", placeholder="Nhập câu hỏi từ Viewer để VLM đọc ảnh và gợi ý",
            layout=widgets.Layout(width="100%", height="65px"), style=style)
        self.answer = widgets.Textarea(description="Đáp án QA:", placeholder="Nhập câu trả lời ngắn từ ảnh",
            layout=widgets.Layout(width="100%", height="65px"), style=style)
        self.answer_language = widgets.Dropdown(options=[("Tiếng Anh", "en"), ("Tiếng Việt", "vi")],
                                                description="Đáp án VLM:", layout=wide, style=style)
        self.qa_images_box = widgets.VBox()
        self.qa_images_status = widgets.HTML()
        self.add_current_qa_button = widgets.Button(description="Thêm ảnh đang xem", icon="plus")
        self.clear_qa_button = widgets.Button(description="Xóa danh sách QA", icon="eraser", disabled=True)
        self.suggest_button = widgets.Button(description="Gợi ý bằng VLM", icon="lightbulb-o", button_style="info")
        self.use_suggestion_button = widgets.Button(description="Dùng gợi ý", icon="pencil", disabled=True)
        self.suggestion_preview = widgets.HTML()
        self.qa_fields = widgets.VBox([
            self.question, widgets.HTML(f"<b>Ảnh cho QA (tối đa {MAX_QA_IMAGES})</b>"),
            widgets.HBox([self.add_current_qa_button, self.clear_qa_button],
                         layout=widgets.Layout(flex_flow="row wrap")),
            self.qa_images_status, self.qa_images_box,
            self.answer_language, self.suggest_button, self.suggestion_preview,
            self.use_suggestion_button, self.answer,
        ])
        self.prepare_button = widgets.Button(description="Xem trước bài nộp", icon="check", button_style="info")
        self.submit_button = widgets.Button(description="Nộp lên DRES", icon="paper-plane",
                                            button_style="danger", disabled=True)
        self.submission_preview = widgets.Output()
        self.result_output = widgets.Output()
        self.history_button = widgets.Button(description="Lịch sử nộp", icon="history")

        header = widgets.HTML("""<div style="padding:18px;border:1px solid #64748b55;border-radius:12px">
          <b style="font-size:22px">Castle5000 · Search &amp; Submit</b><br>
          Nhập query → chọn ảnh → tìm ảnh tương tự hoặc nộp KIS / QA.
          </div>""")
        search_area = widgets.VBox([
            widgets.HTML("<h3>1. Tìm kiếm</h3>"), self.top_k, self.search_tabs,
            self.search_status, self.grid,
            widgets.HBox([self.previous_button, self.page_status, self.next_button]),
        ], layout=widgets.Layout(flex="2 1 620px", min_width="300px"))
        submit_area = widgets.VBox([
            widgets.HTML("<h3>2. Chọn ảnh &amp; nộp bài</h3>"), self.kind,
            self.image_id, self.crop, self.preview_button, self.image_output, self.qa_fields,
            self.prepare_button, self.submission_preview, self.submit_button,
            self.history_button, self.result_output,
        ], layout=widgets.Layout(flex="1 1 380px", min_width="300px"))
        self.panel = widgets.VBox([
            header, login, widgets.HBox([self.refresh_button, self.task_button]),
            self.evaluation, self.task_label, self.task_status,
            widgets.Box([search_area, submit_area], layout=widgets.Layout(
                display="flex", flex_flow="row wrap", grid_gap="20px", width="100%")),
        ], layout=wide)

        self.login_button.on_click(self._login)
        self.refresh_button.on_click(self._refresh_evaluations)
        self.task_button.on_click(self._refresh_task)
        self.text_button.on_click(lambda _: self._search("text"))
        self.translate_button.on_click(self._translate)
        self.query.observe(self._query_changed, names="value")
        self.lexical_query.observe(self._lexical_changed, names="value")
        self.translate_vi.observe(self._translation_setting_changed, names="value")
        self.branch.observe(self._translation_setting_changed, names="value")
        self.image_button.on_click(lambda _: self._search("image"))
        self.clear_refs_button.on_click(lambda _: setattr(self.references, "value", ""))
        self.previous_button.on_click(lambda _: self._turn_page(-1))
        self.next_button.on_click(lambda _: self._turn_page(1))
        self.preview_button.on_click(self._preview_image)
        self.prepare_button.on_click(self._prepare)
        self.suggest_button.on_click(self._suggest_answer)
        self.add_current_qa_button.on_click(lambda _: self._qa_from_card(self.image_id.value))
        self.clear_qa_button.on_click(lambda _: self._set_qa_images(()))
        self.use_suggestion_button.on_click(self._use_suggestion)
        self.submit_button.on_click(self._submit)
        self.history_button.on_click(self._history)
        self.evaluation.observe(self._evaluation_changed, names="value")
        self.kind.observe(self._kind_changed, names="value")
        self.image_id.observe(self._image_changed, names="value")
        self.answer.observe(self._answer_changed, names="value")
        for field in (self.task_label, self.question, self.crop, self.answer_language):
            field.observe(self._qa_context_changed, names="value")
        self._kind_changed()
        self._translation_setting_changed()
        self._render_qa_images()

    def _set_qa_images(self, image_ids):
        ids = tuple(dict.fromkeys(to_item_name(value) for value in image_ids))
        if len(ids) > MAX_QA_IMAGES:
            raise ValueError(f"Tối đa {MAX_QA_IMAGES} ảnh QA. Gỡ bớt ảnh trước khi thêm.")
        for key in ids:
            if key not in self.service.rows_by_id or key in getattr(self.service, "excluded_ids", set()):
                raise ValueError(f"Ảnh QA không hợp lệ hoặc đã bị loại: {key}")
        if ids != self.qa_image_ids:
            self.qa_image_ids = ids
            self._qa_context_changed()
        self._render_qa_images()

    def _qa_from_card(self, image_id):
        try:
            key = to_item_name(image_id)
            self.kind.value = "QA"
            self._set_qa_images((*self.qa_image_ids, key))
        except ValueError as exc:
            self.qa_images_status.value = html.escape(str(exc))

    def _render_qa_images(self):
        for child in self.qa_images_box.children:
            self._close_tree(child)
        cards = []
        for index, key in enumerate(self.qa_image_ids, 1):
            content = [widgets.HTML(f"<b>{index}.</b> {html.escape(key)}")]
            try:
                image = evidence_image(self.service.data_root, self.service.rows_by_id[key])
                try:
                    image.thumbnail((160, 90))
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG", quality=75)
                    content.insert(0, widgets.Image(value=buffer.getvalue(), format="jpeg", width=100))
                finally:
                    image.close()
            except (OSError, ValueError) as exc:
                content.append(widgets.HTML(html.escape(str(exc))))
            remove = widgets.Button(description="Gỡ", icon="times", layout=widgets.Layout(width="65px"))
            remove.on_click(lambda _, image_id=key: self._set_qa_images(
                tuple(value for value in self.qa_image_ids if value != image_id)))
            content.append(remove)
            cards.append(widgets.HBox(content, layout=widgets.Layout(flex_flow="row wrap", align_items="center")))
        self.qa_images_box.children = tuple(cards)
        self.clear_qa_button.disabled = not self.qa_image_ids
        self.qa_images_status.value = (
            f"VLM sẽ đọc {len(self.qa_image_ids)}/{MAX_QA_IMAGES} ảnh trong danh sách này."
            if self.qa_image_ids else "Danh sách trống: VLM dùng ảnh đang xem. Bấm + Ảnh QA ở kết quả để chọn nhiều ảnh."
        )

    def _clear_generated_translation(self):
        generated = self._generated_bm25
        self._generated_bm25 = None
        if generated is not None and self.lexical_query.value == generated[1]:
            self.lexical_query.value = ""
        self.translation_preview.value = ""

    def _query_changed(self, _=None):
        # A generated translation belongs to its original query; never reuse it for a new query.
        self._clear_generated_translation()

    def _lexical_changed(self, _=None):
        if self._generated_bm25 is not None and self.lexical_query.value != self._generated_bm25[1]:
            self._generated_bm25 = None
        self.translation_preview.value = ""

    def _translation_setting_changed(self, _=None):
        self.translate_button.disabled = not self.translate_vi.value or self.branch.value == "dense"
        if not self.translate_vi.value:
            self._clear_generated_translation()

    def _set_translation(self, original, translated):
        self._generated_bm25 = (original, translated)
        self.lexical_query.value = translated
        self.translation_preview.value = "<b>BM25 dùng:</b> " + html.escape(translated)

    def _translate(self, _=None):
        self.translate_button.disabled = self.text_button.disabled = True
        self.translation_preview.value = "Đang dịch bằng Ollama local…"
        try:
            translated = self.service.translate_query(self.query.value)
            self._set_translation(self.query.value, translated)
        except Exception as exc:
            self.translation_preview.value = "<b>Không dịch được:</b> " + html.escape(str(exc))
        finally:
            self.text_button.disabled = False
            self._translation_setting_changed()

    def _invalidate(self, _=None):
        self.prepared = None
        self.submit_button.disabled = True
        self.submission_preview.clear_output()

    def _qa_context(self):
        return (self.evaluation.value, self.task_label.value, self.kind.value,
                self.image_id.value, self.question.value, self.crop.value, self.answer_language.value,
                self.qa_image_ids)

    def _clear_suggestion(self):
        self._suggestion = None
        self.use_suggestion_button.disabled = True
        self.suggestion_preview.value = ""
        adopted = self._adopted_suggestion
        self._adopted_suggestion = None
        if adopted is not None and self.answer.value == adopted:
            self.answer.value = ""

    def _answer_changed(self, _=None):
        if self.answer.value != self._adopted_suggestion:
            self._adopted_suggestion = None
        self._invalidate()

    def _qa_context_changed(self, _=None):
        self._clear_suggestion()
        self._invalidate()

    def _suggest_answer(self, _=None):
        self._clear_suggestion()
        self._invalidate()
        self.suggest_button.disabled = True
        context = self._qa_context()
        self.suggestion_preview.value = "VLM đang đọc ảnh… Lần đầu cần nạp checkpoint local."
        try:
            if self.kind.value != "QA":
                raise ValueError("Gợi ý VLM chỉ dùng cho task QA.")
            if not self.question.value.strip():
                raise ValueError("Nhập câu hỏi QA trước.")
            ids = list(self.qa_image_ids) or [to_item_name(self.image_id.value)]
            if any(key not in self.service.rows_by_id or key in getattr(self.service, "excluded_ids", set()) for key in ids):
                raise ValueError("Chọn ảnh bằng chứng hợp lệ trước.")
            crop = tuple(int(value.strip()) for value in self.crop.value.split(",")) if self.crop.value.strip() else None
            if len(ids) > 1 and crop is not None:
                raise ValueError("Xóa Crop để hỏi nhiều ảnh. Crop chỉ hỗ trợ một ảnh QA.")
            result = self.service.suggest_answer(self.question.value, ids if len(ids) > 1 else ids[0],
                                                 crop=crop, answer_language=self.answer_language.value)
            if self._qa_context() != context:
                raise ValueError("Ảnh hoặc câu hỏi đã đổi. Hãy tạo gợi ý lại.")
            self._suggestion = (context, result)
            label = (f"Gợi ý từ {len(ids)} ảnh QA" if len(ids) > 1 else
                     "Gợi ý từ vùng crop" if crop is not None else "Gợi ý từ ảnh đã chọn")
            answer = html.escape(result["answer"]) if result["answerable"] else "Chưa đủ bằng chứng để trả lời."
            self.suggestion_preview.value = (
                f"<b>{label}:</b> {answer}<br><small>{html.escape(result['evidence'])}</small>"
                "<br><small>Đối chiếu với ảnh trước khi dùng gợi ý.</small>"
            )
            self.use_suggestion_button.disabled = not result["answerable"]
        except Exception as exc:
            self.suggestion_preview.value = "<b>Không tạo được gợi ý:</b> " + html.escape(str(exc))
        finally:
            self.suggest_button.disabled = self.kind.value != "QA"

    def _use_suggestion(self, _=None):
        if self._suggestion is None:
            return
        context, result = self._suggestion
        if context != self._qa_context() or self.kind.value != "QA" or not result["answerable"]:
            self._clear_suggestion()
            return
        self.answer.value = result["answer"]
        self._adopted_suggestion = result["answer"]
        self._invalidate()

    def _clear_answer(self, clear_qa_images=True):
        self._clear_suggestion()
        if clear_qa_images:
            self._set_qa_images(())
        self.image_id.value = ""
        self.answer.value = ""
        self.crop.value = ""
        self.image_output.clear_output()
        self._invalidate()

    def _kind_changed(self, _=None):
        self.qa_fields.layout.display = "" if self.kind.value == "QA" else "none"
        self.suggest_button.disabled = self.kind.value != "QA"
        if self.kind.value != "QA":
            self._set_qa_images(())
        self._clear_suggestion()
        self._invalidate()

    def _image_changed(self, _=None):
        self._clear_suggestion()
        self.answer.value = ""
        self.crop.value = ""
        self.image_output.clear_output()
        self._invalidate()

    def _evaluation_changed(self, _=None):
        self.task_identity = None
        self.task_label.value = ""
        self.question.value = ""
        self.task_status.value = "Buổi thi đã đổi. Bấm Cập nhật task."
        self._clear_answer()

    def _login(self, _=None):
        self._invalidate()
        self.login_button.disabled = True
        self.login_status.value = "Đang đăng nhập…"
        try:
            # Replace the client on every login so a failed login cannot keep a stale session.
            self.client = DresClient(history_path=self.service.root / "artifacts/dres_history.jsonl")
            self.evaluation.options = [("Chọn buổi thi", "")]
            self._evaluation_changed()
            self.client = DresClient(self.url.value.strip(), history_path=self.service.root / "artifacts/dres_history.jsonl")
            self.client.login(self.username.value, self.password.value)
            self.login_status.value = "Đã đăng nhập. Chọn buổi thi bên dưới."
            self._refresh_evaluations()
        except Exception as exc:
            self.login_status.value = html.escape(str(exc))
        finally:
            self.password.value = ""
            self.login_button.disabled = False

    def _refresh_evaluations(self, _=None):
        self._invalidate()
        try:
            active = [item for item in self.client.list_evaluations() if item.get("status") == "ACTIVE"]
            previous = self.evaluation.value
            self.evaluation.options = [("Chọn buổi thi", "")] + [
                (f"{item.get('name', '')} | {item['id']}", item["id"]) for item in active]
            self.evaluation.value = previous if any(item["id"] == previous for item in active) else ""
            self.task_status.value = f"Có {len(active)} buổi thi ACTIVE. Chọn buổi thi rồi cập nhật task."
        except Exception as exc:
            self.task_status.value = html.escape(str(exc))

    def _refresh_task(self, _=None):
        self._invalidate()
        try:
            if not self.evaluation.value:
                raise ValueError("Chọn buổi thi trước.")
            task = self.client.current_task(self.evaluation.value)
            kind = task_kind(task)
            identity = (self.evaluation.value, task_marker(task))
            # Some servers expose only taskType: clear manually entered content on refresh.
            identifiable = any(task.get(key) for key in ("id", "taskId", "name", "taskName"))
            if identity != self.task_identity or not identifiable:
                self._clear_answer()
                self.question.value = ""
                self.task_label.value = str(task.get("taskName") or task.get("name") or "")
            self.task_identity = identity
            self.kind.value = kind
            self.task_status.value = (f"<b>Task {kind}</b> · " + html.escape(json.dumps(task, ensure_ascii=False))
                                      + "<br>Đối chiếu tên task và câu hỏi với DRES Viewer.")
        except Exception as exc:
            self.task_identity = None
            self.task_label.value = ""
            self.question.value = ""
            self._clear_answer()
            self.task_status.value = html.escape(str(exc))

    def _reference_ids(self):
        return list(dict.fromkeys(value for value in re.split(r"[,;\s]+", self.references.value.strip()) if value))

    def _search(self, mode):
        self._invalidate()
        self.text_button.disabled = self.image_button.disabled = True
        self.search_status.value = "Đang dịch / tìm kiếm… Lần đầu có thể cần nạp mô hình."
        self.hits = []
        self.page = 0
        self._render_page()
        self._clear_answer(clear_qa_images=False)
        started = time.perf_counter()
        try:
            if mode == "text":
                self.hits = self.service.search_text(self.query.value, self.top_k.value,
                    self.branch.value, self.lexical_query.value.strip() or None,
                    translate_vi=self.translate_vi.value)
                query_info = getattr(self.service, "last_text_query", None)
                if query_info is not None:
                    if query_info["translated"]:
                        self._set_translation(query_info["query"], query_info["lexical_query"])
                    else:
                        self.translation_preview.value = "<b>BM25 dùng:</b> " + html.escape(query_info["lexical_query"])
                else:
                    self.translation_preview.value = ""
            else:
                self.hits = self.service.search_images(self._reference_ids(), self.top_k.value, self.strategy.value)
            self.search_status.value = (f"<b>{len(self.hits)} kết quả</b> · "
                                        f"{time.perf_counter() - started:.2f}s · Chọn ảnh hoặc thêm ảnh tham chiếu.")
            self._render_page()
        except Exception as exc:
            self.search_status.value = "<b>Không tìm được:</b> " + html.escape(str(exc))
        finally:
            self.text_button.disabled = self.image_button.disabled = False

    def _select(self, image_id):
        self.image_id.value = image_id
        self._preview_image()

    def _add_reference(self, image_id):
        refs = list(dict.fromkeys(to_item_name(value) for value in self._reference_ids()))
        if image_id not in refs:
            refs.append(image_id)
        self.references.value = "\n".join(refs)
        self.search_tabs.selected_index = 1

    @staticmethod
    def _close_tree(widget):
        for child in getattr(widget, "children", ()):
            CompetitionUI._close_tree(child)
        widget.close()

    def _render_page(self):
        for child in self.grid.children:
            self._close_tree(child)
        start = self.page * self.PAGE_SIZE
        cards = []
        for offset, hit in enumerate(self.hits[start:start + self.PAGE_SIZE], start + 1):
            image_id = hit["imageID"]
            content = [widgets.HTML(f"<b>#{offset} · {html.escape(image_id)}</b>")]
            try:
                image = evidence_image(self.service.data_root, self.service.rows_by_id[image_id])
                try:
                    image.thumbnail((480, 270))
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG", quality=80)
                    content.append(widgets.Image(value=buffer.getvalue(), format="jpeg", layout=widgets.Layout(width="100%")))
                finally:
                    image.close()
            except (OSError, ValueError, KeyError) as exc:
                content.append(widgets.HTML(html.escape(str(exc))))
            scores = [f"{label}: {hit[key]:.4f}" for key, label in (
                ("rrf_score", "RRF"), ("bm25_score", "BM25"), ("cosine_score", "Cosine"),
                ("hybrid_score", "RRF"), ("siglip_score", "SigLIP2"), ("dinov2_score", "DINOv2"))
                if hit.get(key) is not None]
            content.append(widgets.HTML("<small>" + " · ".join(scores) + "</small>"))
            if hit.get("caption"):
                content.append(widgets.HTML("<details><summary>Caption</summary>" + html.escape(hit["caption"]) + "</details>"))
            choose = widgets.Button(description="Chọn ảnh", icon="check", button_style="info")
            add = widgets.Button(description="+ Tham chiếu", icon="plus")
            qa = widgets.Button(description="+ Ảnh QA", icon="plus")
            choose.on_click(lambda _, key=image_id: self._select(key))
            add.on_click(lambda _, key=image_id: self._reference_from_card(key))
            qa.on_click(lambda _, key=image_id: self._qa_from_card(key))
            content.append(widgets.HBox([choose, add, qa], layout=widgets.Layout(flex_flow="row wrap")))
            cards.append(widgets.VBox(content, layout=widgets.Layout(
                border="1px solid #64748b55", padding="10px")))
        self.grid.children = tuple(cards)
        pages = max(1, (len(self.hits) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.previous_button.disabled = self.page == 0
        self.next_button.disabled = self.page + 1 >= pages
        self.page_status.value = f"Trang {self.page + 1}/{pages}" if self.hits else "Chưa có kết quả"

    def _reference_from_card(self, image_id):
        try:
            self._add_reference(image_id)
        except ValueError as exc:
            self.search_status.value = "Sửa ID tham chiếu đang nhập: " + html.escape(str(exc))

    def _turn_page(self, direction):
        pages = max(1, (len(self.hits) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.page = min(max(0, self.page + direction), pages - 1)
        self._render_page()

    def _preview_image(self, _=None):
        with self.image_output:
            self.image_output.clear_output(wait=True)
            try:
                image_id = to_item_name(self.image_id.value)
                if image_id not in self.service.rows_by_id:
                    raise ValueError("Ảnh không có trong manifest.")
                crop = tuple(int(value.strip()) for value in self.crop.value.split(",")) if self.crop.value.strip() else None
                _display_evidence(self.service.data_root, self.service.rows_by_id[image_id], crop)
            except (OSError, ValueError) as exc:
                print(str(exc))

    def _prepare(self, _=None):
        self._invalidate()
        with self.submission_preview:
            try:
                value = self.answer.value if self.kind.value == "QA" else self.image_id.value
                if self.kind.value == "KIS" and to_item_name(value) not in self.service.rows_by_id:
                    raise ValueError("Chọn ảnh KIS có trong manifest.")
                if self.kind.value == "KIS" and to_item_name(value) in getattr(self.service, "excluded_ids", set()):
                    raise ValueError("Ảnh test pattern đã bị loại khỏi tìm kiếm. Hãy chọn ảnh KIS khác.")
                prepared = self.client.prepare(self.evaluation.value, self.task_label.value, self.kind.value, value)
                print(f"Buổi thi: {prepared.evaluation_id} | {prepared.task_label} | {prepared.kind}")
                print(json.dumps(prepared.payload, ensure_ascii=False, indent=2))
                self.prepared = prepared
                self.submit_button.disabled = False
            except Exception as exc:
                print(str(exc))

    def _submit(self, _=None):
        prepared = self.prepared
        self._invalidate()
        with self.result_output:
            self.result_output.clear_output(wait=True)
            try:
                if prepared is None:
                    raise ValueError("Bấm Xem trước bài nộp trước khi nộp DRES.")
                result = self.client.submit(prepared)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                if result["http_status"] == 202 or result["submission"] == "INDETERMINATE":
                    print("DRES đã nhận bài, đang chờ chấm. Theo dõi Viewer/bảng điểm.")
                elif result["submission"] == "CORRECT":
                    print("Đáp án đúng!")
                elif result["submission"] == "WRONG":
                    print("Đáp án sai. Kiểm tra lại ảnh/câu trả lời.")
                elif result["http_status"] == 401:
                    print("Phiên đăng nhập hết hạn. Đăng nhập lại rồi xem trước bài nộp.")
                elif result["state"] == "UNKNOWN":
                    print("Chưa rõ DRES đã nhận bài chưa. Kiểm tra Viewer trước khi thao tác tiếp.")
            except Exception as exc:
                print(str(exc))

    def _history(self, _=None):
        with self.result_output:
            self.result_output.clear_output(wait=True)
            try:
                path = self.client.history_path
                print("\n".join(path.read_text(encoding="utf-8").splitlines()[-20:])
                      if path and path.exists() else "Chưa có lịch sử nộp.")
            except OSError as exc:
                print(str(exc))

    def show(self):
        display(self.panel)

    def close(self):
        self._close_tree(self.panel)
