"""Streamlit competition workspace; model code stays in the existing services."""

import hashlib
import json
import os
import re
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

from src.dense import MODEL as DENSE_MODEL
from src.dres_client import DEFAULT_URL, DresClient, task_kind, task_marker, to_item_name
from src.qa import evidence_image
from src.query_translation import DEFAULT_MODEL, OllamaQueryTranslator
from src.search_history import (
    SearchHistory, evaluate_searches, flatten_results, parse_ground_truth_csv, records_csv,
)
from src.search_service import SearchService
from src.vlm_qa import MAX_QA_IMAGES, QwenQASuggester


PAGE_SIZE = 12


def local_time(value):
    return datetime.fromisoformat(value).astimezone(timezone(timedelta(hours=7))).strftime("%d/%m/%Y %H:%M:%S")


@st.cache_resource(show_spinner=False)
def get_runtime(root, stamp):
    root = Path(root)
    manifest = root / "artifacts/manifest.csv"
    exclusions = root / "configs/excluded_images.json"
    fingerprint = hashlib.sha256(manifest.read_bytes() + (exclusions.read_bytes() if exclusions.exists() else b"")).hexdigest()
    service = SearchService(
        root, device=os.environ.get("DRES_DEVICE", "auto"),
        translator=OllamaQueryTranslator(model=os.environ.get("DRES_TRANSLATION_MODEL", DEFAULT_MODEL)),
        qa_suggester=QwenQASuggester(root / "artifacts/hf_cache", device=os.environ.get("DRES_QA_DEVICE", "auto")),
    )
    return SimpleNamespace(service=service, lock=threading.RLock(), fingerprint=fingerprint)


def runtime_stamp(root):
    paths = ("artifacts/manifest.csv", "configs/excluded_images.json", "artifacts/dense.sqlite",
             "artifacts/lexical.sqlite", "artifacts/image_indexes/metadata.csv",
             "artifacts/image_indexes/siglip_embeddings.npy", "artifacts/image_indexes/dinov2_embeddings.npy",
             "data/indexes/metadata.csv", "data/indexes/siglip_embeddings.npy",
             "data/indexes/dinov2_embeddings.npy")
    return tuple((p, (root / p).stat().st_mtime_ns if (root / p).exists() else None) for p in paths)


def init_state():
    defaults = {
        "kind": "KIS", "task_label": "", "question": "", "answer": "", "answer_language": "en",
        "crop": "", "active_image": "", "qa_images": [], "refs_text": "", "text_query": "",
        "bm25_query": "", "translate_vi": True, "branch": "hybrid", "strategy": "mean_embedding",
        "top_k": 10, "search_mode": "text", "results": [], "result_log_id": "", "page": 0, "prepared": None,
        "suggestion": None, "adopted_answer": None, "generated_translation": None,
        "client": None, "evaluations": [], "evaluation_id": "", "task_identity": None,
        "record_searches": False, "result_context": None,
    }
    for key, value in defaults.items():
        # Keep widget values when navigating away from their page.
        st.session_state[key] = st.session_state.get(key, value)


def invalidate():
    s = st.session_state
    s.prepared = None
    s.suggestion = None
    if s.adopted_answer is not None and s.answer == s.adopted_answer:
        s.answer = ""
    s.adopted_answer = None


def reset_task():
    invalidate()
    for key in ("answer", "question", "active_image", "crop"):
        st.session_state[key] = ""
    st.session_state.qa_images = []
    st.session_state.task_identity = None


def evaluation_changed():
    reset_task()
    st.session_state.task_label = ""


def kind_changed():
    invalidate()
    if st.session_state.kind == "KIS":
        st.session_state.qa_images = []


def translation_changed():
    if not st.session_state.translate_vi:
        query_changed()


def switch_session():
    reset_task()
    st.session_state.task_label = ""
    st.session_state.results = []
    st.session_state.result_log_id = ""
    st.session_state.result_context = None


def context():
    s = st.session_state
    return (s.log_session, s.evaluation_id, s.task_label, s.kind, s.question, s.active_image,
            s.crop, tuple(s.qa_images), s.answer_language)


def split_ids(text):
    return list(dict.fromkeys(to_item_name(v) for v in re.split(r"[,;\s]+", text.strip()) if v))


def select_image(image_id):
    invalidate()
    st.session_state.active_image = image_id
    st.session_state.crop = ""
    st.session_state.answer = ""


def add_reference(image_id):
    try:
        ids = split_ids(st.session_state.refs_text)
        if image_id not in ids:
            ids.append(image_id)
        st.session_state.refs_text = "\n".join(ids)
        st.session_state.search_mode = "image"
    except ValueError as exc:
        st.session_state.notice = ("error", str(exc))


def add_qa(image_id, service):
    try:
        image_id = service.require_searchable(image_id)
        ids = list(dict.fromkeys([*st.session_state.qa_images, image_id]))
        if len(ids) > MAX_QA_IMAGES:
            raise ValueError(f"Tối đa {MAX_QA_IMAGES} ảnh QA. Gỡ bớt ảnh trước.")
        invalidate()
        st.session_state.kind = "QA"
        st.session_state.qa_images = ids
    except ValueError as exc:
        st.session_state.notice = ("error", str(exc))


def query_changed():
    s = st.session_state
    if s.generated_translation and s.bm25_query == s.generated_translation:
        s.bm25_query = ""
    s.generated_translation = None


def translate(runtime):
    try:
        with runtime.lock:
            translated = runtime.service.translate_query(st.session_state.text_query)
        st.session_state.bm25_query = translated
        st.session_state.generated_translation = translated
    except Exception as exc:
        st.session_state.notice = ("error", str(exc))


def adopt_suggestion():
    s = st.session_state
    if s.suggestion and s.suggestion["context"] == context() and s.suggestion["result"]["answerable"]:
        s.answer = s.suggestion["result"]["answer"]
        s.adopted_answer = s.answer
        s.prepared = None


def perform_search(runtime, history):
    s = st.session_state
    mode = s.search_mode
    references = split_ids(s.refs_text) if mode == "image" else []
    params = {"branch": s.branch if mode == "text" else "image_hybrid", "strategy": s.strategy,
              "lexical_query": s.bm25_query.strip() or None, "translate_vi": s.translate_vi,
              "excluded_count": len(runtime.service.excluded_ids), "gallery_fingerprint": runtime.fingerprint,
              "dense_model": DENSE_MODEL, "translation_model": os.environ.get("DRES_TRANSLATION_MODEL", DEFAULT_MODEL)}
    # Commit the search intent first so an interrupted inference still leaves a visible record.
    search_id = None
    if s.record_searches:
        search_id = history.start_search(s.log_session, s.task_label, mode, query=s.text_query if mode == "text" else "",
            reference_ids=references, top_k=int(s.top_k), kind=s.kind, question=s.question,
            evaluation_id=s.evaluation_id, parameters=params)
    started = time.perf_counter()
    try:
        with runtime.lock:
            if mode == "text":
                hits = runtime.service.search_text(s.text_query, int(s.top_k), s.branch,
                    s.bm25_query.strip() or None, translate_vi=s.translate_vi)
                info = runtime.service.last_text_query
                lexical = info["lexical_query"] if info else None
            else:
                hits = runtime.service.search_images(references, int(s.top_k), s.strategy)
                lexical = None
        elapsed = time.perf_counter() - started
        if search_id is not None:
            history.finish_search(search_id, hits, elapsed, lexical)
    except Exception as exc:
        if search_id is not None:
            history.fail_search(search_id, exc)
        raise
    s.results = hits
    s.result_log_id = search_id or ""
    s.result_context = {"session_id": s.log_session, "task_label": s.task_label, "top_k": int(s.top_k),
                        "lexical_query": lexical, "elapsed": elapsed, "mode": mode,
                        "logged": search_id is not None}
    s.page = 0
    s.prepared = None
    s.suggestion = None


def render_sidebar(runtime, history):
    s = st.session_state
    with st.sidebar:
        st.title("Castle5000")
        st.caption(f"{len(runtime.service.rows) - len(runtime.service.excluded_ids):,} ảnh tìm kiếm · KIS / QA")
        sessions = history.sessions()
        if not sessions:
            history.create_session("Luyện tập")
            sessions = history.sessions()
        names = {r["id"]: f"{r['name']} · {local_time(r['created_at'])} · {r['id'][:6]}" for r in sessions}
        if s.get("log_session") not in names:
            s.log_session = sessions[0]["id"]
        st.selectbox("Phiên ghi log", list(names), format_func=names.get, key="log_session", on_change=switch_session)
        st.checkbox("Lưu log tìm kiếm", key="record_searches",
                    help="Bật trước lượt tìm muốn lưu. Khi tắt, query/kết quả chỉ giữ trong RAM; nhật ký nộp DRES vẫn hoạt động.")
        with st.expander("Tạo phiên thi mới"):
            with st.form("new_session", clear_on_submit=True):
                name = st.text_input("Tên phiên", placeholder="Thi chính thức / Luyện tập ngày…")
                if st.form_submit_button("Tạo phiên"):
                    s.next_session = history.create_session(name)
                    st.rerun()
        st.text_input("Tên task", key="task_label", placeholder="KIS01 / QA01", on_change=invalidate)
        st.selectbox("Loại task", ["KIS", "QA"], key="kind", on_change=kind_changed)
        if not s.task_label.strip():
            st.info("Điền tên task trước khi search để dễ đối chiếu đáp án. Lượt chưa gắn nhãn vẫn được lưu.")
        st.divider()
        with st.expander("Kết nối DRES"):
            api_url = st.text_input("DRES API", value=DEFAULT_URL, key="api_url")
            with st.form("login", clear_on_submit=True):
                username = st.text_input("Tài khoản", key="login_username")
                password = st.text_input("Mật khẩu", type="password", key="login_password")
                if st.form_submit_button("Đăng nhập"):
                    s.client = DresClient(api_url, history_path=runtime.service.root / "artifacts/dres_history.jsonl")
                    s.evaluations = []
                    s.evaluation_id = ""
                    reset_task()
                    try:
                        s.client.login(username, password)
                        st.success("Đã đăng nhập DRES.")
                    except Exception as exc:
                        st.error(str(exc))
            if st.button("Tải buổi thi", key="load_evaluations", disabled=s.client is None):
                try:
                    s.evaluations = [r for r in s.client.list_evaluations() if r.get("status") == "ACTIVE"]
                except Exception as exc:
                    st.error(str(exc))
            labels = {"": "Chọn buổi thi"}
            labels.update({r["id"]: f"{r.get('name', '')} | {r['id']}" for r in s.evaluations})
            if s.evaluation_id not in labels:
                s.evaluation_id = ""
            st.selectbox("Buổi thi DRES", list(labels), format_func=labels.get, key="evaluation_id", on_change=evaluation_changed)
            if st.button("Cập nhật task", disabled=not s.evaluation_id or s.client is None):
                try:
                    task = s.client.current_task(s.evaluation_id)
                    kind = task_kind(task)
                    identity = (s.evaluation_id, task_marker(task))
                    if identity != s.task_identity or not any(task.get(k) for k in ("id", "taskId", "name", "taskName")):
                        reset_task()
                    s.task_identity = identity
                    s.pending_task = {"kind": kind, "label": str(task.get("taskName") or task.get("name") or "")}
                    s.notice = ("info", "Đã cập nhật task. Đối chiếu tên/câu hỏi với DRES Viewer.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
        st.caption("Đang lưu vào artifacts/search_history.sqlite." if s.record_searches
                   else "Chế độ thử hệ thống: không ghi query/kết quả vào log.")
        with st.expander("Môi trường chạy"):
            st.code(sys.executable, language=None)
            st.caption("Dùng Python trong legalqa để tìm bằng GPU. Mô hình chỉ nạp khi cần.")


def render_results(runtime):
    s = st.session_state
    if not s.result_context:
        st.info("Nhập query hoặc ảnh tham chiếu rồi bấm tìm.")
        return
    info = s.result_context
    logged = info.get("logged", bool(s.result_log_id))
    label = f"Log {s.result_log_id[:10]}" if logged else "Thử hệ thống · không lưu log"
    st.caption(f"{label} · Task {info['task_label'] or '(chưa gắn nhãn)'} · "
               f"{len(s.results)} / top {info['top_k']} · {info['elapsed']:.2f}s")
    if info["lexical_query"]:
        st.caption("BM25 đã dùng: " + info["lexical_query"])
    if not s.results:
        st.warning("Không có kết quả." + (" Lượt search với 0 kết quả vẫn đã được lưu." if logged else ""))
        return
    pages = max(1, (len(s.results) + PAGE_SIZE - 1) // PAGE_SIZE)
    a, b, c = st.columns([1, 2, 1])
    if a.button("← Trước", disabled=s.page == 0):
        s.page -= 1
    if c.button("Sau →", disabled=s.page + 1 >= pages):
        s.page += 1
    b.caption(f"Trang {s.page + 1}/{pages}" + (" · Log lưu toàn bộ top K" if logged else " · Không lưu log"))
    start = s.page * PAGE_SIZE
    for offset in range(start, min(start + PAGE_SIZE, len(s.results)), 3):
        columns = st.columns(3)
        for column, index in zip(columns, range(offset, min(offset + 3, len(s.results)))):
            hit = s.results[index]
            image_id = hit["imageID"]
            with column, st.container(border=True):
                st.markdown(f"**#{index + 1} · {image_id.replace('day1_Kitchen_', '')}**")
                try:
                    with evidence_image(runtime.service.data_root, runtime.service.rows_by_id[image_id]) as image:
                        image.thumbnail((480, 270))
                        st.image(image, width="stretch")
                except (OSError, ValueError, KeyError) as exc:
                    st.error(str(exc))
                scores = [f"{label}: {hit[key]:.4f}" for key, label in (
                    ("rrf_score", "RRF"), ("cosine_score", "Cosine"), ("bm25_score", "BM25"),
                    ("hybrid_score", "RRF"), ("siglip_score", "SigLIP"), ("dinov2_score", "DINO"))
                    if hit.get(key) is not None]
                st.caption(" · ".join(scores))
                st.button("Chọn ảnh", key=f"select_{index}", on_click=select_image, args=(image_id,))
                st.button("+ Tham chiếu", key=f"ref_{index}", on_click=add_reference, args=(image_id,))
                st.button("+ Ảnh QA", key=f"qa_{index}", on_click=add_qa, args=(image_id, runtime.service))
                if hit.get("caption"):
                    with st.expander("Caption"):
                        st.write(hit["caption"])


def render_answer(runtime):
    s = st.session_state
    st.subheader("Ảnh & đáp án")
    st.text_input("Ảnh xem / KIS", key="active_image", placeholder="08_527 hoặc day1_Kitchen_08_527", on_change=invalidate)
    st.text_input("Crop (một ảnh)", key="crop", placeholder="left,top,right,bottom", on_change=invalidate)
    crop = None
    crop_valid = True
    try:
        crop = tuple(int(v.strip()) for v in s.crop.split(",")) if s.crop.strip() else None
        if s.active_image.strip():
            key = runtime.service.require_searchable(s.active_image)
            with evidence_image(runtime.service.data_root, runtime.service.rows_by_id[key], crop) as image:
                st.image(image, width="stretch")
    except (OSError, ValueError) as exc:
        crop_valid = False
        st.warning(str(exc))
    if s.kind == "QA":
        if s.active_image and st.button("Thêm ảnh đang xem vào QA", on_click=add_qa,
                                       args=(s.active_image, runtime.service)):
            pass
        st.multiselect("Ảnh cho QA (tối đa 4)", options=s.qa_images, key="qa_images",
                       max_selections=MAX_QA_IMAGES, on_change=invalidate)
        st.caption("Danh sách trống: dùng ảnh đang xem. Danh sách được giữ khi đổi query.")
        for key in s.qa_images:
            try:
                with evidence_image(runtime.service.data_root, runtime.service.rows_by_id[key]) as image:
                    image.thumbnail((160, 90))
                    st.image(image, caption=key, width=160)
            except (OSError, ValueError, KeyError) as exc:
                st.warning(str(exc))
        st.selectbox("Ngôn ngữ đáp án VLM", ["en", "vi"], key="answer_language", on_change=invalidate)
        if st.button("Gợi ý bằng VLM", key="suggest", type="primary"):
            s.prepared = None
            s.suggestion = None
            try:
                if not crop_valid:
                    raise ValueError("Sửa ảnh/crop không hợp lệ trước khi hỏi VLM.")
                ids = s.qa_images or [runtime.service.require_searchable(s.active_image)]
                signature = context()
                with st.spinner(f"VLM đang đọc {len(ids)} ảnh…"), runtime.lock:
                    result = runtime.service.suggest_answer(s.question, ids, crop=crop, answer_language=s.answer_language)
                s.suggestion = {"context": signature, "result": result}
            except Exception as exc:
                st.error(str(exc))
        if s.suggestion and s.suggestion["context"] == context():
            suggestion = s.suggestion["result"]
            st.info(suggestion["answer"] if suggestion["answerable"] else "Chưa đủ bằng chứng để trả lời.")
            st.caption(suggestion["evidence"])
            st.button("Dùng gợi ý", disabled=not suggestion["answerable"], on_click=adopt_suggestion)
        st.text_area("Đáp án QA", key="answer")
    value = s.answer if s.kind == "QA" else s.active_image
    signature = (context(), value)
    if s.prepared and s.prepared["signature"] != signature:
        s.prepared = None
    if st.button("Xem trước bài nộp", key="prepare", disabled=s.client is None):
        s.prepared = None
        try:
            if s.kind == "KIS":
                runtime.service.require_searchable(value)
            prepared = s.client.prepare(s.evaluation_id, s.task_label, s.kind, value)
            s.prepared = {"signature": signature, "value": prepared}
        except Exception as exc:
            st.error(str(exc))
    if s.prepared:
        st.json(s.prepared["value"].payload)
    submitted = st.button("Nộp lên DRES", key="submit", type="primary", disabled=s.prepared is None)
    if submitted and s.prepared is not None:
        prepared = s.prepared["value"]
        s.prepared = None
        try:
            s.submission_result = s.client.submit(prepared)
        except Exception as exc:
            s.notice = ("error", str(exc))
        st.rerun()
    if s.get("submission_result"):
        st.json(s.submission_result)


def render_search(runtime, history):
    s = st.session_state
    if s.kind == "QA":
        st.text_area("Câu hỏi QA từ Viewer", key="question", on_change=invalidate)
    left, right = st.columns([2, 1], gap="large")
    with left:
        st.subheader("Tìm kiếm")
        if not s.record_searches:
            st.info("Đang thử hệ thống: không lưu log. Bật ‘Lưu log tìm kiếm’ khi cần lưu các lượt thi.")
        st.radio("Nguồn query", ["text", "image"], format_func=lambda x: "Bằng chữ" if x == "text" else "Bằng ảnh",
                 key="search_mode", horizontal=True)
        st.number_input("Top K cần lấy và lưu log", min_value=1, max_value=1000, step=10, key="top_k")
        if s.search_mode == "text":
            st.text_area("Query", key="text_query", on_change=query_changed)
            st.checkbox("Dịch Việt → Anh cho BM25", key="translate_vi", on_change=translation_changed)
            st.button("Dịch / xem trước", on_click=translate, args=(runtime,),
                      disabled=not s.translate_vi or s.branch == "dense")
            st.text_input("Query BM25 (EN), tùy chọn ghi đè", key="bm25_query")
            st.selectbox("Nhánh tìm kiếm", ["hybrid", "lexical", "dense"], key="branch")
        else:
            st.text_area("ID ảnh tham chiếu", key="refs_text", placeholder="08_527, 08_534")
            st.selectbox("Kết hợp ảnh", ["mean_embedding", "dinov2", "siglipv2"], key="strategy")
        if st.button("Tìm kiếm & ghi log" if s.record_searches else "Tìm kiếm (không lưu log)", key="search", type="primary"):
            invalidate()
            s.results = []
            s.result_log_id = ""
            s.result_context = None
            try:
                with st.spinner("Đang tìm và lưu kết quả…"):
                    perform_search(runtime, history)
            except Exception as exc:
                st.error(str(exc))
        render_results(runtime)
    with right:
        render_answer(runtime)


def reset_history(history, session_id):
    try:
        backup = history.reset_session(session_id)
        st.session_state.results = []
        st.session_state.result_log_id = ""
        st.session_state.result_context = None
        st.session_state.page = 0
        st.session_state.prepared = None
        st.session_state.suggestion = None
        st.session_state[f"confirm_reset_{session_id}"] = False
        st.session_state.notice = ("success", f"Đã làm mới log phiên đang chọn. Bản sao trước khi làm mới: {backup}")
    except Exception as exc:
        st.session_state.notice = ("error", str(exc))


def render_history(history):
    s = st.session_state
    records = history.searches(s.log_session)
    st.subheader("Lịch sử search")
    st.caption("Lưu query gốc, BM25 thực tế, tham số, thời điểm, điểm số và thứ hạng đầy đủ. Không lưu tài khoản/mật khẩu DRES.")
    with st.expander("Làm mới log phiên đang chọn"):
        st.caption(f"Có {len(records)} lượt tìm và {len(history.ground_truth(s.log_session))} task đáp án đối chiếu. "
                   "Làm mới sẽ xóa dữ liệu này của phiên đang chọn, sau khi tạo bản sao SQLite. "
                   "Các phiên khác và nhật ký nộp DRES được giữ nguyên.")
        confirmed = st.checkbox("Tôi xác nhận làm mới log của phiên đang chọn", key=f"confirm_reset_{s.log_session}")
        st.button("Làm mới log phiên này", key="reset_history", disabled=not confirmed,
                  on_click=reset_history, args=(history, s.log_session))
    summaries = [{"search_id": r["id"], "task_label": r["task_label"], "query": r["query"] or ", ".join(r["reference_ids"]),
                  "mode": r["mode"], "top_k": r["requested_top_k"], "results": len(r["results"]),
                  "status": r["status"], "time_utc_plus_7": local_time(r["started_at"])} for r in records]
    st.dataframe(summaries, width="stretch")
    a, b = st.columns(2)
    a.download_button("Tải log JSON", json.dumps(records, ensure_ascii=False, indent=2), "search_log.json", "application/json")
    b.download_button("Tải kết quả CSV", records_csv(flatten_results(records)), "search_results.csv", "text/csv")
    if not records:
        return
    by_id = {r["id"]: r for r in records}
    selected = st.selectbox("Xem một lượt search", list(by_id),
                            format_func=lambda key: f"{local_time(by_id[key]['started_at'])} · {by_id[key]['task_label'] or '(chưa gắn nhãn)'} · {key[:8]}")
    record = by_id[selected]
    st.json({k: v for k, v in record.items() if k != "results"})
    st.dataframe(record["results"], width="stretch")
    with st.form("tag_search"):
        label = st.text_input("Gán/sửa nhãn task cho lượt này", value=record["task_label"])
        if st.form_submit_button("Lưu nhãn task"):
            history.tag_search(s.log_session, selected, label)
            st.rerun()


def render_evaluation(history, service):
    s = st.session_state
    st.subheader("Đối chiếu đáp án sau thi")
    st.caption("Đáp án được gắn với phiên ghi log đang chọn. Một task có thể có nhiều ID đúng.")
    with st.expander("Nhập đáp án cho một task", expanded=True):
        with st.form("truth_single"):
            label = st.text_input("Tên task trong đáp án", key="truth_task")
            ids = st.text_area("ID ảnh đúng", placeholder="08_527.jpg, day1_Kitchen_08_534", key="truth_ids")
            if st.form_submit_button("Lưu đáp án task"):
                try:
                    history.save_ground_truth(s.log_session, {label: split_ids(ids)})
                    st.success("Đã lưu đáp án cho task này.")
                except Exception as exc:
                    st.error(str(exc))
    with st.expander("Nhập nhiều task bằng CSV"):
        st.code("task_label,imageID\nKIS01,08_527.jpg\nKIS01,08_534.jpg\nQA01,11_2625.jpg", language="csv")
        st.download_button("Tải CSV mẫu", b"task_label,imageID\nKIS01,08_527.jpg\n", "ground_truth_template.csv", "text/csv")
        upload = st.file_uploader("CSV đáp án từ thầy", type=["csv"])
        pasted = st.text_area("Hoặc dán nội dung CSV", key="truth_csv")
        if st.button("Nạp đáp án CSV"):
            try:
                text = upload.getvalue().decode("utf-8-sig") if upload is not None else pasted
                truth = parse_ground_truth_csv(text, s.log_session)
                history.save_ground_truth(s.log_session, truth)
                st.success(f"Đã cập nhật {len(truth)} task. Các task khác được giữ nguyên.")
            except Exception as exc:
                st.error(str(exc))
    records, truth = history.searches(s.log_session), history.ground_truth(s.log_session)
    if not truth:
        st.info("Nhập ID ảnh đúng để đối chiếu với các lượt search đã lưu.")
        return
    unknown = sorted({key for values in truth.values() for key in values if key not in service.rows_by_id or key in service.excluded_ids})
    if unknown:
        st.warning("Một số ID đúng nằm ngoài gallery đang tìm hoặc đã bị loại: " + ", ".join(unknown))
    try:
        report = evaluate_searches(records, truth)
    except ValueError as exc:
        st.error(str(exc))
        return
    a, b, c, d = st.columns(4)
    a.metric("Task có đáp án", len(truth))
    b.metric("Task có log thành công", len(truth) - report["tasks_without_search"])
    c.metric("Task tìm thấy trong log", sum(r["best_rank"] is not None for r in report["per_task"]))
    d.metric("MRR theo task (phần đã lưu)", f"{report['mrr_logged']:.3f}")
    st.markdown("**Rank tốt nhất theo task**")
    st.dataframe(report["per_task"], width="stretch")
    st.markdown("**Rank trong từng lượt search**")
    st.dataframe(report["per_search"], width="stretch")
    st.dataframe(report["metrics"], width="stretch")
    st.info("Rank bắt đầu từ 1. Rank trống = chưa thấy ID đúng trong phần kết quả đã lưu. "
            "Hit@K/Recall@K chỉ tính trên task có log thành công yêu cầu ít nhất top K (eligible_tasks). "
            "Rank tốt nhất theo task là giá trị nhỏ nhất qua các query, không phải một bảng xếp hạng gộp.")
    if report["unlabeled_searches"]:
        st.warning(f"Có {report['unlabeled_searches']} lượt chưa gắn nhãn task. Sửa nhãn ở Lịch sử để đưa vào đối chiếu.")
    a, b, c = st.columns(3)
    a.download_button("Tải báo cáo từng query", records_csv(report["per_search"]), "evaluation_per_query.csv", "text/csv")
    b.download_button("Tải báo cáo theo task", records_csv(report["per_task"]), "evaluation_per_task.csv", "text/csv")
    c.download_button("Tải toàn bộ báo cáo JSON", json.dumps(report, ensure_ascii=False, indent=2), "evaluation.json", "application/json")


def run(project_root):
    st.set_page_config(page_title="Castle5000 · Search & Evaluate", page_icon="🔎", layout="wide")
    root = Path(os.environ.get("DRES_PROJECT_ROOT", str(project_root))).resolve()
    init_state()
    s = st.session_state
    if s.get("next_session"):
        s.log_session = s.pop("next_session")
        switch_session()
    if s.get("pending_task"):
        pending = s.pop("pending_task")
        s.kind, s.task_label = pending["kind"], pending["label"]
    try:
        runtime = get_runtime(str(root), runtime_stamp(root))
        history = SearchHistory(root / "artifacts/search_history.sqlite")
        render_sidebar(runtime, history)
    except Exception as exc:
        st.error(str(exc))
        st.stop()
    st.title("Search · Answer · Evaluate")
    st.caption("Truy vấn nhanh, chọn ảnh, nộp KIS/QA và giữ lại lịch sử để đối chiếu sau thi.")
    if s.get("notice"):
        level, message = s.pop("notice")
        getattr(st, level)(message)
    page = st.radio("Khu vực", ["Tìm kiếm & nộp bài", "Lịch sử search", "Đối chiếu đáp án"], horizontal=True, key="workspace_page")
    if page == "Tìm kiếm & nộp bài":
        render_search(runtime, history)
    elif page == "Lịch sử search":
        render_history(history)
    else:
        render_evaluation(history, runtime.service)
