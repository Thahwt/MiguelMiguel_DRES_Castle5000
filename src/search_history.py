"""Durable retrieval snapshots and task-scoped post-competition evaluation."""

import csv
import io
import json
import math
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from src.dres_client import to_item_name


RESULT_FIELDS = ("file_path", "caption", "bm25_score", "cosine_score", "rrf_score",
                 "hybrid_score", "siglip_score", "dinov2_score", "lexical_rank", "dense_rank")
PARAM_FIELDS = ("branch", "strategy", "lexical_query", "translate_vi", "excluded_count",
                "gallery_fingerprint", "dense_model", "translation_model")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class SearchHistory:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if version not in {0, 1} or tables - {"sessions", "searches", "ground_truth"}:
                raise ValueError("File nhật ký không đúng định dạng SearchHistory.")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS searches (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                    task_label TEXT NOT NULL, original_task_label TEXT NOT NULL,
                    kind TEXT NOT NULL, question TEXT NOT NULL, evaluation_id TEXT NOT NULL,
                    mode TEXT NOT NULL, query TEXT NOT NULL, reference_ids TEXT NOT NULL,
                    requested_top_k INTEGER NOT NULL, parameters TEXT NOT NULL,
                    started_at TEXT NOT NULL, finished_at TEXT,
                    status TEXT NOT NULL, elapsed_seconds REAL,
                    actual_lexical_query TEXT, results TEXT NOT NULL DEFAULT '[]',
                    error_type TEXT);
                CREATE INDEX IF NOT EXISTS searches_session ON searches(session_id, started_at);
                CREATE TABLE IF NOT EXISTS ground_truth (
                    session_id TEXT NOT NULL REFERENCES sessions(id), task_label TEXT NOT NULL,
                    image_id TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY(session_id, task_label, image_id));
                PRAGMA user_version=1;
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def create_session(self, name):
        name = name.strip()
        if not name:
            raise ValueError("Nhập tên phiên thi.")
        session_id = uuid.uuid4().hex
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO sessions VALUES (?,?,?)", (session_id, name, utc_now()))
        return session_id

    def sessions(self):
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute("SELECT * FROM sessions ORDER BY created_at DESC")]

    def reset_session(self, session_id):
        """Back up the database consistently, then clear only this session's retrieval data."""
        backup_dir = self.path.parent / "search_history_backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = backup_dir / f"search_history_{name}_{uuid.uuid4().hex[:12]}.sqlite"
        with closing(self._connect()) as db, db:
            # Reserve writes while a separate reader copies the last committed snapshot.
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone() is None:
                raise ValueError("Phiên cần làm mới không tồn tại.")
            with backup_path.open("xb"):
                pass
            with closing(self._connect()) as source, closing(sqlite3.connect(backup_path)) as backup:
                source.backup(backup)
            db.execute("DELETE FROM searches WHERE session_id=?", (session_id,))
            db.execute("DELETE FROM ground_truth WHERE session_id=?", (session_id,))
        return backup_path

    def start_search(self, session_id, task_label, mode, query="", reference_ids=(), top_k=100,
                     kind="KIS", question="", evaluation_id="", parameters=None):
        if mode not in {"text", "image"} or kind not in {"KIS", "QA"} or type(top_k) is not int or top_k < 1:
            raise ValueError("Thông số ghi log tìm kiếm không hợp lệ.")
        parameters = {key: value for key, value in (parameters or {}).items() if key in PARAM_FIELDS}
        references = list(dict.fromkeys(to_item_name(value) for value in reference_ids))
        search_id = uuid.uuid4().hex
        with closing(self._connect()) as db, db:
            db.execute("""INSERT INTO searches
                (id,session_id,task_label,original_task_label,kind,question,evaluation_id,
                 mode,query,reference_ids,requested_top_k,parameters,started_at,status)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                    search_id, session_id, task_label.strip(), task_label.strip(), kind, question,
                    evaluation_id, mode, query, json_text(references), top_k,
                    json_text(parameters), utc_now(), "RUNNING"))
        return search_id

    def finish_search(self, search_id, hits, elapsed_seconds, actual_lexical_query=None):
        results, seen = [], set()
        for rank, hit in enumerate(hits, 1):
            image_id = to_item_name(hit.get("imageID", hit.get("image_id", "")))
            if image_id in seen:
                raise ValueError("Kết quả tìm kiếm có ID trùng; không lưu thứ hạng sai.")
            seen.add(image_id)
            result = {"rank": rank, "imageID": image_id}
            for key in RESULT_FIELDS:
                value = hit.get(key)
                if value is not None:
                    if key not in {"file_path", "caption"}:
                        value = float(value)
                        if not math.isfinite(value):
                            raise ValueError("Điểm tìm kiếm không hữu hạn.")
                    result[key] = value
            results.append(result)
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("Thời gian tìm kiếm không hợp lệ.")
        with closing(self._connect()) as db, db:
            row = db.execute("SELECT requested_top_k,status FROM searches WHERE id=?", (search_id,)).fetchone()
            if row is None or row["status"] != "RUNNING" or len(results) > row["requested_top_k"]:
                raise ValueError("Lượt search không tồn tại, đã hoàn tất hoặc vượt top K yêu cầu.")
            db.execute("""UPDATE searches SET status='OK', results=?, elapsed_seconds=?,
                actual_lexical_query=?, finished_at=? WHERE id=?""", (
                    json_text(results), elapsed_seconds, actual_lexical_query, utc_now(), search_id))

    def fail_search(self, search_id, error):
        # Store only the exception type, never authenticated URLs or arbitrary exception bodies.
        with closing(self._connect()) as db, db:
            db.execute("""UPDATE searches SET status='ERROR',error_type=?,finished_at=?
                WHERE id=? AND status='RUNNING'""", (type(error).__name__, utc_now(), search_id))

    def searches(self, session_id):
        with closing(self._connect()) as db:
            rows = [dict(r) for r in db.execute(
                "SELECT * FROM searches WHERE session_id=? ORDER BY started_at,id", (session_id,))]
        for row in rows:
            for key in ("reference_ids", "parameters", "results"):
                row[key] = json.loads(row[key])
        return rows

    def tag_search(self, session_id, search_id, task_label):
        if not task_label.strip():
            raise ValueError("Nhãn task không được rỗng.")
        with closing(self._connect()) as db, db:
            cursor = db.execute("UPDATE searches SET task_label=? WHERE id=? AND session_id=?",
                                (task_label.strip(), search_id, session_id))
            if cursor.rowcount != 1:
                raise ValueError("Lượt tìm kiếm không thuộc phiên đang chọn.")

    def save_ground_truth(self, session_id, truth):
        normalized = {}
        for label, values in truth.items():
            label = label.strip()
            if not label or not values:
                raise ValueError("Mỗi task cần ít nhất một ID ảnh đúng.")
            normalized[label] = {to_item_name(value) for value in values}
        if not normalized:
            raise ValueError("Chưa có đáp án để lưu.")
        with closing(self._connect()) as db, db:
            for label, values in normalized.items():
                db.execute("DELETE FROM ground_truth WHERE session_id=? AND task_label=?", (session_id, label))
                db.executemany("INSERT INTO ground_truth VALUES (?,?,?,?)",
                               [(session_id, label, value, utc_now()) for value in sorted(values)])

    def ground_truth(self, session_id):
        truth = {}
        with closing(self._connect()) as db:
            for row in db.execute("SELECT task_label,image_id FROM ground_truth WHERE session_id=?", (session_id,)):
                truth.setdefault(row[0], set()).add(row[1])
        return truth


def parse_ground_truth_csv(text, session_id=None):
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    reader.fieldnames = [name.strip() for name in (reader.fieldnames or [])]
    id_column = "imageID" if "imageID" in reader.fieldnames else "image_id"
    if not {"task_label", id_column}.issubset(reader.fieldnames):
        raise ValueError("CSV cần hai cột task_label,imageID. Một task có thể có nhiều dòng ảnh đúng.")
    truth = {}
    for line, row in enumerate(reader, 2):
        if not any(str(value or "").strip() for value in row.values()):
            continue
        if session_id and (row.get("session_id") or "").strip() not in {"", session_id}:
            raise ValueError(f"Dòng {line} thuộc phiên thi khác.")
        label = (row.get("task_label") or "").strip()
        if not label:
            raise ValueError(f"Dòng {line} thiếu task_label.")
        try:
            image_id = to_item_name(row.get(id_column) or "")
        except ValueError:
            raise ValueError(f"ID ảnh không hợp lệ ở dòng {line}.") from None
        truth.setdefault(label, set()).add(image_id)
    if not truth:
        raise ValueError("CSV chưa có đáp án.")
    return truth


def evaluate_searches(records, truth, ks=(1, 5, 10, 20, 50, 100)):
    if len({r["session_id"] for r in records}) > 1:
        raise ValueError("Chỉ đối chiếu một phiên thi mỗi lần.")
    ks = sorted(set(ks))
    if not ks or any(type(k) is not int or k < 1 for k in ks):
        raise ValueError("K phải là số nguyên dương.")
    truth = {label: {to_item_name(value) for value in values} for label, values in truth.items()}
    if any(not label.strip() or not values for label, values in truth.items()):
        raise ValueError("Mỗi task cần tên và ít nhất một ID ảnh đúng.")
    for label in truth:
        evaluations = {r.get("evaluation_id", "") for r in records
                       if r["task_label"] == label and r["status"] == "OK"}
        if len(evaluations) > 1:
            raise ValueError(f"Task {label} có log từ nhiều buổi thi DRES. Sửa nhãn task ở Lịch sử để đối chiếu riêng.")
    per_search = []
    for record in records:
        correct = truth.get(record["task_label"])
        if record["status"] != "OK" or not correct:
            continue
        matches = [(i, hit["imageID"]) for i, hit in enumerate(record["results"], 1) if hit["imageID"] in correct]
        rank = matches[0][0] if matches else None
        row = {"search_id": record["id"], "task_label": record["task_label"], "query": record["query"],
               "mode": record["mode"], "branch": record["parameters"].get("branch", "image_hybrid"),
               "started_at": record["started_at"], "requested_top_k": record["requested_top_k"],
               "result_count": len(record["results"]), "best_rank": rank,
               "matched_ids": [key for _, key in matches], "matched_ranks": [i for i, _ in matches],
               "reciprocal_rank": 1 / rank if rank else 0.0}
        for k in ks:
            covered = record["requested_top_k"] >= k
            row[f"hit@{k}"] = bool(rank and rank <= k) if covered else None
            row[f"recall@{k}"] = sum(i <= k for i, _ in matches) / len(correct) if covered else None
        per_search.append(row)
    per_task = []
    for label, correct in sorted(truth.items()):
        attempts = [row for row in per_search if row["task_label"] == label]
        found = [row for row in attempts if row["best_rank"] is not None]
        best = min(found, key=lambda row: (row["best_rank"], row["started_at"])) if found else None
        max_depth = max((r["requested_top_k"] for r in attempts), default=0)
        row = {"task_label": label, "correct_ids": sorted(correct), "search_count": len(attempts),
               "best_rank": best["best_rank"] if best else None, "best_search_id": best["search_id"] if best else "",
               "best_query": best["query"] if best else "", "max_logged_top_k": max_depth,
               "reciprocal_rank": best["reciprocal_rank"] if best else 0.0}
        for k in ks:
            covered = max_depth >= k
            matched = {key for r in attempts for rank, key in zip(r["matched_ranks"], r["matched_ids"]) if rank <= k}
            row[f"hit@{k}"] = bool(matched) if covered else None
            row[f"recall@{k}"] = len(matched) / len(correct) if covered else None
        per_task.append(row)
    metrics = []
    for k in ks:
        covered = [r for r in per_task if r[f"hit@{k}"] is not None]
        metrics.append({"K": k, "eligible_tasks": len(covered), "total_tasks": len(truth),
                        "hit_rate": sum(r[f"hit@{k}"] for r in covered) / len(covered) if covered else None,
                        "mean_recall": sum(r[f"recall@{k}"] for r in covered) / len(covered) if covered else None})
    return {"per_search": per_search, "per_task": per_task, "metrics": metrics,
            "mrr_logged": sum(r["reciprocal_rank"] for r in per_task) / len(per_task) if per_task else None,
            "unlabeled_searches": sum(not r["task_label"] for r in records),
            "tasks_without_search": sum(r["search_count"] == 0 for r in per_task)}


def records_csv(rows):
    if not rows:
        return b"\xef\xbb\xbf"
    buffer = io.StringIO(newline="")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json_text(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})
    return buffer.getvalue().encode("utf-8-sig")


def flatten_results(records):
    rows = []
    for record in records:
        base = {key: record[key] for key in ("id", "session_id", "task_label", "kind", "mode", "query",
                                            "actual_lexical_query", "requested_top_k", "status", "started_at")}
        for hit in record["results"] or [{"rank": None, "imageID": ""}]:
            rows.append(dict(base, **hit))
    return rows
