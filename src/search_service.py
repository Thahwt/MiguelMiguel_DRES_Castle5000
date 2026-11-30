"""Read-only search adapters shared by the competition notebook UI."""

import sqlite3
import gc
import unicodedata
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from src.bm25 import search as bm25_search
from src.dense import Siglip2Encoder, embedding_config
from src.dense_store import connect, get_config, load_vectors, search, unit_vectors
from src.dres_client import to_item_name
from src.lexical_store import read_manifest
from src.image_exclusions import load_excluded_ids


def fuse_rankings(lexical, dense, captions, rrf_k=60):
    """The notebook's equal-weight reciprocal rank fusion, with stable ties."""
    merged = {}
    for hits, score_key in ((lexical, "bm25_score"), (dense, "cosine_score")):
        for rank, hit in enumerate(hits, 1):
            image_id = hit["imageID"]
            item = merged.setdefault(image_id, {
                "imageID": image_id, "file_path": hit["file_path"],
                "caption": captions.get(image_id, ""), "rrf_score": 0.0,
            })
            if item["file_path"] != hit["file_path"]:
                raise ValueError(f"Index paths disagree: {image_id}")
            item[score_key] = hit[score_key]
            item["rrf_score"] += 1 / (rrf_k + rank)
    return sorted(merged.values(), key=lambda item: (-item["rrf_score"], item["imageID"]))


class SearchService:
    """Load existing indexes once; load the text encoder only when needed."""

    def __init__(self, project_root, device="auto", local_files_only=True, translator=None, qa_suggester=None):
        self.root = Path(project_root).resolve()
        self.data_root = self.root / "data" / "Filtered_All_Data"
        self.rows = read_manifest(self.root / "artifacts/manifest.csv")
        self.rows_by_id = {row["imageID"]: row for row in self.rows}
        self.excluded_ids = load_excluded_ids(self.root / "configs/excluded_images.json", self.rows)
        self.device = device
        self.local_files_only = local_files_only
        self._captions = None
        self._dense = None
        self._encoder = None
        self._image_retriever = None
        self._translator = translator
        self.last_text_query = None
        self._qa_suggester = qa_suggester

    def require_searchable(self, image_id):
        image_id = to_item_name(image_id)
        if image_id not in self.rows_by_id:
            raise ValueError("Ảnh không có trong manifest.")
        if image_id in self.excluded_ids:
            raise ValueError(f"Ảnh đã được loại khỏi tìm kiếm (test pattern): {image_id}")
        return image_id

    def suggest_answer(self, question, image_id, crop=None, answer_language="en"):
        from src.qa import evidence_image
        from src.vlm_qa import MAX_QA_IMAGES, QwenQASuggester

        if not question.strip():
            raise ValueError("Nhập câu hỏi QA trước khi yêu cầu VLM gợi ý.")
        raw_ids = [image_id] if isinstance(image_id, str) else list(image_id)
        ids = list(dict.fromkeys(self.require_searchable(value) for value in raw_ids))
        if not 1 <= len(ids) <= MAX_QA_IMAGES:
            raise ValueError(f"Chọn từ 1 đến {MAX_QA_IMAGES} ảnh cho một lượt QA.")
        if crop is not None and len(ids) > 1:
            raise ValueError("Crop chỉ dùng với một ảnh QA. Xóa crop để hỏi nhiều ảnh.")
        with ExitStack() as stack:
            images = []
            for key in ids:
                image = evidence_image(self.data_root, self.rows_by_id[key], crop)
                stack.callback(image.close)
                images.append(image)
            # Release the text model before loading the larger VLM on an 8 GB GPU.
            if self._encoder is not None:
                self._encoder = None
                gc.collect()
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if self._qa_suggester is None:
                self._qa_suggester = QwenQASuggester(
                    self.root / "artifacts/hf_cache", local_files_only=self.local_files_only)
            options = {"answer_language": answer_language, "cropped": crop is not None}
            if len(images) > 1:
                options["image_labels"] = ids
            return self._qa_suggester.suggest(question, images[0] if len(images) == 1 else images, **options)

    def translate_query(self, query):
        if self._translator is None:
            from src.query_translation import OllamaQueryTranslator

            self._translator = OllamaQueryTranslator()
        return self._translator.translate(query)

    def _lexical_connection(self):
        path = (self.root / "artifacts/lexical.sqlite").as_uri()
        return sqlite3.connect(path + "?mode=ro", uri=True)

    def _load_captions(self):
        if self._captions is not None:
            return
        with closing(self._lexical_connection()) as db:
            captions = {item[0]: item[1:] for item in db.execute(
                "SELECT imageID, file_path, sha256, caption FROM captions")}
            indexed = {item[0]: item[1:] for item in db.execute(
                "SELECT imageID, file_path, caption FROM caption_fts")}
        for row in self.rows:
            saved = captions.get(row["imageID"])
            if (saved is None or saved[:2] != (row["file_path"], row["sha256"])
                    or indexed.get(row["imageID"]) != (
                        row["file_path"], unicodedata.normalize("NFC", saved[2]))):
                raise ValueError("BM25 không khớp manifest. Cập nhật caption và build lại BM25.")
        if set(indexed) != set(self.rows_by_id):
            raise ValueError("BM25 chứa ID khác manifest. Hãy build lại BM25.")
        self._captions = {key: value[2] for key, value in captions.items()}

    def _load_dense(self):
        if self._dense is not None:
            return
        with closing(connect(self.root / "artifacts/dense.sqlite", readonly=True)) as db:
            config = get_config(db)
            if config != embedding_config(config["revision"], config["inference_dtype"]):
                raise ValueError("Cấu hình dense khác index. Hãy chọn kernel legalqa.")
            documents, vectors = load_vectors(db, self.rows, config["dimension"])
        self._dense = config, documents, vectors

    def search_text(self, query, top_k=20, branch="hybrid", lexical_query=None, translate_vi=False):
        self.last_text_query = None
        query = query.strip()
        if not query:
            raise ValueError("Nhập query trước khi tìm kiếm.")
        if top_k < 1 or branch not in {"hybrid", "lexical", "dense"}:
            raise ValueError("top_k phải > 0; nhánh tìm kiếm: hybrid / lexical / dense.")
        lexical, dense = [], []
        candidate_k = max(200, top_k)
        bm25_query = (lexical_query or "").strip()
        translated = False
        if branch in {"hybrid", "lexical"}:
            self._load_captions()
            if not bm25_query:
                bm25_query = self.translate_query(query) if translate_vi else query
                translated = translate_vi
            self.last_text_query = {"query": query, "lexical_query": bm25_query, "translated": translated}
            with closing(self._lexical_connection()) as db:
                lexical = bm25_search(db, bm25_query, candidate_k, excluded_ids=self.excluded_ids)
        if branch in {"hybrid", "dense"}:
            self._load_dense()
            if self._qa_suggester is not None:
                self._qa_suggester.unload()
            config, documents, vectors = self._dense
            if self._encoder is None:
                self._encoder = Siglip2Encoder(
                    config["revision"], self.device, self.root / "artifacts/hf_cache",
                    local_files_only=self.local_files_only,
                )
            query_vector = self._encoder.text_features([query])[0]
            dense = search(documents, vectors, query_vector, candidate_k, excluded_ids=self.excluded_ids)
        if branch == "hybrid":
            return fuse_rankings(lexical, dense, self._captions)[:top_k]
        return (lexical if branch == "lexical" else dense)[:top_k]

    def _load_image_retriever(self):
        if self._image_retriever is not None:
            return
        import pandas as pd

        from src.image2image import ImageToImageRetriever

        directory = self.root / "artifacts/image_indexes"
        if not (directory / "metadata.csv").exists():
            directory = self.root / "data/indexes"
        metadata = pd.read_csv(directory / "metadata.csv").reset_index(drop=True)
        ids = [to_item_name(value) for value in metadata["image_id"]]
        if len(ids) != len(set(ids)) or set(ids) != set(self.rows_by_id):
            raise ValueError("Index image-to-image không khớp ID trong manifest.")
        # Resolve current paths through the manifest.
        metadata["image_id"] = ids
        metadata["file_name"] = [Path(self.rows_by_id[key]["file_path"]).name for key in ids]
        metadata["image_path"] = [str(self.data_root / self.rows_by_id[key]["file_path"]) for key in ids]
        vectors = []
        for name in ("siglip", "dinov2"):
            matrix = np.load(directory / f"{name}_embeddings.npy", allow_pickle=False)
            if matrix.ndim != 2 or matrix.shape[0] != len(ids) or matrix.shape[1] < 1:
                raise ValueError(f"Index {name} có số vector/kích thước không hợp lệ.")
            vectors.append(unit_vectors(matrix, matrix.shape[1]))
        self._image_retriever = ImageToImageRetriever(metadata, *vectors, excluded_image_ids=self.excluded_ids)

    def search_images(self, reference_ids, top_k=20, strategy="mean_embedding"):
        if top_k < 1 or strategy not in {"mean_embedding", "dinov2", "siglipv2"}:
            raise ValueError("top_k hoặc chiến lược tìm ảnh không hợp lệ.")
        ids = list(dict.fromkeys(self.require_searchable(value) for value in reference_ids))
        if not ids or any(key not in self.rows_by_id for key in ids):
            raise ValueError("Chọn ít nhất một ảnh tham chiếu có trong manifest.")
        self._load_image_retriever()
        hits = self._image_retriever.retrieve(ids, top_k=top_k, strategy=strategy)
        return [dict(hit, imageID=to_item_name(hit["image_id"]),
                     file_path=self.rows_by_id[to_item_name(hit["image_id"])]["file_path"])
                for hit in hits]
