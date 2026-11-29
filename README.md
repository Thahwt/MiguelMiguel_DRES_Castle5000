# Castle5000: dataset manifest

## Streamlit: tìm kiếm, nộp bài và đối chiếu sau thi

Chạy từ thư mục gốc dự án, bằng Python của môi trường `legalqa` để dùng GPU:

```powershell
conda activate legalqa
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Mở địa chỉ Streamlit in trong terminal (mặc định `http://localhost:8501`).
App có ba khu vực: **Tìm kiếm & nộp bài**, **Lịch sử search**, **Đối chiếu đáp án**.
Chọn/tạo **Phiên ghi log** riêng cho mỗi buổi thi và điền **Tên task** trước khi
tìm. Có thể tìm bằng chữ, dịch Việt → Anh cho BM25, tìm image-to-image, xem ảnh/
crop, chọn tối đa 4 ảnh QA, dùng VLM gợi ý rồi xem trước/nộp KIS hoặc QA trên DRES.
Các model/index được dùng lại giữa những lần Streamlit chạy lại giao diện;
thao tác phân trang, chọn ảnh, xem lịch sử không tự chạy lại search. Model dùng
chung có khóa để tránh hai thao tác tìm kiếm/VLM đồng thời giải phóng model của nhau.

### Nhật ký query và kết quả

Mặc định app ở **chế độ thử, không lưu lượt tìm**. Bật **Lưu log tìm kiếm** ở
sidebar trước khi thi hoặc khi muốn ghi lại kết quả. Khi tắt, search/phân trang/
QA vẫn hoạt động nhưng query và kết quả chỉ ở RAM; không lưu bù các lượt đã
chạy khi tắt. Nhật ký nộp DRES tiếp tục hoạt động riêng.

Để làm mới dữ liệu test, vào **Lịch sử search → Làm mới log phiên đang chọn**,
xác nhận đúng phiên rồi bấm **Làm mới log phiên này**. App sao lưu SQLite vào
`artifacts/search_history_backups/`, sau đó xóa các lượt search và đáp án đối
chiếu của phiên đó. Các phiên khác và `dres_history.jsonl` được giữ nguyên.

`artifacts/search_history.sqlite` lưu bền vững từng lượt search: phiên, task,
câu hỏi QA, loại truy vấn, query gốc, query BM25 thực tế/bản dịch, ảnh tham chiếu,
tham số, dấu vân tay gallery, thời điểm UTC, thời gian chạy, trạng thái và toàn bộ
top K trả về theo đúng thứ tự, ID, đường dẫn, điểm số. **Top K mặc định 100**,
hiển thị 12 ảnh/trang nhưng lưu cả 100 kết quả nếu truy vấn trả đủ. Không cần
tìm lại sau khi có đáp án. Log giữ cả lượt 0 kết quả, lỗi và lượt đang chạy bị
gián đoạn. Tài khoản/mật khẩu/session đăng nhập DRES không được ghi vào log search.
`session_id` trong file xuất là ID phiên ghi log của app. Giao diện hiển thị giờ
UTC+7; các timestamp gốc trong SQLite/JSON giữ UTC để đối chiếu nhất quán.

Trong **Lịch sử search**, tải JSON hoặc CSV của toàn bộ kết quả. Có thể gán/sửa
nhãn task cho lượt chưa gắn nhãn; nhãn gốc và thứ hạng vẫn được giữ. Nhật ký nộp
DRES tiếp tục nằm ở `artifacts/dres_history.jsonl`. Các file SQLite được bỏ qua
bởi git. Logging này ghi các lượt tìm mới trong app Streamlit.

### Đáp án thầy cung cấp và rank đã tìm được

Trong **Đối chiếu đáp án**, nhập ID đúng cho từng task hoặc tải/dán CSV UTF-8:

```csv
task_label,imageID
KIS01,08_527.jpg
KIS01,day1_Kitchen_08_534
QA01,11_2625.jpg
```

Một task có thể có nhiều ID đúng, mỗi ID một dòng. Hỗ trợ tên ngắn/full ID và
giữ nguyên số 0 đầu. Tên task phải khớp log; nếu file có cột `session_id`, giá
trị phải khớp phiên đang chọn. Nạp đáp án chỉ cập nhật các task có trong file,
giữ các task khác. Nếu dùng lại tên task ở nhiều buổi DRES trong cùng phiên,
app yêu cầu sửa nhãn trước khi đối chiếu để tránh gộp nhầm.

Báo cáo cho biết **rank ảnh đúng trong từng query**, các ID/rank đã khớp và
**rank tốt nhất theo task** (giá trị nhỏ nhất qua các lần tìm). Ví dụ query A
tìm đúng ở rank 37, query B ở rank 8 thì báo cáo từng query là 37/8, còn best
rank của task là 8. Có Hit@1/5/10/20/50/100, Recall@K theo tập ID đã nhập và
MRR theo best rank trong phần log. Có thể tải báo cáo CSV/JSON.

**Giới hạn đánh giá:** rank trống nghĩa là chưa thấy trong phần top K đã lưu,
không kết luận ảnh không tồn tại trong gallery. Hit@K/Recall@K chỉ dùng task
có ít nhất một lượt search thành công yêu cầu top K trở lên; cột `eligible_tasks`
cho biết số task đủ độ sâu. Lượt chỉ lưu top 20 không được mặc định tính là
miss ở Hit@100. MRR dùng phần kết quả đã lưu, task chưa có log/không thấy có
giá trị 0; đây không phải MRR trên toàn bộ gallery hay điểm chấm đáp án QA của DRES.

## UI tìm kiếm và nộp bài KIS / QA

Danh sách `configs/excluded_images.json` hiện loại **50 ảnh test pattern CASTLE**
khỏi BM25, dense và image-to-image, còn **4.950 ảnh tìm kiếm**. Bộ lọc áp dụng
trước top K ở các hàm search dùng chung, bao gồm các notebook retrieval cũ.
Ảnh gốc, manifest, caption và embedding được giữ nguyên; không cần embed lại
hay thay đổi thứ tự các dòng vector. Khôi phục bằng cách đặt `enabled: false`
trong file JSON (cú pháp JSON: `"enabled": false`) rồi khởi tạo lại service/UI.
Sau khi cập nhật code, restart kernel và Run All để nạp các hàm search mới.

Mở `competition_ui.ipynb`, chọn kernel **legalqa**, rồi **Run All**. Nhập query,
chọn Top K và nhánh Hybrid/BM25/SigLIP2. Bấm **+ Tham chiếu** trên các ảnh kết quả
để tìm ảnh tương tự bằng SigLIP2 + DINOv2; hỗ trợ một/nhiều ID và relevance feedback.
Kết quả có phân trang, điểm số, nút chọn ảnh, xem ảnh lớn và crop.

Mở **Kết nối DRES** để đăng nhập, chọn buổi thi, bấm **Cập nhật task** và đối chiếu
tên task với Viewer. Với KIS chọn ảnh; với QA nhập đáp án từ ảnh. Bấm
**Xem trước bài nộp → Nộp lên DRES** ngay trên UI. Đổi nội dung/task phải xem trước
lại. Dùng chung cơ chế kiểm tra task và lịch sử chống nộp trùng của `DresClient`.
Không cần chuyển qua ba notebook cũ hay chạy lại code khi đổi query.

UI dùng các index hiện có, không build lại dữ liệu. Tìm bằng ảnh chỉ nhận ảnh
trong manifest; crop dùng để xem, KIS nộp ảnh gốc. Mặc định chỉ dùng checkpoint
đã tải và nạp mô hình chữ ở lần tìm Hybrid/SigLIP2 đầu tiên. Không thêm dependency.

### Query tiếng Việt → tiếng Anh cho BM25

UI mặc định dịch query Việt → Anh bằng Ollama local (`qwen2.5:3b`) trước khi tìm
BM25; SigLIP2 giữ query gốc. Mở Ollama hoặc chạy `ollama serve`, kiểm tra model
có sẵn bằng `ollama list`. Không cần API key, không tự tải model. Dùng nút
**Dịch / xem trước** để kiểm tra và sửa bản dịch trong ô **BM25 (EN)**; ô này có
nội dung sẽ ghi đè bước dịch. Query đã là tiếng Anh có thể tắt dịch để tìm nhanh.

Module `src/query_translation.py` cache tối đa 128 bản dịch trong RAM, chạy CPU
mặc định để dành VRAM cho tìm ảnh. Đổi model/GPU dịch trong ô setup notebook.
Nếu dịch lỗi, UI hiển thị lỗi để thử lại hoặc nhập BM25 tiếng Anh thủ công.
Bản dịch tự sinh được xóa khi đổi query gốc; query BM25 sửa tay được giữ lại.
Khi gọi `SearchService.search_text` ngoài UI, bật dịch bằng `translate_vi=True`.

### VLM gợi ý đáp án QA

Trong task QA, nhập câu hỏi từ Viewer và chọn ảnh bằng chứng, rồi bấm
**Gợi ý bằng VLM**. Model local `Qwen/Qwen2.5-VL-3B-Instruct` đọc trực tiếp ảnh
và trả đáp án ngắn kèm bằng chứng; hỗ trợ câu hỏi Việt/Anh, mặc định đáp án
tiếng Anh. Chọn ngôn ngữ đáp án trên UI. Bấm **Dùng gợi ý** để đưa câu trả lời
vào ô đáp án, kiểm tra/sửa rồi **Xem trước bài nộp → Nộp lên DRES**.

Bấm **+ Ảnh QA** trên các kết quả để gom **1–4 ảnh**, hoặc **Thêm ảnh đang xem**.
Danh sách có thumbnail/ID, nút gỡ từng ảnh và xóa toàn bộ. VLM đọc chung các ảnh
trong một lượt, kèm nhãn ảnh để đối chiếu bằng chứng. Danh sách được giữ khi
đổi query/trang kết quả và xóa khi đổi buổi thi/task hoặc chuyển KIS. Danh sách
trống thì dùng ảnh đang xem như trước. **+ Tham chiếu** dành cho image-to-image.
Model được yêu cầu tránh cộng lặp số người giữa các frame và báo không đủ bằng
chứng khi các ảnh cho đáp án mâu thuẫn; vẫn cần người kiểm tra gợi ý.

Module `src/vlm_qa.py` dùng lại loader caption, chỉ nạp checkpoint local khi
cần và không thay đổi caption/index. Crop chỉ hỗ trợ một ảnh; xóa crop khi hỏi
nhiều ảnh, toàn cảnh hoặc tổng số người. Đổi ảnh/câu hỏi/crop/task/ngôn ngữ sẽ xóa
gợi ý cũ. Đáp án dùng nguyên từ gợi ý cũng được xóa nếu ngữ cảnh đổi; bản đã
sửa tay được giữ lại. VLM có thể báo chưa đủ bằng chứng để trả lời.

SigLIP2 và VLM được giải phóng/nạp luân phiên, giữ index trong RAM. VLM dùng
Accelerate để chia trọng số GPU/CPU cho máy 8 GB VRAM. Cấu hình `QA_MODEL`,
`QA_DEVICE`, `QA_MAX_NEW_TOKENS` ở ô setup notebook. Không cần API key/Ollama
cho VLM; dùng cache `artifacts/hf_cache`. Sau khi cập nhật code, restart kernel
và Run All. Chạy `python -m pip install -r requirements.txt` nếu thiếu Accelerate.

Pipeline hiện có: quét ảnh, tạo manifest, VLM caption, tìm kiếm hybrid BM25 trên
caption + SigLIP 2 Large, VLM gợi ý QA có người kiểm tra và notebook client nộp KIS/QA lên DRES.

## Cài đặt và chạy

```powershell
python -m pip install -r requirements.txt
python src/dataset.py
```

## Dữ liệu

```text
data/
  Batch1/*.jpg
  Batch2/Batch2/*.jpg
  Batch3/*.jpg
```

Chuong trinh quet de quy, nen van doc duoc Batch2 long hai cap. Khong doi ten,
di chuyen hoac chinh sua anh goc.

## Chay

Can Python 3.11+ va Pillow (de kiem tra cau truc va giai ma toan bo anh).

```powershell
python -m pip install -r requirements.txt
python src/dataset.py
```

Mac dinh doc thu muc `data` va ghi `artifacts/manifest.csv` tuong doi voi vi tri
du an, khong phu thuoc thu muc dang chay lenh. Cac duong dan tuy chinh duoc tinh
theo thu muc dang chay lenh:

```powershell
python src/dataset.py --data-root data --output artifacts/manifest.csv --expected-count 5000
```

Mặc định bắt buộc đủ 5.000 ảnh. Để thử với tập con, truyền số ảnh mong đợi qua
`--expected-count N`, hoặc `--expected-count 0` để tắt kiểm tra số lượng.
Thư mục rỗng vẫn bị từ chối. Chỉ quét `.jpg`, `.jpeg`, `.png` (không phân biệt
hoa thường); các file khác bị bỏ qua.

## Schema CSV

| Cột | Ý nghĩa |
| --- | --- |
| `imageID` | ID để nộp DRES: `day1_Kitchen_` + tên file bỏ đuôi; giữ nguyên số 0 đầu |
| `file_path` | Đường dẫn tương đối với **data-root**, dùng dấu `/` |
| `collection` | Luôn là `castle5000` |
| `batch` | Thư mục đầu tiên bên dưới data-root, ví dụ `Batch2` |
| `hour` | Phần HH trong tên file, số nguyên 0-23 |
| `frame_index` | Phần frame trong tên file, số nguyên; không phải timestamp |
| `width`, `height` | Kích thước pixel đọc từ ảnh |
| `size_bytes` | Dung lượng file |
| `sha256` | Hash nội dung file để đối chiếu dữ liệu |

Ví dụ: `data/Batch2/Batch2/11_2625.jpg` có `file_path` là
`Batch2/Batch2/11_2625.jpg`, `imageID` là `day1_Kitchen_11_2625`.
Đây là manifest tự tạo theo quy tắc tên trong PDF, không phải metadata chính
thức của BTC; không suy diễn nhãn ngữ cảnh từ nội dung ảnh.

Mỗi đường dẫn ảnh được khôi phục bằng `Path(data_root) / row["file_path"]`.
Thứ tự dòng ổn định theo đường dẫn. Không dùng số thứ tự dòng làm ID nộp bài.

## Kiểm tra và lỗi

- Từ chối tên không đúng `HH_frame`, giờ ngoài 00-23, ID trùng giữa các batch,
  ảnh hỏng/không giải mã được, symlink ảnh, và số lượng không khớp.
- Nếu có lỗi, thoát với mã 1 và không ghi đè manifest cũ. Chỉ hiển thị tối đa
  20 chi tiết lỗi. Manifest hợp lệ được thay thế bằng thao tác atomic.
- File có nội dung trùng nhau nhưng khác ID vẫn được giữ; số bản trùng được
  báo ở console. Không tự động xóa ảnh vì các frame khác nhau có thể giống nhau.
- Không thay đổi dữ liệu trong lúc đang quét.

Chạy kiểm tra:

```powershell
python -m unittest discover -s tests -v
```

## VLM caption và BM25

Chạy các lệnh sau từ thư mục gốc dự án (dùng `python -m src...`). Mô hình mặc
định là [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct),
chạy local, không cần API key. Lần đầu sẽ tải trọng số nhiều GB vào
`artifacts/hf_cache/`; cần Internet, dung lượng đĩa và RAM/VRAM phù hợp.

```powershell
python -m pip install -r requirements-caption.txt
# Thử 20 ảnh mới trước, đọc caption để kiểm tra chất lượng:
python -m src.caption --device cuda --limit 20
# Chỉ mục thử nghiệm, cho phép chưa có caption toàn bộ manifest:
python -m src.bm25 build --allow-partial
python -m src.bm25 search "người mặc áo đỏ cạnh tủ lạnh" --top-k 10
# Tiếp tục các ảnh còn thiếu, sau khi đã kiểm tra caption:
python -m src.caption --device cuda
# Bản đầy đủ: bắt buộc mọi ảnh trong manifest đều có caption khớp hash/đường dẫn:
python -m src.bm25 build
```

`--device auto` (mặc định) chọn CUDA nếu PyTorch hỗ trợ; ngược lại dùng CPU.
Máy có GPU NVIDIA nhưng bản PyTorch CPU vẫn không dùng được GPU. Kiểm tra bằng
`python -c "import torch; print(torch.cuda.is_available())"`; cài bản PyTorch
phù hợp theo [hướng dẫn chính thức](https://pytorch.org/get-started/locally/).
CPU chạy được nhưng chậm và cần nhiều RAM; không nên chạy 5.000 ảnh bằng CPU
trước khi đo thời gian trên tập nhỏ. Chưa có cam kết về batch size/VRAM cho mọi máy.

### Cách lưu và tiếp tục

- `artifacts/lexical.sqlite` chứa bảng `captions`, `metadata` và chỉ mục
  `caption_fts`. Không cần dịch vụ database, không dùng pickle.
- Mỗi ảnh có `imageID`, `file_path`, `sha256`, `caption`; giữ quan hệ với manifest.
  Caption lưu ngay sau từng ảnh. Chạy lại sẽ bỏ qua các ảnh đã hoàn thành.
- Chỉ tái sử dụng caption cho file có SHA-256 giống hệt; không tái sử dụng cho
  ảnh chỉ gần giống nhau. Mỗi `imageID` vẫn có bản ghi riêng.
- Prompt, model, revision, giới hạn pixel/token được lưu trong metadata. Nếu đổi
  model, prompt hay cấu hình tiền xử lý, dùng `--db artifacts/lexical_v2.sqlite`
  để tránh trộn caption. Riêng `--max-new-tokens` được phép đổi trên cùng database;
  caption hoàn chỉnh đã lưu được giữ lại, cấu hình cũ lưu trong metadata history.
  Có thể truyền `--revision <commit-hash>` để ghim phiên bản mô hình; mặc định
  `main` có thể thay đổi theo thời gian. Prompt lưu trực tiếp trong `src/caption.py`.
- Thêm/sửa caption làm mất hiệu lực index cũ; chạy lại `bm25 build`.
  Build chỉ mục diễn ra trong transaction, lỗi sẽ rollback.
- `--limit` là số caption **mới** trong lần chạy, không phải tổng số ảnh đích.
  Chỉ chạy một tiến trình ghi caption/index cho mỗi database tại một thời điểm.
- `--manifest`, `--data-root`, `--db`, `--cache-dir` cho phép đổi vị trí.

Xem caption đã tạo:

```powershell
python -c "import sqlite3; c=sqlite3.connect('artifacts/lexical.sqlite'); print(*c.execute('SELECT imageID, caption FROM captions LIMIT 5'), sep='\n')"
```

### Thiết kế và giới hạn

Để đổi **chỉ prompt** và tiếp tục dùng database hiện có:

```powershell
python -m src.caption --device cuda --db artifacts/lexical.sqlite --allow-prompt-change
```

Caption đã có được giữ nguyên; prompt mới chỉ dùng cho ảnh chưa hoàn thành.
Cấu hình trước đó được lưu trong `caption_config_history`. Sau khi chấp nhận
prompt mới, lần chạy tiếp theo không cần flag nếu prompt không đổi nữa. Flag
không cho phép đổi model, ngôn ngữ hoặc tiền xử lý. Database sẽ chứa caption
từ nhiều phiên bản prompt; cache theo hash bị tắt khi lịch sử có prompt khác
để ảnh mới không nhận nhầm caption từ prompt cũ. Build lại BM25 sau khi bổ sung
caption bằng `python -m src.bm25 build --db artifacts/lexical.sqlite`.

- Một caption tiếng Việt ngắn cho mỗi ảnh, ưu tiên người, trang phục, đồ vật,
  tư thế, vị trí. Đây là dự đoán từ một ảnh tĩnh, không phải ground truth QA.
  Chưa tạo tags/OCR riêng để giữ baseline đơn giản.
- Inference từng ảnh, nạp mô hình một lần, `inference_mode`, không sampling;
  giới hạn pixel để kiểm soát bộ nhớ. Ngân sách mặc định 768 token; nếu chạm
  giới hạn, tự thử lại một lần với ngân sách gấp đôi. Nếu vẫn chưa hoàn chỉnh,
  báo lỗi thay vì lưu văn bản bị cắt. Có thể tăng `--max-new-tokens` và chạy lại
  trên cùng database, không cần xóa caption đã lưu.
  Khi cả hai lần đều chạm giới hạn, văn bản đầu ra nguyên gốc (giữ token đặc biệt),
  token IDs, số token, prompt và đường dẫn ảnh được lưu vào file JSON riêng trong
  `artifacts/caption_errors/`. Terminal in đường dẫn file để mở kiểm tra. Mỗi lần lỗi
  tạo file mới; caption lỗi không được đưa vào bảng captions hoặc BM25.
- BM25 dùng SQLite FTS5, **tách theo âm tiết Unicode**, chuẩn hóa NFC, giữ dấu
  tiếng Việt; chưa dùng bộ tách từ tiếng Việt. Query nên bằng tiếng Việt có dấu.
- Query được chuyển thành các token literal nối bằng OR để thu hồi rộng;
  không diễn giải toán tử FTS do người dùng nhập. Chưa bỏ stopword, dịch query,
  hiểu từ đồng nghĩa hay rerank. Các caption trùng từ chung có thể lên kết quả.
- `bm25_score` của SQLite **càng nhỏ càng tốt** (thường âm). Chỉ trả ảnh có từ
  khớp, không bổ sung ảnh điểm 0 chỉ để đủ top-k.
- Đường dẫn kết quả tương đối với data-root. Nên đánh giá Recall@K bằng query
  có ảnh đúng trước khi mở rộng. Nhánh dense bên dưới chạy độc lập; notebook
  `hybrid_retrieval.ipynb` hỗ trợ gộp hai nhánh bằng RRF.

### Trạng thái kiểm tra trên máy phát triển

28 kiểm thử đã đạt trong môi trường `legalqa`: gồm 5 kiểm thử manifest,
11 kiểm thử nhánh lexical/generation và 12 kiểm thử dense.
Kiểm thử dùng caption giả lập trong thư mục tạm để xác minh resume, cache hash,
kiểm tra cấu hình, toàn vẹn dữ liệu và BM25 thật của SQLite; không tạo caption
giả vào dữ liệu dự án. Database thực tế đã có 5.000 caption tiếng Anh và 5.000
bản ghi trong BM25, khớp ID/đường dẫn/hash của manifest. Chưa đánh giá Recall@K.

Máy có RTX 4060 Laptop 8 GB. Môi trường `legalqa` đã được người dùng xác nhận
có PyTorch `2.12.1+cu130`, CUDA khả dụng. Hãy kích hoạt đúng môi trường này
trước khi cài dependencies hoặc chạy caption. Python hệ thống mà agent dùng
để kiểm thử là một môi trường khác, có PyTorch bản CPU.

Kiểm tra interpreter và CUDA trong terminal đang chạy:

```powershell
python -c "import sys, torch; print(sys.executable); print(torch.__version__, torch.cuda.is_available())"
```

`--device cpu` vẫn được hỗ trợ nhưng chậm và dùng nhiều RAM hơn.

## Dense embedding và retrieval bằng SigLIP 2 Large

Checkpoint: [google/siglip2-large-patch16-384](https://huggingface.co/google/siglip2-large-patch16-384),
FixRes 384 × 384, patch 16, vector ảnh/văn bản **1.024 chiều**. Tên Large ~303M
chỉ quy mô vision encoder; checkpoint gồm cả text encoder khoảng 0,9B tham số,
file trọng số khoảng 3,53 GB. Nhánh này encode **ảnh gốc**, không encode caption.

Chạy từ thư mục gốc dự án, dùng môi trường `legalqa` có PyTorch CUDA:

```powershell
conda activate legalqa
python -m pip install -r requirements-dense.txt
# Thử 24 ảnh; --limit tính số bản ghi MỚI trong lần chạy:
python -m src.dense build --device cuda --batch-size 8 --limit 24
python -m src.dense search "a person wearing a red shirt near the refrigerator" --device cuda --allow-partial --top-k 10
# Tiếp tục toàn bộ các ảnh còn thiếu:
python -m src.dense build --device cuda --batch-size 8
python -m src.dense search "a person washing dishes at the sink" --device cuda --top-k 10
```

Không cần tạo chỉ mục ANN riêng: với 5.000 ảnh, NumPy tính cosine chính xác trên
ma trận 5.000 × 1.024, khoảng 20,5 MB vector float32. Kết quả JSON gồm `imageID`,
`file_path` tương đối với data-root và `cosine_score` **càng lớn càng tốt**.
Đây là độ tương đồng, không phải xác suất. Dùng câu mô tả ngắn; có thể thử tiếng
Anh và tiếng Việt rồi đánh giá bằng tập query có đáp án. Chưa có dịch query,
rerank, fusion với BM25 hoặc cam kết chất lượng truy hồi.

### Lưu, resume và kiểm tra tính nhất quán

- `artifacts/dense.sqlite` chứa `embeddings` và `dense_metadata`; lưu vector
  float32 little-endian được chuẩn hóa L2, cùng ID/đường dẫn/SHA-256. Database
  lexical hiện có không được dùng để lưu dense vectors.
- Commit mỗi batch. Nếu lỗi hoặc dừng giữa chừng, các batch đã commit vẫn còn;
  chạy lại cùng lệnh để tiếp tục. Nếu thiếu VRAM, giảm `--batch-size` xuống 4
  hoặc 1. Không chạy nhiều tiến trình ghi vào cùng dense database.
- Kiểm tra SHA-256 của mọi ảnh, kể cả ảnh đã có vector, trước khi inference.
  Khi manifest thay đổi, ảnh thiếu hoặc khác đường dẫn/hash được encode lại;
  các bản ghi ngoài manifest không được đưa vào kết quả tìm kiếm. Không sửa
  dữ liệu ảnh trong lúc pipeline đang chạy.
- Ảnh có byte giống hệt được tái sử dụng vector theo SHA-256, nhưng từng
  `imageID` vẫn có bản ghi riêng. Không tái sử dụng cho ảnh chỉ gần giống nhau.
- Mặc định ghim commit `1b426889ea62b5a72bf9839009a1b184bfc9c178`; processor và
  cả hai encoder dùng cùng commit. `--revision` chỉ nhận full commit hash.
  Đổi commit/cấu hình/phiên bản Transformers hoặc dtype khi build phải dùng
  database khác qua `--db`, tránh trộn vector từ các cấu hình khác nhau.
- CUDA dùng BF16 nếu hỗ trợ, nếu không dùng FP16; CPU dùng FP32. Có thể search
  trên CPU với database tạo bằng CUDA; sai khác số học nhỏ có thể đổi thứ hạng
  của các ảnh có điểm rất sát nhau. Build resume cần cùng dtype đã lưu.
- Văn bản được chuyển chữ thường, padding đến 64 token và truncate tại 64
  token theo cấu hình SigLIP 2. Không thêm prompt phân loại ảnh vào query.
- Search mặc định yêu cầu mọi dòng manifest có vector khớp đường dẫn/hash.
  `--allow-partial` chỉ tìm trong phần đã hoàn thành. Search không đọc lại byte
  ảnh; nếu đã chỉnh ảnh, cần tạo lại manifest và chạy build trước khi search.
- `--manifest`, `--data-root` (build), `--db`, `--cache-dir`, `--device` hỗ trợ
  đổi vị trí/chế độ chạy. Đường dẫn mặc định neo tại thư mục dự án; đường dẫn
  tùy chỉnh tính theo thư mục chạy lệnh. Trọng số tải vào `artifacts/hf_cache/`.
  Sau khi tải xong, thêm `--local-files-only` để chạy hoàn toàn từ cache, không
  cần truy cập Hugging Face.
- Dùng `python -m src.dense ...` để chạy. Transformers 4 trả feature Tensor,
  Transformers 5 trả `pooler_output`; pipeline xử lý cả hai API.

Kiểm thử dùng vector giả lập trong thư mục tạm để kiểm tra resume, cache hash,
rollback batch lỗi, vector không hợp lệ/hỏng, thay đổi cấu hình/ảnh, manifest
chưa đủ và cosine ranking thực bằng NumPy. Chúng không thay thế đánh giá
chất lượng mô hình trên query có đáp án.

### Kết quả chạy thực ngày 21/11/2026 (Asia/Bangkok)

- Hoàn thành **5.000/5.000 ảnh**, gồm 4.968 hash ảnh khác nhau, trên RTX 4060
  Laptop 8 GB, BF16, batch size 8, Transformers 5.15.0 trong `legalqa`.
- `artifacts/dense.sqlite`: 23.646.208 byte; ma trận vector 5.000 × 1.024.
  Mọi ID/đường dẫn/hash khớp manifest, vector đều hữu hạn; norm L2 lưu thực tế
  từ 0,99999988 đến 1,00000012. SQLite `integrity_check` trả `ok`.
- Đã thử truy vấn tiếng Anh và tiếng Việt trên toàn bộ tập. Chạy lại build
  xác nhận 0 vector mới, không nạp mô hình. BM25 vẫn có đủ 5.000 bản ghi.
- Báo cáo cấu hình, thống kê vector và top-5 của hai query thử nằm trong
  `artifacts/dense_validation.json`. Chưa có nhãn query để tính Recall@K.

## Notebook kiểm chứng lexical + dense

Mở `hybrid_retrieval.ipynb` và chọn kernel/interpreter **legalqa**. Chạy từ trên
xuống một lần, sau đó chỉ sửa `QUERY` trong ô cuối và chạy lại ô đó. Mô hình và
ma trận vector được giữ trong RAM; không cần nạp lại SigLIP cho mỗi query.
Notebook hiển thị top 10 ảnh trong lưới 2 cột, kèm ID, đường dẫn, caption,
điểm BM25/cosine/RRF và thứ hạng ở từng nhánh.

- Mặc định lấy 200 ứng viên mỗi nhánh, gộp bằng weighted Reciprocal Rank Fusion
  với `RRF_K = 60`, hai trọng số bằng 1; trả top 10. Không cộng trực tiếp hai
  loại điểm BM25 và cosine. Các tham số chưa được tối ưu bằng query có nhãn.
- `LEXICAL_QUERY = None` dùng chung `QUERY`. Caption hiện tại bằng tiếng Anh;
  có thể đặt từ khóa riêng như `LEXICAL_QUERY = "red shirt"` để thử lexical.
- `VIEW = "hybrid"`, `"lexical"` hoặc `"dense"` chọn nhánh hiển thị;
  `SHOW_COMPARISON = True` hiện thêm kết quả của hai nhánh riêng.
- Notebook đọc database ở chế độ read-only, kiểm tra index khớp manifest,
  dùng checkpoint từ cache và không sửa ảnh gốc. Output mẫu được lưu sẵn.
- Nếu môi trường chưa có kernel: `python -m pip install ipykernel` sau khi
  kích hoạt `legalqa`; các dependencies còn lại ở `requirements-dense.txt`.

## Baseline QA thủ công và client DRES

Cài dependencies giao diện/client trong môi trường dùng để mở notebook:

```powershell
conda activate legalqa
python -m pip install -r requirements-client.txt
```

`requirements-client.txt` bổ sung requests, ipywidgets và ipykernel; phần retrieval
vẫn dùng `requirements-dense.txt` đã cài. Chọn kernel `legalqa` cho cả hai notebook.

### 1. Tìm bằng chứng và tự trả lời

Trong `hybrid_retrieval.ipynb`, chạy retrieval như trước. Query nên mô tả ngữ cảnh
cần tìm, ví dụ `person next to refrigerator`; không đoán màu áo nếu câu hỏi hỏi màu.
Caption hiện bằng tiếng Anh, nên ưu tiên từ khóa tiếng Anh cho nhánh BM25.

Chạy ô **Baseline QA** ở cuối notebook. Điền câu hỏi gốc, tên task nếu đã biết,
chọn một ảnh trong top hybrid và tự nhập đáp án ngắn theo ngôn ngữ câu hỏi.
Có thể xem ảnh lớn hoặc nhập crop `left,top,right,bottom` theo pixel ảnh gốc.
Đổi ảnh bằng chứng sẽ xóa đáp án đang nhập để người dùng đọc lại ảnh.
Nếu chưa thấy ảnh đúng, sửa query/tăng `TOP_K`, chạy lại retrieval rồi chạy lại
ô panel QA để cập nhật danh sách ảnh.

Bấm **Lưu bản nháp QA** để cập nhật `artifacts/qa_draft.json`. Bản nháp chứa câu
hỏi, query, ảnh bằng chứng, hash và đáp án; không gọi DRES. Không có VLM sinh đáp án.

### 2. Đăng nhập và nộp KIS/QA

Mở `dres_submission.ipynb`; notebook này không nạp mô hình. Chạy ô khởi tạo rồi
ô đăng nhập: nhập username và mật khẩu ẩn bằng `getpass`, hoặc dùng biến môi
trường `DRES_USERNAME`, `DRES_PASSWORD` có sẵn trước khi mở Jupyter/VS Code.
Không ghi tài khoản vào notebook. `DRES_URL` tùy chọn, mặc định là địa chỉ API
trong PDF; notebook không tự đọc `.env`.

Chạy ô giao diện rồi làm theo thứ tự:

1. Bấm **Tải buổi thi**, chọn evaluation ACTIVE, bấm **Xem task hiện tại**.
2. Đọc câu hỏi trên DRES Viewer và nhập đúng tên task đang chạy, ví dụ `QA01`.
3. Chọn loại bài. QA: **Nạp bản nháp QA** hoặc tự nhập đáp án. KIS: dán imageID
   hoặc tên file ảnh từ kết quả retrieval, có thể bấm **Xem ảnh KIS**.
4. Bấm **Xem trước bài nộp**, đối chiếu evaluation, task và nội dung.
5. Bấm **Nộp lên DRES** để gửi đúng một bài. Chạy tất cả các ô không tự gửi bài.

QA chỉ gửi trường `text`; ảnh bằng chứng không đi vào payload. KIS dùng imageID
đúng dạng `day1_Kitchen_HH_frame`, giữ số 0 đầu, collection `castle5000`.
`202 INDETERMINATE` nghĩa là đã nhận và chờ trọng tài, không phải lỗi. Theo dõi
kết quả chấm trên Viewer/bảng điểm; client chưa tự đồng bộ kết quả chấm.

Client kiểm tra evaluation/task lại ngay trước POST. Nếu API trả tên/ID task,
client chặn bài đã chuẩn bị cho task khác. Nếu chỉ trả loại task, cần người dùng
đối chiếu tên task trên Viewer; vẫn có thể có thời điểm chuyển task giữa GET và POST.
Bản nháp có thể thuộc task cũ: luôn kiểm tra lại câu hỏi trước khi nộp.

### Lịch sử và lỗi mạng

`artifacts/dres_history.jsonl` lưu mỗi lần thử cùng phản hồi, không lưu mật khẩu
hay session. Bản nháp và lịch sử được bỏ qua bởi Git. Client chặn nộp lại cùng bài
đã nhận hoặc chưa rõ kết quả, kể cả khi mở lại kernel. Chỉ một người phụ trách nộp
và một client ghi file lịch sử tại một thời điểm.

POST không tự retry. Timeout, lỗi kết nối hoặc lỗi máy chủ được ghi `UNKNOWN`:
kiểm tra DRES trước khi quyết định bước tiếp theo, không xóa lịch sử để thử lại.
HTTP 401: chạy lại ô đăng nhập và ô giao diện, sau đó xem trước bài lại.
HTTP 400/404/412: đọc phản hồi để kiểm tra trạng thái task, evaluation, loại bài
và bài trùng. Không dùng đáp án mẫu để thử trong lượt thi thật.

Kiểm thử client dùng HTTP giả lập; không đăng nhập hoặc gửi bài lên DRES thật:

```powershell
python -m unittest discover -s tests -v
```
