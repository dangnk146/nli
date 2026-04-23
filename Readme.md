# Suy luận ngôn ngữ tự nhiên tiếng Anh (NLI)

Bài thực hành 2 — lớp `CS2308.CH201`.

Bài toán: cho cặp câu *premise* và *hypothesis*, dự đoán quan hệ giữa
chúng:

| Nhãn | ID |
|------|----|
| entailment    | 0 |
| neutral       | 1 |
| contradiction | 2 |

---

## 1. Ràng buộc của đề bài

| Hạng mục | Yêu cầu |
|----------|---------|
| Số tham số | **≤ 40 triệu** |
| Framework | PyTorch + HuggingFace Transformers |
| Phiên bản tương thích | scikit-learn 1.7.2, scipy 1.15.3, PyTorch 2.5.1, Transformers 4.57.3 |
| Ngữ liệu | SNLI, MNLI, SciTail (chọn 1 hoặc gộp) |
| File bắt buộc nộp | `model.py` + thư mục `MODEL/` (chứa weight + tokenizer) |
| File **không** nộp | `train.py`, `test.py` |

---

## 2. Kiến trúc & lựa chọn mô hình

Sử dụng **transfer learning** từ
[`microsoft/MiniLM-L12-H384-uncased`](https://huggingface.co/microsoft/MiniLM-L12-H384-uncased):

- Encoder pretrained: 12 lớp Transformer, hidden = 384
- Phần đầu phân loại: `Dropout(0.1) → Linear(384 → 3)`
- Tổng tham số: **~33M** (an toàn dưới 40M)
- Đầu vào: `tokenizer(premise, hypothesis, ...)` chuẩn BERT-pair với
  `[CLS] premise [SEP] hypothesis [SEP]`
- Đầu ra phân loại: lấy embedding tại `[CLS]` (vị trí 0) → linear → 3 nhãn

> **Vì sao MiniLM?** Distilled từ BERT-base nên chất lượng NLI rất tốt
> (~82–84% MNLI), nhanh hơn BERT-base 2–3 lần, chỉ ~33M params nên thoả
> ràng buộc 40M. DistilBERT (66M), RoBERTa-base (125M) đều quá lớn.

---

## 3. Cấu trúc file

```
nli/
├── model.py     # NLIConfig + NLI + collate_fn + tokenizes (BẮT BUỘC nộp)
├── train.py     # Fine-tune trên SNLI + MNLI, lưu vào ./MODEL
├── test.py      # Script kiểm tra/chấm điểm (KHÔNG sửa cấu trúc)
└── MODEL/       # Sinh ra sau khi train (BẮT BUỘC nộp)
    ├── config.json
    ├── model.safetensors (hoặc pytorch_model.bin)
    ├── tokenizer.json, vocab.txt, ...
```

### `model.py` cung cấp gì?

- `NLIConfig` (kế thừa `PretrainedConfig`): lưu `encoder_config`, `nclass`,
  `dropout`, `hidden_size`, `vocab_size`, `pad_token_id`.
- `NLI` (kế thừa `PreTrainedModel`):
  - `__init__(config)`: dựng lại kiến trúc encoder thuần từ config (không
    cần internet) — quan trọng cho lúc reload checkpoint.
  - `from_encoder(encoder_name)`: tải weight pretrained từ Hub về (chỉ
    dùng lúc training lần đầu).
  - `forward(input_ids, attention_mask=None, labels=None)`: tự suy
    `attention_mask` từ `input_ids` nếu chưa có.
- `collate_fn(batch)`: nhận `[{input_ids, labels}, ...]`, dựng tensor và
  tự suy `attention_mask` từ pad id.
- `tokenizes(examples, tokenizer)`: nhận chuỗi
  `"premise [CLS] hypothesis"` (như `test.py` dùng), tách lại thành cặp
  rồi gọi tokenizer chuẩn của BERT để có `[CLS]/[SEP]` đúng định dạng.

---

## 4. Chạy trên Google Colab (T4 / L4, 15 GB VRAM)

### 4.1. Cài đặt

```bash
!pip install -q transformers==4.57.3 datasets evaluate scikit-learn==1.7.2 scipy==1.15.3
```

PyTorch trên Colab thường đã có sẵn (≥ 2.5).

### 4.2. Tải code lên Colab

```python
from google.colab import files
files.upload()  # upload model.py và train.py
```

Hoặc clone git nếu đã đẩy lên repo.

### 4.3. Train

```bash
!python train.py
```

Cấu hình đã chọn (xem `train.py`):

| Tham số | Giá trị | Ghi chú |
|---------|---------|--------|
| Encoder | MiniLM-L12-H384-uncased | ~33M params |
| Dataset | SNLI + MNLI gộp | ~943k mẫu sau khi lọc nhãn -1 |
| max_length | 128 | Đủ cho > 95% cặp câu NLI |
| batch_size | 64 | Vừa T4 15 GB |
| learning_rate | 2e-5 | Chuẩn fine-tune BERT-family |
| epochs | 3 | Đủ hội tụ trên ~900k mẫu |
| fp16 | bật khi có CUDA | Tiết kiệm ~40% VRAM |
| weight_decay | 0.01 | |
| warmup_ratio | 0.1 | |

Thời gian dự kiến trên T4: **~2.5–3 giờ** cho 3 epoch. Accuracy kỳ vọng
trên `validation_matched` của MNLI: **~82–84%**.

Khi xong, mô hình + tokenizer được lưu vào `./MODEL/`.

### 4.4. Test

```bash
!python test.py
```

Đọc `validation_matched` của MNLI, tokenize bằng `tokenizes`, dự đoán và
in `accuracy / precision / recall / f1`.

### 4.5. Đóng gói nộp bài

```bash
!zip -r submission.zip model.py MODEL/
```

Tải `submission.zip` xuống và nộp lên CodaBench.

---

## 5. Một vài lưu ý quan trọng

1. **Không** sửa cấu trúc `test.py`. Nó là khung chấm; chỉ được đổi
   ngữ liệu test.
2. `tokenizes` phải nhận **một chuỗi đã ghép** `"premise [CLS] hypothesis"`
   vì `test.py` ghép theo format đó. Code đã tự split ngược lại để gọi
   tokenizer dạng cặp đúng chuẩn BERT.
3. `val_set` trong `test.py` chỉ chứa cột `input_ids` và `labels` —
   không có `attention_mask`. Vì vậy `collate_fn` (và `forward`) **tự suy**
   `attention_mask` từ `input_ids != pad_id`.
4. Khi huấn luyện lần đầu phải dùng `NLI.from_encoder(...)` để tải
   weight pretrained. Khi nạp lại checkpoint dùng `NLI.from_pretrained("./MODEL")`
   (không cần internet — vì `encoder_config` đã được nhúng trong
   `config.json`).
5. Pad token id mặc định là **0** (đúng cho mọi tokenizer BERT/MiniLM
   uncased). Nếu đổi sang encoder khác, cần kiểm tra lại
   `PAD_TOKEN_ID` trong `model.py`.

---

## 6. Có thể cải tiến gì tiếp?

- Gộp thêm SciTail (`allenai/scitail`, format `snli_format`) để tăng độ
  bao phủ domain khoa học.
- Thử encoder nhẹ hơn nhưng cùng họ: `albert-base-v2` (~12M, có chia
  sẻ tham số) hoặc `google/electra-small-discriminator` (~14M).
- Thêm gradient accumulation nếu muốn batch hiệu dụng lớn hơn 64.
