# Edge AI Challenge 2026 — Vòng chung kết (ESP32-S3 + OV7670)

Firmware nằm trong `firmware/` (xuất phát từ repo mẫu của BTC, ESP-IDF 6.1.1, TFLite Micro). Chạy hoàn toàn trên thiết bị,
ESP32-S3 phát WiFi `ESP32S3-INFER` (Access Point, không Internet), web server ở `http://192.168.4.1/`.

- Nút **Run** chụp một frame từ OV7670 trên board, chạy Detect + Intent rồi trả kết quả; web hiển thị đối tượng,
  score từng đối tượng, thời gian Detect / Intent và **tổng latency**. Frame mà model vừa dùng lấy ở `/last.jpg`.
  (Vẫn có thể tải ảnh lên để thử.)
- Detection: `work/exp_R3/detector_int8.tflite` (184,856 tham số, cùng kiến trúc `work/det_models/B_dw.yaml`), 4 output
  (box ltrb + logit lớp ở stride 8 và 16); giải mã trong `firmware/main/logic.c` (`decode_level`, `nms_dets`).
- Intent: TextCNN INT8 (~32K tham số, 24 token, tra embedding bằng GATHER thuần vì TFLite Micro không chạy SELECT_V2 int32; huấn luyện thêm câu hỏi tự nhiên `work/intent_extra.csv`). Tổng tham số hai model < 400K.
- Build: `cd firmware && idf.py set-target esp32s3 && idf.py build flash` (PSRAM Octal, flash 4 MB trong `sdkconfig.defaults`).
- Camera: `camera_grab_rgb888` (`firmware/main/cam.c`) lấy frame RGB565 320×240 và đưa vào model (thứ tự kênh khớp dữ liệu train).
  Mặc định firmware vào chế độ AP (SSID WiFi mặc định để trống trong `main/Kconfig.projbuild`); đặt `CONFIG_WIFI_SSID` / `CONFIG_WIFI_PASSWORD`
  trong `idf.py menuconfig` nếu muốn nối WiFi sẵn có.
- Câu hỏi: không phân biệt hoa thường, có hoặc không dấu tiếng Việt; từ chỉ vật có nhiều cách gọi (`logic.c`, bảng `KW`).
- Ngưỡng: `CONF_THRESH = 0.4`, NMS theo lớp (`firmware/main/model_config.h`). Latency đo trên board: Detect ~1.4 s, Intent ~10 ms.

## Khai báo dữ liệu / pretrained (vòng chung kết)

- Detection cuối (R3, `work/exp_R3/detector_int8.tflite`; R2 là bản trước đó, 184,856 tham số) được **fine-tune từ trọng số của chính đội**
  (F2 ← `work/exp_B/best_ep155.pt`, train từ đầu ở vòng loại), không dùng trọng số pretrained bên ngoài.
- Dữ liệu: ảnh `train/` của BTC, thêm (1) bản sao **làm xấu giống camera OV7670** (`work/dom_make.py`), (2) **dữ liệu ngoài**:
  texture DTD (Cimpoi et al. 2014) làm ảnh nền (`work/neg_make.py`), và (3) **105 ảnh thật chụp bằng chính camera OV7670** của đội
  (`work/real/`, nhãn trong `work/real_final.json`: 5 lớp gán nháp bằng YOLOv8x COCO rồi lọc, lớp `box` gán tay;
  `work/real_pseudo.py`, `real_clean.py`, `real_build.py`, `det_real.py`). Đánh giá: `work/eval_dom.py`.
  R3 fine-tune thêm trên 9 ảnh mẫu OV7670 do BTC cung cấp (`preview_image_final`, nhãn gán tay, `work/real_btc/`).
- Firmware (`firmware/`) đảo thứ tự kênh R/B khi lấy frame camera để khớp với ảnh dùng khi train (ảnh train lấy qua `fmt2jpg` BGR).
- Intent TextCNN trên board không còn dùng SELECT_V2/LESS (TFLM không hỗ trợ int32): Embedding thay bằng `tf.gather`.

---

# Edge AI Challenge 2026 (lần 2) — Vòng loại

Hai mô hình TFLite INT8 cho ESP32-S3 (TFLite Micro):

| | Detection (7 lớp) | Intent (5 lớp) |
|---|---|---|
| File | `work/exp_B/detector_int8.tflite` | `work/intent_out/intent_textcnn_int8.tflite` (+ `vocab.json`) |
| Kiến trúc | YOLO-style CNN tự thiết kế (`work/det_models/B_dw.yaml`), 2 head P3/8 + P4/16, không DFL | TextCNN (Embedding 32 → Conv1D k=2,3,5 × 64 → max+avg pool → Dense 5) |
| Số tham số | **184,856** (≤ 200,000) | 31,283 |
| Dung lượng | **281,976 B** (≤ 1.5 MB) | **45,168 B** (≤ 1.5 MB) |
| Lượng tử hóa | Full INT8 (input/output int8) | INT8 (input là token id int32, output int8) |
| Input | Ảnh gốc 320×240 RGB, không resize; 1 lần suy luận/ảnh, không ensemble/TTA | 24 token |
| Toán tử | ADD, CONCATENATION, CONV_2D, DEPTHWISE_CONV_2D, MAX_POOL_2D, PAD, QUANTIZE, RESIZE_NEAREST_NEIGHBOR, STRIDED_SLICE | ADD, CONCATENATION, CONV_2D, EXPAND_DIMS, FULLY_CONNECTED, GATHER, LESS, MEAN, MUL, REDUCE_MAX, RESHAPE, SELECT_V2 |
| Kết quả nội bộ | mAP50 = **0.9816** trên tập val (600 ảnh tách từ train), đo trên chính file `.tflite` INT8 | — |

Số tham số (tổng phần tử các tensor hằng) và toán tử được đếm trực tiếp từ file `.tflite` (hàm `det_tflite.report`).
`submission.csv` được sinh **từ hai file `.tflite` INT8**, không phải từ mô hình FP32.

## Khai báo

- **Dữ liệu ngoài:** không sử dụng. Chỉ dùng `train/` và `intent_train.csv` của BTC.
- **Trọng số pretrained:** không sử dụng. Detection khởi tạo ngẫu nhiên từ file yaml (log train không có dòng
  "Transferred ... from pretrained weights"); `pretrained: true` trong `args.yaml` là mặc định của ultralytics và
  không có tác dụng khi model tạo từ yaml. Intent cũng train từ đầu.
- **Tập test:** chỉ dùng để suy luận tạo submission; không dùng để train, chọn mô hình, pseudo-label hay hiệu chỉnh.
- **Hiệu chỉnh INT8 (representative dataset):** 300 ảnh train (không thuộc tập val).
- **Thư viện bên thứ ba ảnh hưởng kết quả:** ultralytics 8.4.215 (các module Conv/C2f/SCDown/C2fCIB/SPPF/Detect và
  vòng lặp train), onnx2tf 1.28.8, TensorFlow 2.20 (TFLiteConverter), onnxslim.
- **Xử lý câu hỏi:** chỉ chuẩn hóa văn bản (lowercase, bỏ ký tự ngoài `[a-z0-9]`) và tra từ điển token; nhãn intent
  do TextCNN quyết định, không có luật từ khóa.

## Cấu trúc

```
README.md, requirements-torch.txt, requirements-tf.txt
submission.csv                     # file đã nộp
egde-ai-challenge-2026-lan-2-qualifiers/   # dữ liệu BTC (không kèm theo repo, đặt vào đây)
work/
  det_models/B_dw.yaml             # cấu hình mô hình detection
  det_train.py                     # chia train/val (seed 42) + train
  det_export.py                    # .pt -> ONNX (raw head, không decode/NMS trong graph) + onnxslim
  det_tflite.py                    # ONNX -> TFLite INT8; val / test bằng file .tflite
  det_common.py                    # tiền xử lý ảnh, decode, NMS, mAP50 (numpy)
  det_count.py                     # đếm tham số / GFLOPs của file yaml
  intent_common.py                 # chuẩn hóa câu hỏi, augmentation từ dữ liệu train
  intent_tflite.py                 # TextCNN: cv / train + export INT8 / predict
  make_submission_tflite.py        # ghép 2 kết quả thành submission.csv + kiểm tra định dạng
  exp_B/                           # detector_int8.tflite, strides.txt, model.onnx, best_ep155.pt
  intent_out/                      # intent_textcnn_int8.tflite, vocab.json, intent_pred_tflite.csv
  runs/B_dw_320_b32/               # args.yaml, results.csv, results.png (log train detection)
```

## Môi trường

Dùng 2 môi trường Python (TensorFlow 2.20 chưa có bản cho Python 3.14):

```bash
# Env 1 — Python 3.14 + CUDA: train detection, export ONNX
py -3.14 -m venv .venv && .venv/Scripts/pip install -r requirements-torch.txt
# Env 2 — Python 3.12 CPU: TFLite, intent, submission
py -3.12 -m venv .venv_tf && .venv_tf/Scripts/pip install -r requirements-tf.txt
```

Mọi lệnh bên dưới chạy trong thư mục `work/`. Đã kiểm tra trên Windows 11, GTX 1650 4GB.
Nếu Windows chặn DLL của `opencv-python` (ultralytics tự cài kèm), gỡ gói đó và giữ `opencv-python-headless`.

Danh sách chia train/val (`det_train.txt`, `det_val.txt`, `det_data.yaml`) được sinh tất định (seed 42) và cần cho
các lệnh val / export / convert. Tạo lại mà không train: `../.venv/Scripts/python -c "from det_train import make_split; make_split()"`.

## 1. Tái tạo `submission.csv` từ hai mô hình đã nộp (giống hệt từng byte)

```bash
cd work
../.venv_tf/Scripts/python det_tflite.py test exp_B 0.01      # -> exp_B/det_test_pred.json
../.venv_tf/Scripts/python intent_tflite.py predict           # -> intent_out/intent_pred_tflite.csv
../.venv_tf/Scripts/python make_submission_tflite.py exp_B    # -> ../submission.csv (+ kiểm tra định dạng)
```

Đã kiểm tra: file tạo ra trùng hash với `submission.csv` trong repo.
Đánh giá mAP50 của file INT8 trên val (sau khi tạo danh sách val): `../.venv_tf/Scripts/python det_tflite.py val exp_B`.

## 2. Tái tạo file `.tflite` detection từ checkpoint PyTorch (giống hệt từng byte)

```bash
../.venv/Scripts/python det_export.py exp_B/best_ep155.pt exp_B   # in FP32 val mAP50 = 0.9812
../.venv_tf/Scripts/python det_tflite.py convert exp_B            # -> exp_B/detector_int8.tflite
```

## 3. Train lại từ đầu

```bash
# Detection: 200 epoch, imgsz 320, batch 32, seed 42, close_mosaic 15 (mặc định của det_train.py)
../.venv/Scripts/python det_train.py det_models/B_dw.yaml 200 320 32 3
../.venv/Scripts/python det_export.py runs/B_dw_320_b32/weights/best.pt exp_new
../.venv_tf/Scripts/python det_tflite.py convert exp_new
../.venv_tf/Scripts/python det_tflite.py val exp_new
../.venv_tf/Scripts/python det_tflite.py test exp_new 0.01

# Intent: so sánh cấu hình trên fold chia theo mẫu câu (tùy chọn), rồi train cấu hình cuối + export + predict
../.venv_tf/Scripts/python intent_tflite.py cv
../.venv_tf/Scripts/python intent_tflite.py full               # cấu hình v3_mask_ls_ins, seed 0

../.venv_tf/Scripts/python make_submission_tflite.py exp_new
```

**Lưu ý về checkpoint đã nộp:** tiến trình train detection (lịch 200 epoch) bị dừng ở epoch 155 do máy thiếu RAM.
Checkpoint epoch 155 được export và nộp; sau đó run được resume (`workers` 3 → 1) và chạy hết 200 epoch.
So sánh trên file INT8: epoch 155 đạt mAP50 0.9816, epoch 200 đạt 0.9810 (chênh trong sai số), nên giữ epoch 155.
Train trên GPU không tất định tuyệt đối, nên train lại sẽ cho mô hình có độ chính xác tương đương chứ không trùng
từng bit; tái tạo chính xác submission thực hiện theo mục 1–2. Đường cong train đầy đủ: `runs/B_dw_320_b32/results.csv`.

## Tiền xử lý / hậu xử lý (để triển khai trên ESP32-S3)

**Detection**
- Input: ảnh RGB 320×240 (H=240, W=320), NHWC, `int8 = pixel − 128` (scale 1/255, zero point −128).
- Output: 4 tensor int8, mỗi mức stride s ∈ {8, 16} có `box[h,w,4]` (khoảng cách l,t,r,b theo đơn vị ô lưới) và
  `cls[h,w,7]` (logit). Dequantize: `(q − zero_point) × scale`.
- Decode: tâm anchor `(x+0.5, y+0.5)`; box = `[(ax−l)·s, (ay−t)·s, (ax+r)·s, (ay+b)·s]`; score = sigmoid(logit).
- NMS theo từng lớp, IoU 0.7, ngưỡng score 0.01, tối đa 100 box; cắt box vào khung 320×240.
  (`det_common.decode`, `det_common.nms`)

**Intent**
- Chuẩn hóa: lowercase, thay mọi ký tự ngoài `[a-z0-9]` bằng khoảng trắng, tách theo khoảng trắng.
- Token: tra `vocab.json` (PAD = 0, UNK = 1), cắt/đệm về 24 token.
- Output: argmax 5 lớp theo thứ tự `COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE`.

Lớp detection (`class_id` 0–6): bottle, cup, phone, book, mouse, box, toy_car.
