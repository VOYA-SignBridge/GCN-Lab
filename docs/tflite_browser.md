# TensorFlow / TFLite cho browser

`train_tflite.py` huấn luyện **từ đầu** ba kiến trúc trên đúng các manifest Lab đang dùng. Nó không chuyển trọng số từ `best.pt` sang TFLite; vì vậy điểm số phải được đo lại và có thể khác bản PyTorch. Cả ba dùng đầu vào `60 × 42 × xyz`, augmentation VOYA `full` chỉ ở train, chọn checkpoint theo validation macro-F1 supported, sau đó đánh giá test đúng một lần.

| Cấu hình | Manifest | Số model |
| --- | --- | ---: |
| Bảng chữ cái, signer trộn | `manifests/new_resource_alphabet_sample_s42_v1` | HandGCN, HD-GCN, CTR-GCN |
| Bảng chữ cái, signer tách | `manifests/new_resource_alphabet_signer_v1` | HandGCN, HD-GCN, CTR-GCN |
| ViSign 99 từ | `Lab/dataset/ViSignLanguage-Video/processed_xyz_16x9` | HandGCN |

HandGCN giữ hai lớp GCN theo khoảng cách trên 42 khớp, pooling về 12 phần bàn tay, một GCN ở mức phần, hai temporal convolution và temporal attention. HD-GCN giữ bốn tầng phân rã đồ thị, ba subset cạnh, nhánh EdgeConv kNN, attention gộp tầng và lịch 10 stage. **Attention gộp tầng ở bản TensorFlow dùng trung bình theo thời gian/khớp rồi MLP sigmoid** để dùng được các phép TFLite chuẩn; đây không phải phép chuyển trọng số hay bản tính toán tương đương từng phép với PyTorch. CTR-GCN giữ ba subset, refinement topology theo kênh và lịch 10 stage. Temporal convolution stride/dilation được thực hiện bằng convolution rồi lấy mẫu thời gian; padding có thể khác PyTorch ở biên.

## Chạy

Trong môi trường Python hiện có PyTorch và các dependency của VOYA:

```powershell
cd D:\VOYA\Lab\CTR-GCN
python -m pip install "tensorflow>=2.16,<2.22"
python -X utf8 train_tflite.py --check
python -X utf8 train_tflite.py --smoke
python -X utf8 train_tflite.py --all --epochs 100 --batch-size 32 --early-stopping-patience 15 --augmentation-profile full --seed 42
```

Lệnh `--smoke` dựng bảy mạng chưa huấn luyện và thử converter built-in trước khi chạy dài. Lệnh `--all` chạy tuần tự cả 7 model. Chạy riêng, ví dụ:

```powershell
python -X utf8 train_tflite.py --preset alphabet_mixed_hd_gcn --epochs 100 --batch-size 32 --early-stopping-patience 15 --augmentation-profile full --seed 42
python -X utf8 train_tflite.py --preset alphabet_disjoint_hd_gcn --epochs 100 --batch-size 32 --early-stopping-patience 15 --augmentation-profile full --seed 42
python -X utf8 train_tflite.py --preset visign_voya_handgcn --epochs 100 --batch-size 32 --early-stopping-patience 15 --augmentation-profile full --seed 42
```

Learning rate mặc định bắt đầu ở `1e-3`. Scheduler `plateau` theo dõi validation macro-F1 giống early stopping: sau mỗi 3 epoch liên tiếp không cải thiện, LR giảm một nửa cho epoch kế tiếp, thấp nhất `1e-5`. Early stopping mặc định chờ 15 epoch, nên có thời gian học ở LR thấp hơn. Log từng epoch có `learning_rate` (đã dùng), `next_learning_rate` và `lr_reduced`; cấu hình lưu trong `model_info.json`. Có thể chỉnh `--lr-plateau-patience 3 --lr-factor 0.5 --min-learning-rate 1e-5`, hoặc dùng `--lr-scheduler none` để giữ LR cố định. Lượt train đang chạy sẽ tiếp tục dùng code đã nạp; cần khởi chạy lượt mới để áp dụng scheduler.

Mỗi lượt tạo thư mục mới trong `runs/tflite_*`, gồm `best.weights.h5`, `model.tflite`, `labels.json`, `model_info.json`, `metrics.json`. Không ghi đè lượt cũ. `model.tflite` là float32, đầu ra **logits**; dùng softmax trên browser để hiển thị top nhãn. Export chỉ chấp nhận TFLite built-in ops và kiểm tra đầu ra TFLite so với TensorFlow trên một mẫu validation (sai lệch tối đa `1e-2`). Nếu converter không hỗ trợ một op, lệnh báo lỗi thay vì tạo file không dùng được; checkpoint TensorFlow vẫn còn để sửa và export lại.

Kiểm tra sai lệch TFLite dùng TensorFlow trên **CPU** làm chuẩn, giống đích chạy TFLite trong browser. Khi train trên GPU, so sánh trực tiếp logits GPU với TFLite CPU có thể báo sai lệch số học dù TFLite và TensorFlow CPU gần như trùng nhau.

Với TensorFlow 2.21 trên Windows, cần đóng băng trọng số trước khi chuyển đổi. Bản converter cũ từng tạo file TFLite chứa biến chưa khởi tạo và logits `NaN`; pipeline hiện tại kiểm tra logits hữu hạn và cho phép sửa lượt đã train bằng `python train_tflite.py --export-run <thư-mục-model>`. Chạy `python sync_tflite_web.py` để đưa các bản xuất hợp lệ sang `Lab/web`; xem [README của web](../../web/README.md).

### GPU Windows

TensorFlow mới trên Windows native không dùng GPU NVIDIA. Các lệnh PowerShell trên máy Windows sẽ chạy CPU; để huấn luyện trên RTX 4070, dùng **WSL2** với TensorFlow GPU. Trong WSL, repo `D:\VOYA` ở `/mnt/d/VOYA`. Trước khi cài Python, cập nhật **driver NVIDIA trên Windows** và khởi động lại máy. Driver 555.97 cũ hơn các bản CUDA 12.9/13.2 được pip cài vào môi trường này; lỗi thường gặp là `cudaGetDevice() failed. Status: CUDA driver version is insufficient for CUDA runtime version`. Không cài NVIDIA Linux display driver trong WSL.

```bash
cd /mnt/d/VOYA/Lab/CTR-GCN
python3 -m venv ~/.venvs/voya-tflite-gpu
source ~/.venvs/voya-tflite-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'tensorflow[and-cuda]>=2.16,<2.22'
python -c "import torch, tensorflow as tf; print(tf.config.list_physical_devices('GPU')); g=tf.constant([[1.]], dtype=tf.float32); print(tf.matmul(g, g).device)"
python train_tflite.py --check
python train_tflite.py --smoke
python train_tflite.py --preset alphabet_mixed_hd_gcn --require-gpu --epochs 100 --batch-size 32 --early-stopping-patience 15
```

PyTorch ở đây chỉ phục vụ đọc dữ liệu và dùng `DataLoader`, nên cài bản CPU để không nạp thêm CUDA 13 vào cùng process TensorFlow. Lệnh kiểm tra TensorFlow phải in ra `GPU:0` và tính được tensor; chỉ thấy tên GPU trong danh sách vẫn chưa đủ để xác nhận CUDA hoạt động. `--require-gpu` dừng trước khi train nếu TensorFlow không thấy GPU. Nếu `python3 -m venv` chưa có trên Ubuntu, cài gói hệ thống `python3-venv` trước. Những lượt train đã chạy trên Windows CPU vẫn dùng được; không cần huấn luyện lại chỉ vì thiết bị huấn luyện khác.

## Hợp đồng inference trong browser

Browser tải **ba file** của đúng một lượt: `model.tflite`, `labels.json`, `model_info.json`. MediaPipe Hands chạy ở browser; không gửi frame hay skeleton lên backend. Giữ cùng preprocessing của web Lab hiện tại:

1. Thu 60 frame bàn tay; bảng chữ cái chỉ một tay, ViSign có thể hai tay. Mỗi frame là 126 số float32 theo thứ tự `left[21×xyz], right[21×xyz]`; tay vắng mặt điền 0. Gán đúng slot trái/phải theo quy tắc và tracking đang dùng trong `web/static/app.js`, không tự sắp xếp theo thứ tự MediaPipe trả về.
2. Tọa độ x/y phải ở canvas **16:9** giống bước trích xuất và web hiện tại. Với ViSign, web đang lấy 30 lần đo rồi lặp mỗi frame thành 60; giữ logic đó cho model ViSign.
3. Chuẩn hóa **mỗi tay, mỗi frame** bằng `hands126_v1`: trừ tọa độ x/y của cổ tay, tính độ rộng lớn nhất theo x/y của các khớp khác cổ tay, chia x/y cho độ rộng đó; giữ nguyên z. Tay toàn 0 vẫn toàn 0. Không chuẩn hóa z theo phiên bản v2 nếu checkpoint ghi v1.
4. Đưa một tensor float32 `[1,60,126]` vào TFLite; softmax vector logits đầu ra rồi ánh xạ index sang `labels.json`. Ngưỡng hiển thị 85% của web chỉ áp dụng **sau** softmax, không tham gia đánh giá accuracy/F1.

Web TFLite riêng ở `Lab/web` đã dùng LiteRT.js trên Wasm, tự tải catalog và suy luận trong browser. Web cũ ở `Lab/CTR-GCN/web` vẫn gọi backend PyTorch để đối chiếu. Trang mới có chế độ `?selftest=1` để chạy một tensor 0 qua TFLite ngay trong browser mà không bật camera; để kiểm tra chất lượng nhận diện thực tế, vẫn cần thử webcam trên thiết bị của người dùng.
