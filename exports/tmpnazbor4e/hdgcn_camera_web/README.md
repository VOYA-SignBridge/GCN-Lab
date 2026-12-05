# Web thử HD-GCN bằng camera

Gói tự chứa web, hai checkpoint HD-GCN (`xyz`, 60 frame × 126 giá trị), mã mô hình, chuẩn hóa VOYA và MediaPipe Hands chạy trong trình duyệt. Không cần source VOYA.

## Chạy trên Windows

1. Cài Python 3.11 hoặc 3.12; máy cần Internet ở lần đầu để cài thư viện Python.
2. Giải nén ZIP. Nhấp đúp `start_windows.bat` trong thư mục `hdgcn_camera_web`.
3. Trình duyệt mở `http://127.0.0.1:8767`; cho phép truy cập camera. Chọn bản `trộn signer` hoặc `signer riêng`.

Có thể chạy thủ công: `python -m pip install -r requirements.txt` rồi `python app.py --device auto`. Muốn ép CPU: `python app.py --device cpu`. MediaPipe được đóng gói sẵn; sau khi cài thư viện, web có thể chạy không cần Internet.

## Kết quả trên tập test

| Split | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Trộn signer | 97.70% | 97.59% |
| Signer riêng | 85.00% | 82.87% |

Chỉ nhận một tay cho bảng chữ cái. Web hiển thị nhãn lớn khi softmax >85%; top 3 vẫn hiện khi thấp hơn. Điểm softmax chưa phải xác suất đã hiệu chuẩn. Camera chỉ hoạt động trên localhost của người chạy; trang không gửi video lên dịch vụ bên ngoài.
