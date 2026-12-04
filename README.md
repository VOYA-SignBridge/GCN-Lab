# VOYA Lab: HandGCN, HD-GCN, CTR-GCN

Lab huấn luyện và so sánh ba kiến trúc trên skeleton bàn tay VOYA (60 frame, 42 khớp). `voya_handgcn` dùng kiến trúc/loader của VOYA; `hd_gcn` và `ctr_gcn` là bản chuyển thể sang 42 khớp tay. Dataset Multi-VSL và augmentation **chưa được đưa vào lượt chạy hiện tại**.

## Kết quả hiện tại

Lượt `compare_20261204T093514Z_alphabet_xy_s42`: 22 chữ cái, đầu vào `xy`, seed 42, tối đa 100 epoch, early stopping 10 epoch. Mỗi model được chấm trên cùng 111 mẫu test.

| Mô hình | Test accuracy | Test macro-F1 | Epoch tốt nhất |
| --- | ---: | ---: | ---: |
| VOYA HandGCN | 90,99% | 86,49% | 61 |
| **HD-GCN** | **98,20%** | **97,91%** | 40 |
| CTR-GCN | 93,69% | 92,83% | 26 |

![Ma trận nhầm lẫn HD-GCN trên 111 mẫu test](docs/hd_gcn_alphabet_xy_confusion_matrix.png)

**Giới hạn:** Đây là kết quả trên split cũ, chưa đo khả năng nhận diện signer mới. Cả 7 `user_id` xuất hiện trong train/val/test; 13 mẫu trùng train–val và 4 mẫu trùng val–test. Không dùng 98,20% làm ước lượng độ chính xác ngoài thực tế.

## Chữ B tay phải và dữ liệu VOYA

- Trong manifest Lab: B có 39 mẫu train (28 chỉ tay phải, 11 chỉ tay trái), 4 val (đều tay trái), 9 test (6 tay phải). Chỉ có 3 signer trong train. HD-GCN đúng 9/9 mẫu B test cũ, nhưng điều đó chưa giải thích được lỗi khi bạn dùng camera.
- Checkpoint bảng chữ cái đang được cấu hình trong VOYA dùng augmentation `full` khi train: nhiễu tọa độ, co giãn/dịch nhẹ, bỏ điểm, dịch thời gian và phản chiếu đổi tay với xác suất 0,5. Lab hiện chưa bật augmentation.
- VOYA cũng trộn signer: mã HPO ghi split triển khai `alphabet_deploy_v23` có cùng 6 signer ở train/val/test (CSV của lượt đó không còn trên máy để kiểm lại). Split vận hành mới hơn (08/11/2026) chia theo **mẫu**, không theo signer: train/val chung 8 signer, train/test chung 6 signer. Split mới có 105 mẫu B train (71 chỉ tay phải) nhưng Lab chưa dùng dữ liệu này.

Để bổ sung B, ưu tiên clip **tay phải từ người ký mới**, nhiều góc và phiên thu; giữ nguyên video/landmark nguồn và `user_id`/`session_id`. Tạo manifest mới rồi chia theo signer trước khi train lại cả ba kiến trúc. Không sửa split nghiên cứu đã đóng băng.

## Chạy

```powershell
cd D:\VOYA\Lab\CTR-GCN
python run.py prepare --scope alphabet
python audit_splits.py
python run.py compare --scope alphabet --feature-mode xy --epochs 100 --batch-size 32 --early-stopping-patience 10 --device auto
python web_app.py --run-dir runs\compare_20261204T093514Z_alphabet_xy_s42 --device auto
```

Mở `http://127.0.0.1:8765`, cho phép camera, chọn model và chờ đủ 60 frame có tay. Điểm tin cậy hiển thị là softmax chưa được hiệu chuẩn. Xem metric chi tiết và CSV ma trận trong thư mục `runs/compare_20261204T093514Z_alphabet_xy_s42/`.
