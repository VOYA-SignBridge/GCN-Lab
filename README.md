# VOYA Lab: HandGCN, HD-GCN, CTR-GCN

Lab huấn luyện và so sánh ba kiến trúc trên skeleton bàn tay VOYA (60 frame, 42 khớp). `voya_handgcn` dùng kiến trúc/loader của VOYA; `hd_gcn` và `ctr_gcn` là bản chuyển thể sang 42 khớp tay. Dataset Multi-VSL chưa được đưa vào. Các lượt chạy Lab hiện tại chưa bật augmentation khi huấn luyện.

## Kết quả hiện tại

Lượt `compare_20261204T093514Z_alphabet_xy_s42`: 22 chữ cái, đầu vào `xy`, seed 42, tối đa 100 epoch, early stopping 10 epoch. Mỗi model được chấm trên cùng 111 mẫu test.

| Mô hình | Test accuracy | Test macro-F1 | Epoch tốt nhất |
| --- | ---: | ---: | ---: |
| VOYA HandGCN | 90,99% | 86,49% | 61 |
| **HD-GCN** | **98,20%** | **97,91%** | 40 |
| CTR-GCN | 93,69% | 92,83% | 26 |

![Ma trận nhầm lẫn HD-GCN trên 111 mẫu test](docs/hd_gcn_alphabet_xy_confusion_matrix.png)

**Giới hạn:** Đây là kết quả trên split cũ, chưa đo khả năng nhận diện signer mới. Sau khi chuẩn hóa alias, cả 6 signer xuất hiện trong train/val/test; 13 mẫu trùng train–val và 4 mẫu trùng val–test. Không dùng 98,20% làm ước lượng độ chính xác ngoài thực tế.

## Chữ B tay phải và dữ liệu VOYA

- Trong manifest Lab: B có 39 mẫu train (28 chỉ tay phải, 11 chỉ tay trái), 4 val (đều tay trái), 9 test (6 tay phải). Chỉ có 3 signer trong train. HD-GCN đúng 9/9 mẫu B test cũ, nhưng điều đó chưa giải thích được lỗi khi bạn dùng camera.
- Checkpoint bảng chữ cái đang được cấu hình trong VOYA dùng augmentation `full` **khi train**, chỉ trên train loader: nhiễu tọa độ, co giãn/dịch nhẹ, bỏ điểm, dịch thời gian và phản chiếu đổi tay với xác suất 0,5. Augmentation này không ghi đè dữ liệu nguồn. Toàn bộ 728 dòng alphabet của manifest Lab cũ có `augment_id=0`; Lab hiện chưa bật augmentation khi train.
- VOYA cũng trộn signer: mã HPO ghi split triển khai `alphabet_deploy_v23` có cùng 6 signer ở train/val/test (CSV của lượt đó không còn trên máy để kiểm lại). Split vận hành mới hơn (08/11/2026) chia theo **mẫu**, không theo signer: train/val chung 8 signer, train/test chung 6 signer. Split mới có 105 mẫu B train (71 chỉ tay phải) nhưng Lab chưa dùng dữ liệu này.

Để bổ sung B, ưu tiên clip **tay phải từ người ký mới**, nhiều góc và phiên thu; giữ nguyên video/landmark nguồn và `user_id`/`session_id`.

## Chia theo signer

Mode `signer-disjoint` gộp các mẫu hợp lệ từ split VOYA cũ, bỏ 17 mẫu trùng, chuẩn hóa alias signer rồi chia nguyên signer sang train/val/test. Manifest riêng: 415 train (3 signer), 24 val (2 signer), 272 test (1 signer); không còn trùng signer hoặc feature giữa các tập. Train có đủ 22 chữ, val chỉ có 3 chữ, test có 21 chữ (thiếu P). Vì dữ liệu hiện chỉ có 6 signer và P chỉ do một signer thực hiện, early stopping theo val macro-F1 rất hạn chế; cần thêm signer cho các chữ còn thiếu trước khi coi đây là đánh giá ổn định.

Lượt `compare_20261204T120055Z_alphabet_signer-disjoint_ss42_xy_s42`: HD-GCN đạt cao nhất, **81,25% accuracy / 71,17% macro-F1** trên 272 mẫu test của một signer mới; VOYA HandGCN 70,59% / 65,12%; CTR-GCN 42,28% / 27,66%. Val của cả ba đạt 100% nhưng chỉ gồm 3 chữ, nên không đại diện cho toàn bộ bảng chữ cái. [Report và ma trận nhầm lẫn](runs/compare_20261204T120055Z_alphabet_signer-disjoint_ss42_xy_s42/comparison_report.md).

## Chạy

```powershell
cd D:\VOYA\Lab\CTR-GCN
python run.py prepare --scope alphabet
python audit_splits.py
python run.py compare --scope alphabet --feature-mode xy --epochs 100 --batch-size 32 --early-stopping-patience 10 --device auto
python web_app.py --device auto
```

Chạy đánh giá signer mới bằng manifest riêng:

```powershell
python run.py prepare --scope alphabet --split-mode signer-disjoint --split-seed 42
python audit_splits.py --manifest-dir manifests\voya_alphabet_signer_disjoint_s42_v1
python run.py compare --scope alphabet --split-mode signer-disjoint --split-seed 42 --feature-mode xy --epochs 100 --batch-size 32 --early-stopping-patience 10 --device auto
```

Mở `http://127.0.0.1:8765`, chọn **phiên bản huấn luyện** rồi chọn kiến trúc, cho phép camera và chờ đủ 60 frame có tay. Web liệt kê các lượt `compare_*` hoàn tất trong `runs/`; `--run-dir` chỉ đặt phiên bản được chọn ban đầu. Khởi động lại web sau khi có lượt huấn luyện mới. Điểm tin cậy hiển thị là softmax chưa được hiệu chuẩn.
