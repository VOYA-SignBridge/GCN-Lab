# VOYA Lab: HandGCN, HD-GCN, CTR-GCN

So sánh ba kiến trúc trên chuỗi skeleton bàn tay VOYA (60 frame × 42 khớp, tọa độ `xyz`). `voya_handgcn` dùng đúng model HandGCN của VOYA; `hd_gcn` và `ctr_gcn` là các bản chuyển thể cho 42 khớp tay, không phải checkpoint nguyên bản của bài báo.

Để tự huấn luyện 7 bản TensorFlow và xuất `.tflite` chạy trong browser, xem [hướng dẫn TensorFlow/TFLite](docs/tflite_browser.md). Web TFLite riêng ở `Lab/web` suy luận trên thiết bị người dùng; web cũ trong Lab này vẫn dùng backend PyTorch.

## Dữ liệu

Hai lượt dưới đây dùng cùng **2.582 mẫu VOYA đã duyệt**, có feature hợp lệ và đã loại chuỗi trùng, gồm **30 nhãn bảng chữ cái**. Không dùng MSL hoặc dữ liệu ngoài. Cả ba model cùng seed 42, batch size 32, tối đa 80 epoch, early stopping patience 15, `xyz` và augmentation VOYA `full` chỉ trong train.

## Không trộn signer giữa các tập

Train **1.839 mẫu / 6 signer**, validation **443 mẫu / 1 signer**, test **300 mẫu / 1 signer**. Test có 10 mẫu cho mỗi nhãn; validation thiếu nhãn Z.

| Mô hình | Test accuracy | Test macro-F1 | Epoch tốt nhất |
| --- | ---: | ---: | ---: |
| VOYA HandGCN | 74,00% | 71,39% | 74 |
| **HD-GCN** | **85,00%** | **82,87%** | 35 |
| CTR-GCN | 83,00% | 81,84% | 60 |

[Report và metric từng nhãn](runs/compare_newresource_alphabet_voyaonly_signer_xyz_s42_full/comparison_report.md) · [Checkpoint HD-GCN](runs/compare_newresource_alphabet_voyaonly_signer_xyz_s42_full/hd_gcn/best.pt)

![Ma trận nhầm lẫn HD-GCN, test signer riêng](runs/compare_newresource_alphabet_voyaonly_signer_xyz_s42_full/hd_gcn/test_confusion_matrix.png)

Đây là kết quả trên **một signer chưa xuất hiện trong train**; cần thêm signer test để ước lượng độ chính xác tổng quát ổn định hơn.

## Có trộn signer giữa các tập

Cùng pool 2.582 mẫu được chia theo từng nhãn, tỷ lệ xấp xỉ 70/15/15: train **1.806**, validation **385**, test **391** mẫu. Bảy signer trong test cũng có trong train. Không có sample UID, file hay feature trùng giữa các tập, nhưng train/test chung **31 phiên thu**; cả 310 mẫu test có `session_id` đều thuộc phiên đã xuất hiện trong train.

| Mô hình | Test accuracy | Test macro-F1 | Epoch tốt nhất |
| --- | ---: | ---: | ---: |
| VOYA HandGCN | 95,14% | 94,78% | 78 |
| HD-GCN | 97,70% | 97,59% | 61 |
| **CTR-GCN** | **97,95%** | **97,83%** | 44 |

[Report và metric từng nhãn](runs/compare_newresource_alphabet_voyaonly_sample_xyz_s42_full/comparison_report.md) · [Kiểm tra overlap](runs/compare_newresource_alphabet_voyaonly_sample_xyz_s42_full/split_audit.json) · [Checkpoint HD-GCN](runs/compare_newresource_alphabet_voyaonly_sample_xyz_s42_full/hd_gcn/best.pt)

![Ma trận nhầm lẫn CTR-GCN, test signer trộn](runs/compare_newresource_alphabet_voyaonly_sample_xyz_s42_full/ctr_gcn/test_confusion_matrix.png)

Split này đo clip khác của **signer và phiên thu quen thuộc**, không đo signer mới. Hai lượt dùng tập test khác nhau nên không lấy chênh lệch điểm làm tác động riêng của một yếu tố. HD-GCN và CTR-GCN trên split trộn chỉ khác **một mẫu đúng**.

## Chạy lại

```powershell
cd D:\VOYA\Lab\CTR-GCN
python -X utf8 prepare_new_resource_alphabet.py
python -X utf8 prepare_new_resource_sample_split.py
python -X utf8 run.py compare --scope alphabet --split-mode signer-disjoint --manifest-dir D:\VOYA\Lab\CTR-GCN\manifests\new_resource_alphabet_signer_v1 --feature-mode xyz --augmentation-profile full --epochs 80 --batch-size 32 --early-stopping-patience 15 --seed 42 --device cuda
python -X utf8 run.py compare --scope alphabet --split-mode sample --manifest-dir D:\VOYA\Lab\CTR-GCN\manifests\new_resource_alphabet_sample_s42_v1 --feature-mode xyz --augmentation-profile full --epochs 80 --batch-size 32 --early-stopping-patience 15 --seed 42 --device cuda
python -X utf8 web_app.py --port 8767 --device cuda
```

Mở [web thử camera](http://127.0.0.1:8767) để chọn phiên và kiến trúc. Dữ liệu MSL-ABC có thể thêm riêng qua `run.py prepare-msl`; hai lượt báo cáo ở trên không dùng MSL.

## Multi-VSL từ video chính diện

`Videos_demo` có 352 video chính diện thuộc 297 nhãn từ vựng. MediaPipe trích xuất đạt ngưỡng ≥36/60 frame ở **285 video, 245 nhãn**; 67 video bị loại. Trong 245 nhãn còn lại, 209 nhãn chỉ có một video, 32 nhãn có hai, 4 nhãn có ba. Chi tiết: `processed_xyz_16x9/inventory.json` và `extraction.json`. Bộ skeleton 2D có 28.406 clip chính diện, nhưng chúng không bổ sung thêm video `xyz`.

```powershell
cd D:\VOYA\Lab\CTR-GCN
python prepare_multivsl.py audit
python prepare_multivsl.py extract
# Khi đã có video chính diện đầy đủ:
python prepare_multivsl.py split --mode signer-disjoint
python run.py compare --scope multivsl --split-mode signer-disjoint --manifest-dir "D:\VOYA\Lab\dataset\Multi VSL\processed_xyz_16x9" --feature-mode xyz --augmentation-profile full --epochs 100 --batch-size 32 --early-stopping-patience 15 --device cuda
```

Bộ trích xuất dò tay trên frame gốc để giữ độ rõ, rồi quy đổi tọa độ sang canvas 16:9 có viền, lấy 60 frame × 42 khớp × `xyz` và chuẩn hóa như VOYA. Augmentation VOYA `full` chỉ chạy lúc train; val/test dùng clip gốc. Với seed 42, bản demo có **0 nhãn** xuất hiện ở cả ba tập khi tách signer, nên lệnh `split` dừng và chưa có model mới. Cần video chính diện đầy đủ để đánh giá bài toán 1.000 nhãn một cách đáng tin cậy.

## ViSignLanguage-Video (100 từ vựng)

Thư mục `train` có 3.875 MP4 nhưng chỉ 2.776 nội dung khác nhau; 2 nội dung được gán nhãn mâu thuẫn đã bị loại, còn **2.774 video duy nhất ở 100 lớp**. Hai tập test của cuộc thi không có nhãn cục bộ và có nội dung trùng train/test khác, nên chỉ dùng `train` để tạo split mới. CSV metadata có 828 dòng tên nhãn lỗi mã hóa; tên thư mục và `label_mapping.pkl` là nguồn nhãn. Báo cáo đầy đủ: `D:\VOYA\Lab\dataset\ViSignLanguage-Video\processed_xyz_16x9\audit.json`.

```powershell
cd D:\VOYA\Lab\CTR-GCN
python -X utf8 prepare_visign.py audit
python -X utf8 prepare_visign.py extract
python -X utf8 prepare_visign.py split --seed 42
python -X utf8 run.py compare --scope visign --split-mode sample --manifest-dir D:\VOYA\Lab\dataset\ViSignLanguage-Video\processed_xyz_16x9 --feature-mode xyz --augmentation-profile full --epochs 100 --batch-size 32 --early-stopping-patience 15 --device cuda
```

Extractor chỉ xử lý một bản cho mỗi hash, dò trên frame gốc 224×224, quy đổi tọa độ sang canvas 16:9, lấy mẫu thành 60 frame rồi chuẩn hóa như VOYA. Lượt chạy hiện tại có **2.100 clip đạt, 99 lớp** (train 1.646 / val 226 / test 226); lớp **Thương** bị loại vì chỉ còn 2 clip đạt. Test accuracy / macro-F1 lần lượt: HandGCN **70,80% / 60,64%**, HD-GCN **85,40% / 76,86%**, CTR-GCN **88,05% / 81,18%**. Augmentation `full` chỉ áp dụng khi train. Web nhận một hoặc hai tay cho model từ vựng, lặp 30 lần đo camera thành 60 frame và dự đoán một lần mỗi lượt; bỏ tay khỏi khung hoặc bấm "Thử từ tiếp theo" để bắt đầu lượt mới. Model bảng chữ cái vẫn nhận một tay. Không có danh tính signer, nên split này không đo khả năng tổng quát sang signer mới.
