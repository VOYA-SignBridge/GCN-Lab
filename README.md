# VOYA Lab: HandGCN, HD-GCN, CTR-GCN

So sánh ba kiến trúc trên chuỗi skeleton bàn tay VOYA (60 frame × 42 khớp, tọa độ `xyz`). `voya_handgcn` dùng đúng model HandGCN của VOYA; `hd_gcn` và `ctr_gcn` là các bản chuyển thể cho 42 khớp tay, không phải checkpoint nguyên bản của bài báo.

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
