# So sánh ba kiến trúc trên ViSignLanguage-Video

- Phạm vi: `visign`; đầu vào: `xyz`; seed: `42`.
- Chia theo mẫu, phân tầng từng nhãn: signer có thể xuất hiện ở train/val/test; test đo người ký đã thấy, không phải khả năng tổng quát sang signer mới.
- Thiết bị: `cuda`.
- Augmentation train: `full`; val/test không augmentation.
- Train bổ sung: không.
- Epoch tối đa: 100; early stopping patience: 15.
- Chọn checkpoint theo macro-F1 validation; accuracy và macro-F1 test dùng để báo cáo.
- Macro-F1 được tính trên các lớp có mẫu trong split tương ứng.
- Ma trận: hàng là nhãn thật, cột là nhãn dự đoán; màu là tỷ lệ theo hàng, số trong ô là số mẫu.

| Mô hình | Tham số | Epoch chạy | Epoch tốt nhất | Val macro-F1 | Test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `voya_handgcn` | 135,076 | 96 | 81 | 0.6709 | 0.7080 | 0.6064 |
| `hd_gcn` | 303,107 | 97 | 82 | 0.8002 | 0.8540 | 0.7686 |
| `ctr_gcn` | 160,353 | 100 | 100 | 0.8135 | 0.8805 | 0.8118 |

## voya_handgcn

![Test confusion matrix for voya_handgcn](voya_handgcn/test_confusion_matrix.png)

[Số mẫu](voya_handgcn/test_confusion_counts.csv) · [Tỷ lệ theo nhãn thật](voya_handgcn/test_confusion_row_normalized.csv) · [Metric từng lớp](voya_handgcn/test_per_class.csv) · [Metric đầy đủ](voya_handgcn/metrics.json)

## hd_gcn

![Test confusion matrix for hd_gcn](hd_gcn/test_confusion_matrix.png)

[Số mẫu](hd_gcn/test_confusion_counts.csv) · [Tỷ lệ theo nhãn thật](hd_gcn/test_confusion_row_normalized.csv) · [Metric từng lớp](hd_gcn/test_per_class.csv) · [Metric đầy đủ](hd_gcn/metrics.json)

## ctr_gcn

![Test confusion matrix for ctr_gcn](ctr_gcn/test_confusion_matrix.png)

[Số mẫu](ctr_gcn/test_confusion_counts.csv) · [Tỷ lệ theo nhãn thật](ctr_gcn/test_confusion_row_normalized.csv) · [Metric từng lớp](ctr_gcn/test_per_class.csv) · [Metric đầy đủ](ctr_gcn/metrics.json)
