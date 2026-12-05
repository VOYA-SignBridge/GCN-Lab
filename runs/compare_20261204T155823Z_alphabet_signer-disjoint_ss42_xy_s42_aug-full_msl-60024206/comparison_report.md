# So sánh ba kiến trúc trên VOYA

- Phạm vi: `alphabet`; đầu vào: `xy`; seed: `42`.
- Thiết bị: `cuda`.
- Augmentation train: `full`; val/test không augmentation.
- Train bổ sung: 371 clip từ MSL-ABC (B/C/I/L/O/U/V); val/test chỉ gồm VOYA. [Nguồn, CC BY 4.0](https://doi.org/10.5281/zenodo.10067509).
- Epoch tối đa: 100; early stopping patience: 10.
- Chọn checkpoint theo macro-F1 validation; accuracy và macro-F1 test dùng để báo cáo.
- Macro-F1 được tính trên các lớp có mẫu trong split tương ứng.
- Ma trận: hàng là nhãn thật, cột là nhãn dự đoán; màu là tỷ lệ theo hàng, số trong ô là số mẫu.

| Mô hình | Tham số | Epoch chạy | Epoch tốt nhất | Val macro-F1 | Test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `voya_handgcn` | 130,007 | 39 | 29 | 1.0000 | 0.7279 | 0.6425 |
| `hd_gcn` | 297,986 | 23 | 13 | 1.0000 | 0.8382 | 0.7664 |
| `ctr_gcn` | 155,152 | 27 | 17 | 1.0000 | 0.9007 | 0.8498 |

## voya_handgcn

![Test confusion matrix for voya_handgcn](voya_handgcn/test_confusion_matrix.png)

[Số mẫu](voya_handgcn/test_confusion_counts.csv) · [Tỷ lệ theo nhãn thật](voya_handgcn/test_confusion_row_normalized.csv) · [Metric từng lớp](voya_handgcn/test_per_class.csv) · [Metric đầy đủ](voya_handgcn/metrics.json)

## hd_gcn

![Test confusion matrix for hd_gcn](hd_gcn/test_confusion_matrix.png)

[Số mẫu](hd_gcn/test_confusion_counts.csv) · [Tỷ lệ theo nhãn thật](hd_gcn/test_confusion_row_normalized.csv) · [Metric từng lớp](hd_gcn/test_per_class.csv) · [Metric đầy đủ](hd_gcn/metrics.json)

## ctr_gcn

![Test confusion matrix for ctr_gcn](ctr_gcn/test_confusion_matrix.png)

[Số mẫu](ctr_gcn/test_confusion_counts.csv) · [Tỷ lệ theo nhãn thật](ctr_gcn/test_confusion_row_normalized.csv) · [Metric từng lớp](ctr_gcn/test_per_class.csv) · [Metric đầy đủ](ctr_gcn/metrics.json)
