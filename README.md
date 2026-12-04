# Lab: HD-GCN, CTR-GCN và dữ liệu bảng chữ cái

## Mục tiêu

Kết hợp dữ liệu landmark của VOYA với dataset `Tri1/Multi-VSL-front-skeleton` để huấn luyện và so sánh **ba kiến trúc: VOYA HandGCN, HD-GCN và CTR-GCN**. Đo riêng tác động của nguồn dữ liệu bổ sung và data augmentation, rồi xác định chữ cái cần cải thiện dựa trên kết quả theo từng lớp.

Lab ghi hiện vật thí nghiệm riêng, nhưng import loader và `HandGCNModel` từ `VOYA-Collector` để dùng đúng dữ liệu cũ. Chưa đưa mô hình thử nghiệm vào sản phẩm trước khi có kết quả kiểm chứng.

## Hiện trạng đã đối chiếu

- Đầu vào của pipeline hiện tại là chuỗi `60 × 126`: 60 frame, mỗi frame gồm 42 landmark của hai tay với tọa độ `(x, y, z)`.
- Model đăng ký dưới tên `handgcn`, `hdgcn` và `hd_gcn` đều trỏ tới `HandGCNModel` tự xây trong `processed/train_utils/models/hd_gcn.py`. Cần ghi rõ đây là baseline HandGCN hiện tại; không gọi nó là bản tái hiện chính thức của HD-GCN.
- Pipeline đã có augmentation cho train, với các profile `none`, `spatial`, `temporal`, `full`. Cấu hình nghiên cứu có kiểm tra phiên bản contract và không cho bật temporal masking khi đầu vào thiếu kênh đánh dấu frame hợp lệ.
- Ba split gốc `processed/splits/train.csv`, `val.csv`, `test.csv` là hiện vật nghiên cứu đóng băng, có SHA-256 trong `FROZEN_RESEARCH_SPLITS.json`. Không sửa hoặc tạo lại các file này để thêm dữ liệu.
- Split gốc có 23 nhãn chữ cái đơn. Chữ `P` có 3 mẫu train, 1 mẫu validation, 1 mẫu test; nhiều chữ khác chỉ có 3–5 mẫu test. Số mẫu ít làm ước lượng độ chính xác từng chữ thiếu ổn định.
- Multi-VSL cung cấp skeleton DWPose 2D theo clip `(T, 128, 2)` với confidence; card mô tả khoảng 28.406 clip camera trước và 1.000 gloss mức từ. Repo Hugging Face chưa kèm bảng ID → tên gloss hoặc split ở cấp gốc. Bảng split/ID số nằm ở repo nghiên cứu Multi-VSL riêng; cần kiểm tra từng basename có khớp file skeleton và tra được tên ký hiệu trước khi trộn nhãn.
- Card Multi-VSL mô tả 128 điểm nhưng các nhóm điểm được liệt kê cộng thành 133. Không được đoán vị trí 42 điểm tay từ mô tả này; phải kiểm tra file mẫu và mã trích xuất DWPose.

## Ma trận so sánh chính

Ba model đã có implementation riêng cho dữ liệu VOYA. HD-GCN và CTR-GCN giữ các cơ chế chính và lịch 10 stage của mã tác giả, nhưng đồ thị được chuyển sang 42 landmark của hai tay. Đây là bản **chuyển thể theo bài báo**, không dùng được checkpoint huấn luyện trên NTU 25 khớp. `voya_handgcn` vẫn là baseline độc lập.

| Dữ liệu train | VOYA HandGCN | HD-GCN | CTR-GCN | Validation/test |
| --- | --- | --- | --- | --- |
| VOYA gốc | Run A1 | Run A2 | Run A3 | Cùng tập VOYA cố định |
| VOYA + Multi-VSL đã khớp nhãn | Run B1 | Run B2 | Run B3 | Cùng tập VOYA cố định |

Ban đầu tắt augmentation ở cả sáu run để đo tác động của kiến trúc và dữ liệu. Sau đó lặp lại ma trận với từng cấu hình augmentation đã chọn, cùng seed và ngân sách huấn luyện. Nếu có nhãn Multi-VSL không tương ứng với VOYA, không gán ép vào lớp VOYA: dùng chúng cho thí nghiệm **pretrain trên Multi-VSL → fine-tune trên VOYA** riêng, ngoài sáu run trộn dữ liệu.

Ba kiến trúc phải nhận cùng biểu diễn đầu vào. Multi-VSL chỉ có `x,y`, còn VOYA có `x,y,z`; phương án khởi đầu là chiếu cả hai về 42 điểm tay × 2 tọa độ, sau khi xác minh thứ tự điểm, tay trái/phải, chiều trục và normalization. Nếu sau này giữ `z` cho VOYA thì đó là một thí nghiệm khác, không so trực tiếp với nguồn Multi-VSL 2D.

## Thiết kế thí nghiệm

1. **Kiểm kê dữ liệu:** lập bảng số mẫu theo chữ, signer, phiên thu, nguồn, split và phiên bản feature. Kiểm tra file feature có tồn tại và đúng shape; phát hiện mẫu trùng hoặc gần trùng.
2. **Hợp nhất dữ liệu:** kiểm tra bảng ID → tên gloss, ghép CSV gốc với basename `.npz`, lọc lớp có nghĩa ký hiệu trùng VOYA, chuyển hai nguồn sang cùng hợp đồng feature. Ghi provenance và lý do nhận/loại cho từng lớp.
3. **So sánh kiến trúc:** chạy `voya_handgcn`, `hd_gcn`, `ctr_gcn` trên cùng hợp đồng đầu vào và cùng nhãn. Alias `hdgcn` trong repo VOYA vẫn là `HandGCNModel`; Lab không dùng alias đó để chỉ HD-GCN theo bài báo. Giữ cùng split, tiền xử lý, ngân sách tuning và các seed khi so sánh.
4. **Ablation augmentation:** so sánh lần lượt `none`, chỉ biến đổi không gian, chỉ biến đổi thời gian và kết hợp. Chỉ augment tập train; lưu chính xác tham số và phiên bản contract. Kiểm tra biến đổi có giữ ý nghĩa của từng ký hiệu, đặc biệt với các chữ phụ thuộc hướng hoặc tay thuận.
5. **Bổ sung dữ liệu:** chọn chữ cần thêm dựa trên số mẫu **và** lỗi theo lớp. Dữ liệu ngoài phải có nguồn, giấy phép/quyền sử dụng, người ký hoặc nhóm người ký, quy ước nhãn, cách trích landmark, phiên bản normalization và thông tin camera nếu có. Ánh xạ nhãn sau khi kiểm tra cùng ngôn ngữ ký hiệu và cùng biến thể; không gộp chỉ vì tên chữ giống nhau. Giấy phép của repo Hugging Face hiện ghi `unknown`, nên xác minh quyền sử dụng trước khi chia sẻ dataset hoặc checkpoint.
6. **Đánh giá:** báo cáo macro-F1, balanced accuracy, precision/recall/F1 và support theo chữ, confusion matrix, độ lệch chuẩn qua nhiều seed. Với chữ có rất ít mẫu test, ghi cả số đúng/sai và không diễn giải phần trăm đơn lẻ như một kết luận chắc chắn. Kiểm tra riêng dữ liệu mobile và dữ liệu từ nguồn ngoài khi có đủ mẫu.

## Quy tắc chia dữ liệu

- Tạo split mới và manifest riêng cho mọi thí nghiệm có dữ liệu bổ sung; giữ nguyên split gốc.
- Chia theo signer hoặc phiên thu trước khi tách train/validation/test để các frame hay mẫu rất giống nhau không xuất hiện ở nhiều tập.
- Không dùng test để chọn augmentation, siêu tham số hoặc chữ cần thêm sau khi đã xem kết quả. Nếu cần lặp lại quá trình chọn, dùng validation hoặc tạo test mới chưa xem.
- Trong ma trận chính, chỉ thêm dữ liệu Multi-VSL vào train. Giữ validation/test VOYA giống hệt cho cả sáu run; không để signer hoặc cùng clip Multi-VSL lọt sang tập đánh giá. Sau đó tạo test ngoài độc lập để đo khả năng chuyển nguồn dữ liệu.

## Đầu ra mong muốn cho mỗi lượt chạy

Mỗi run cần có `config`, seed, mã commit, manifest/split checksum, metric tổng hợp, metric từng chữ, confusion matrix và checkpoint. Bảng so sánh cuối cùng đặt cả sáu run cạnh nhau để tách ba tác động: **kiến trúc**, **augmentation**, **dữ liệu bổ sung**.

## Mốc bắt đầu

Việc đầu tiên là lập bảng nhãn chung VOYA ↔ Multi-VSL và kiểm tra một mẫu `.npz` từ mỗi nguồn. Nếu chưa xác minh được ánh xạ gloss hoặc vị trí điểm tay DWPose, chưa tạo tập train trộn. Chưa nên kết luận chữ nào “nhận dạng kém” chỉ từ số mẫu: cần kết quả dự đoán theo từng chữ và đánh giá trên tập đủ đại diện.

## Khung ba kiến trúc đã triển khai

`run.py` giữ toàn bộ file `.npz` tại `VOYA-Collector/dataset/features` và chỉ tạo CSV/manifest lọc trong Lab. Nó dùng trực tiếp `NPZSignDataset` của VOYA, ánh xạ nhãn bằng `class_uid`, và chạy ba model riêng:

| Tên CLI | Implementation | Cơ chế chính |
| --- | --- | --- |
| `voya_handgcn` | VOYA `HandGCNModel` hiện có | baseline sản phẩm |
| `hd_gcn` | `labcore/hd_gcn.py` | 4 cấp phân rã đồ thị, 3 hướng cạnh/cấp, EdgeConv, attention gộp cấp |
| `ctr_gcn` | `labcore/ctr_gcn.py` | 3 graph subset, refinement topology theo channel và mẫu |

Hai model mới có 10 graph-temporal stage, 4 nhánh temporal, giảm thời gian ở stage 5 và 8. `--base-width 16` mặc định để thử CPU; dùng `--base-width 64` để đạt lịch số channel 64/128/256 của mã tác giả. Cả hai vẫn dùng một bộ xương 42 khớp tay và một người; kết quả không tương đương benchmark NTU. Mã tham khảo: [HD-GCN paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Lee_Hierarchically_Decomposed_Graph_Convolutional_Networks_for_Skeleton-Based_Action_Recognition_ICCV_2023_paper.pdf), [HD-GCN authors' code](https://github.com/Jho-Yonsei/HD-GCN), [CTR-GCN paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Chen_Channel-Wise_Topology_Refinement_Graph_Convolution_for_Skeleton-Based_Action_Recognition_ICCV_2021_paper.pdf), [CTR-GCN authors' code](https://github.com/Uason-Chen/CTR-GCN).

```powershell
cd D:\VOYA\Lab\CTR-GCN
python run.py prepare --scope all
python run.py prepare --scope alphabet
python run.py smoke --scope alphabet --feature-mode xy
python run.py train --scope alphabet --feature-mode xy --model voya_handgcn --epochs 20
python run.py train --scope alphabet --feature-mode xy --model hd_gcn --epochs 20
python run.py train --scope alphabet --feature-mode xy --model ctr_gcn --epochs 20
python run.py compare --scope alphabet --feature-mode xy --epochs 100 --batch-size 32 --seed 42 --early-stopping-patience 10 --device cuda
```

`--feature-mode xy` lấy cùng 42 điểm tay × 2 tọa độ từ VOYA để chuẩn bị cho dữ liệu DWPose 2D sau này. `--feature-mode xyz` giữ đầu vào VOYA `60 × 126` để chạy tham chiếu riêng. Lệnh `compare` huấn luyện cả ba model theo cùng feature mode, manifest, seed, epochs, batch size và learning rate; ghi `comparison.json` cùng metric/checkpoint mỗi model. Số tham số được ghi để xem xét khác biệt ngân sách mô hình. Nên chạy nhiều seed và tổng hợp trung bình/độ lệch chuẩn trước khi kết luận.

`train` và `compare` có early stopping theo **macro-F1 trên validation**, mặc định `--early-stopping-patience 10` và `--early-stopping-min-delta 0`. `--epochs` là số epoch tối đa; nếu validation không cải thiện đủ ngưỡng trong 10 epoch liên tiếp thì dừng model đó. Checkpoint luôn giữ epoch có macro-F1 cao nhất, kể cả khi mức tăng chưa đủ ngưỡng để đặt lại patience; checkpoint này được nạp trước khi đánh giá test. Dùng `--early-stopping-patience 0` để tắt. `metrics.json` và `comparison.json` ghi số epoch thực chạy, epoch tốt nhất và trạng thái dừng sớm. Mỗi model trong `compare` có bộ đếm patience riêng.

Mỗi run xuất confusion matrix trên **test** thành `test_confusion_counts.csv` (số mẫu), `test_confusion_row_normalized.csv` (tỷ lệ theo nhãn thật), và `test_confusion_matrix.png` (màu theo tỷ lệ, số trong ô theo số mẫu). `test_per_class.csv` chứa precision, recall, F1 và support. Lệnh `compare` tạo thêm `comparison_report.md` với bảng accuracy/F1 và ba ảnh ma trận trong cùng báo cáo. Trong ma trận, **hàng = nhãn thật; cột = nhãn dự đoán**. Xuất ảnh cần `matplotlib` trong môi trường Python. Nếu muốn chạy đủ đúng 100 epoch, đặt `--early-stopping-patience 0`; với mặc định, 100 chỉ là giới hạn tối đa.

Ở máy hiện tại, split gốc có 35 mẫu chữ `Q` không có feature local (24 train, 5 validation, 6 test). `prepare` ghi các mẫu này vào `rejected.json`, loại `Q` khỏi nhãn train và tạo manifest **38 lớp toàn bộ** hoặc **22 chữ cái**. Khi tải đủ feature `Q`, chạy lại `prepare` để kiểm kê và tạo manifest mới. Trainer của Lab từ chối dùng manifest nếu CSV đã đổi hoặc loader đột ngột bỏ thêm mẫu.

`smoke` chỉ kiểm tra đọc dữ liệu, forward và backward trên 2 mẫu; `train` mới tạo checkpoint và `metrics.json` trong `runs/`. Các run cũ `integration_ctr_gcn_lab` dùng mô hình prototype trước khi hoàn thành CTR-GCN, không đưa vào bảng so sánh mới. Trên máy này GPU RTX 4070 Laptop (`sm_89`) chạy được bản PyTorch hiện tại qua binary CUDA `sm_86`; `--device auto` kiểm tra một CUDA kernel thực tế rồi dùng GPU khi thành công. Đã chạy `compare` một epoch, batch 32, cả ba kiến trúc trên CUDA tại `runs/verification_gpu_20261204`.

Đã chạy `compare` một epoch với VOYA alphabet (`xy`, seed 42, batch 32, width 16); hiện vật tại `runs/verification_three_models_20261204`. Cả ba run tạo được checkpoint và metric. Đây là phép kiểm tra tích hợp, **không phải kết quả xếp hạng kiến trúc**: một epoch và một seed chưa đủ để so sánh chất lượng.
