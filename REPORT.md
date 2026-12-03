# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt`
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test (tổng 99 box: `car` 78, `truck` 13, `pedestrian` 8).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng `tools/al.py init --seed 42` chọn 20 ảnh phân tầng trải đều qua cả 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`: mỗi đoạn 3 ảnh; `R10`: 2 ảnh) và bảo đảm các ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Lý do: giúp tập huấn luyện khởi đầu có bối cảnh, góc đường và ánh sáng đa dạng hơn, tránh lặp lại các khung hình gần giống hệt nhau.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Bám sát theo `docs/GUIDELINE.md`, không tự đặt quy ước ngoài hướng dẫn. Áp dụng chặt ngưỡng chiều cao tối thiểu 16 px (loại bỏ mọi box thấp hơn 16 px trên ảnh 480 × 300), phân tách pickup thùng thấp chuẩn là `car` và bỏ qua xe buýt, rơ-moóc, người đang đạp xe.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.639 | 0.755 | 0.747 | 0.751 | 0.795 | 0.247 | 0.875 |
| round0 | 20 | 0.681 | 0.772 | 0.717 | 0.743 | 0.864 | 0.336 | 0.842 |
| round1 | 35 | 0.630 | 0.748 | 0.778 | 0.762 | 0.842 | 0.183 | 0.864 |
| round2 | 50 | 0.647 | 0.734 | 0.808 | 0.769 | 0.867 | 0.224 | 0.850 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 68 / 0 / 2 / 2 / 3 | `d19_229.jpg` (uncertainty `0.7638`, trong khi ảnh cao nhất là `d19_243.jpg` đạt `0.9576`): xe bán tải trắng lớn sát mép trái bị cắt khung hình khiến model dự đoán chồng 2 box (`car` và `truck`, IoU 0,97) cùng một rơ-moóc lưới ngược sáng ngay chính giữa, làm model phân vân mạnh giữa hai lớp `car` và `truck`. |
| round2 | 15 / 15 | 52 / 0 / 0 / 1 / 2 | `d19_237.jpg` (uncertainty `0.8076`, cao nhất vòng): cảnh ngược sáng hoàng hôn có bóng cây dài phủ ngang mặt đường, nhiều vật thể nhỏ và phương tiện ở xa làn ngược chiều kèm xe bán tải đỗ bị che một phần sau bụi cây ở vỉa hè bên phải nên độ tin cậy dự đoán rơi về quanh 0,5. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): Sau khi huấn luyện đến `round2` (50 ảnh), `mAP50` tăng từ `0.639` (baseline) lên `0.647` (đỉnh `0.681` ở `round0`), `Recall` tăng mạnh và đều qua các vòng (`0.747` → `0.717` → `0.778` → `0.808`), giúp `F1` đạt mức cao nhất `0.769` (so với `0.751` của baseline), dù `Precision` giảm nhẹ (`0.755` → `0.734`) do model dự đoán mạnh dạn hơn. Theo từng lớp ở `round2` so với baseline: `AP50 car` tăng rõ rệt (`0.795` → `0.867`), `AP50 pedestrian` giữ ở mức cao (`0.875` → `0.850`), còn `AP50 truck` thấp và dao động (`0.247` → `0.336` ở `round0` → `0.183` ở `round1` → `0.224` ở `round2`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** `car` cải thiện nhiều nhất (`+0.072` AP50, `Recall` đạt `0.897` — 70/78 box) vì chiếm tỷ lệ lớn nhất trong cả 3 vòng huấn luyện (tổng 144 box `car` trên 50 ảnh) nên đầu phát hiện học nhanh ranh giới và tiêu chuẩn gán nhãn của bài. `truck` kém nhất (`AP50 = 0.224`, `TP = 5`, `FP = 11`, `FN = 8`) do hai nguyên nhân: (1) dữ liệu huấn luyện quá ít mẫu (`truck` chỉ có 14 box trong toàn bộ 50 ảnh: 6 ở `round0`, 7 ở `round1`, 1 ở `round2`) và (2) định nghĩa khác biệt so với trọng số COCO gốc (COCO xếp xe bán tải/pickup vào `truck`, trong khi guideline của bài xếp pickup thùng thấp là `car`), khiến với `freeze=23` model vẫn hay nhầm giữa pickup/SUV cỡ lớn và `truck`.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - **Bỏ sót (FN):** `d19_266.jpg` (`round2` có tổng `fn`: `car` 8, `truck` 8, `pedestrian` 3) — model bỏ sót 2 người đi bộ (`pedestrian`) đứng sát nhau cạnh cốp sau xe đang mở (`xtl=278..301` đang cúi người lấy hành lý vào cốp tối màu và `xtl=310..321` đứng ngay phía sau trong vùng tối gần hàng rào cây). Giả thuyết: tư thế cúi gập người không điển hình, bị che khuất một phần bởi cửa cốp/vali, độ tương phản thấp với nền tối và lớp `pedestrian` chỉ có 11 box trong tập train 50 ảnh.
  - **Nhận nhầm (FP):** `d19_253.jpg` (`round2` có tổng `fp`: `car` 17, `truck` 11, `pedestrian` 1) — model dự đoán nhầm `pedestrian` với độ tin cậy `0.45` (`x1=439.2, y1=121.6, x2=467.2, y2=183.9`) lên một người đang ngồi đạp xe đạp sát mép phải ảnh (thấy rõ khung đỏ trên `results/round2/preview.jpg`). Ngoài ra ở `d19_184.jpg`, model cũng nhận nhầm xe bán tải thùng thấp (`car`) thành `truck` với độ tin cậy `0.89`. Giả thuyết: trọng số tiền huấn luyện COCO coi cả người đi xe đạp là `person` và xe pickup là `truck`; do số mẫu phản ví dụ trong 50 ảnh train còn ít nên model vẫn giữ thiên lệch của COCO.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ảnh vòng 0 chọn phân tầng ngẫu nhiên trải đều 7 đoạn ghi có mật độ vật thể thưa hơn (trung bình `2.20` box/ảnh, nhiều khung đường thoáng). Ngược lại, ảnh model tự chọn bằng độ bất định ở vòng 1 và vòng 2 dày đặc và khó hơn rõ rệt (vòng 1 trung bình `4.80` box/ảnh, vòng 2 trung bình `3.53` box/ảnh, có tới 6 box `pedestrian` gấp đôi vòng 0), tập trung vào các ngã tư đông xe, xe xếp hàng che khuất nhau, cảnh ngược sáng/bóng râm đậm và các xe dễ gây nhầm giữa `car` và `truck`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** 30 ảnh chỉ đến từ 3 đoạn ghi (`R04`, `R05`, `R06`, mỗi đoạn 10 ảnh) nên điều kiện ánh sáng, thời tiết, bối cảnh đường phố hẹp và dễ có tương quan giữa các khung trong cùng đoạn. Đặc biệt số lượng nhãn test của các lớp thiểu số rất nhỏ (`pedestrian` chỉ có 8 box, `truck` chỉ có 13 box), nên chỉ cần model dự đoán lệch 1–2 box cũng làm `AP50` của `truck` hoặc `pedestrian` biến động mạnh, dẫn đến `mAP50` khó phản ánh ổn định chất lượng thật khi triển khai ngoài thực tế.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Dừng ở `round2` (tổng 50 ảnh train) vì đã hoàn thành đủ các vòng bắt buộc theo lộ trình bài lab, `F1` (`0.769`) và `Recall` (`0.808`) đều đạt đỉnh, và thời lượng thực hiện phù hợp để kiểm tra kỹ báo cáo trước khi nộp. Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện thêm `round3` (15 ảnh đã có sẵn trong `selections/round3.txt`) và ưu tiên rà kỹ các mẫu `truck` và `pedestrian` để giảm mất cân bằng lớp; (2) tách riêng một tập validation từ pool (không chạm vào bộ test) để thử nghiệm thêm các cấu hình như giảm `freeze` để tinh chỉnh sâu hơn đặc trưng phân biệt pickup (`car`) với `truck`, hoặc tăng cường dữ liệu cho các cảnh ngược sáng/che khuất.
