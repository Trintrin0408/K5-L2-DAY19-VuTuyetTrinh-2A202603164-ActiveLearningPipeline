# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), dùng chung cho baseline và mọi vòng. Cấu hình train giống nhau ở mọi vòng: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh từ ba đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh), tổng 102 box: `car` 83, `truck` 9, `pedestrian` 10. Bốn ảnh không có vật đạt tiêu chí (0 box): d19_035, d19_068, d19_139, d19_267.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42` và giữ nguyên danh sách. Công cụ lấy lần lượt từng đoạn ghi trong pool, hai ảnh cùng đoạn cách nhau ít nhất 3 giây: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh. Tập vòng 0 có 46 box: `car` 36, `truck` 4, `pedestrian` 6. Lý do: tôi thấy danh sách này đã hợp lý vì ảnh được lấy từ nhiều đoạn ghi khác nhau, nên tập train đầu tiên có nhiều loại cảnh hơn (loại đường, ánh sáng, mật độ xe).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) d19_037: pickup có thùng thấp, gắn giá chở đồ và đang kéo rơ-moóc → gán `car` theo guideline. Guideline không nói rõ phần giá nhô lên trên nóc cabin có tính vào box không. Tôi quy ước box chỉ ôm đến nóc cabin, không tính phần giá, và áp dụng cùng cách cho các xe tương tự. Rơ-moóc không gán.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.706 | 0.827 | 0.794 | 0.810 | 0.893 | 0.352 | 0.873 |
| round0 | 20 | 0.605 | 0.866 | 0.824 | 0.844 | 0.954 | 0.469 | 0.393 |
| round1 | 35 | 0.719 | 0.842 | 0.833 | 0.837 | 0.957 | 0.473 | 0.726 |
| round2 | 50 | 0.755 | 0.871 | 0.863 | 0.867 | 0.955 | 0.485 | 0.826 |

Số box đúng / nhận nhầm / bỏ sót (TP / FP / FN) theo lớp, lấy từ `results/*/metrics.json`:

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 69 / 6 / 14 | 5 / 10 / 4 | 7 / 1 / 3 |
| round0 | 77 / 6 / 6 | 3 / 2 / 6 | 4 / 5 / 6 |
| round1 | 76 / 10 / 7 | 3 / 2 / 6 | 6 / 4 / 4 |
| round2 | 78 / 8 / 5 | 3 / 2 / 6 | 7 / 3 / 3 |

Tổng số box trong tập train sau round2 (50 ảnh): `car` 143, `truck` 10, `pedestrian` 11.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 50 / 10 / 1 / 17 / 10 | d19_060 (0,898), d19_085 (0,887), d19_086 (0,873). Model phân vân vì ảnh có nhiều xe nhỏ ở xa (d19_085: 3/6 box cao dưới 25 px, d19_086: 4/6) và xe sát mép ảnh hoặc bị che (d19_060). |
| round2 | 15 / 15 | 34 / 0 / 0 / 6 / 2 | d19_157 (0,713), d19_102 (0,701), d19_129 (0,687). Model phân vân vì xe bị cắt ở mép ảnh (d19_157, d19_129) và xe nhỏ ở xa (d19_102: 2/4 box cao dưới 25 px). Hai ảnh không có box gợi ý là d19_057 và d19_061: theo quy tắc chọn, ảnh không có box nhận điểm bất định 0,5. Tôi kiểm cả hai ảnh và không thấy vật đạt tiêu chí. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau round2, mAP50 tăng từ 0,706 (baseline) lên 0,755. Theo từng lớp: `car` 0,893 → 0,955 (+0,062), `truck` 0,352 → 0,485 (+0,133), `pedestrian` 0,873 → 0,826 (−0,047). Ở round0, mAP50 giảm còn 0,605, chủ yếu vì AP `pedestrian` tụt xuống 0,393. Tập train vòng 0 chỉ có 6 box `pedestrian`, quá ít mẫu người để model học. Sau đó AP `pedestrian` lên lại 0,726 ở round1 và 0,826 ở round2.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? So với baseline, `truck` tăng AP50 nhiều nhất (+0,133), nhưng chủ yếu nhờ bớt nhận nhầm: FP giảm từ 10 xuống 2, trong khi số xe tải tìm đúng giảm từ 5 xuống 3. `truck` vẫn là lớp kém nhất (AP50 0,485, chỉ tìm đúng 3/9 xe), vì có quá ít mẫu khi train: cả ba vòng chỉ có 10 box `truck`, so với 143 box `car`.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) **Bỏ sót, d19_272 (round2):** model bỏ sót cả 4 `truck` trong ảnh. Một `truck` ở (57,126)–(120,165) bị đoán thành `car` với độ tin cậy 0,47, đúng vị trí (IoU 0,85). Giả thuyết: tập train có rất ít `truck` (10 box, so với 143 `car`) nên khi gặp xe tải model nghiêng về đoán `car`. **Nhận nhầm, d19_267 (round2):** model đoán `car` với độ tin cậy 0,64 ở (384,152)–(453,212). Vị trí đó là dãy thùng rác trên vỉa hè bên phải. Ảnh này không có vật nào đạt tiêu chí nên nhãn test có 0 box. Giả thuyết: thùng rác trông giống xe (khối tối, hình hộp, đứng sát lề đường như xe đỗ).
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Ảnh model chọn đông xe và khó hơn: vòng 1 trung bình 5,2 box/ảnh và không có ảnh trống, còn 20 ảnh tôi chọn ở vòng 0 trung bình 2,3 box/ảnh và có 4 ảnh trống. Ở vòng 2, tôi giữ nguyên 34/36 box gợi ý (94%), so với 50/71 (70%) ở vòng 1. Tôi cho rằng đó là vì model round1 đã tốt hơn.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có 9 `truck` và 10 `pedestrian`, nên mỗi vật tìm đúng hoặc bỏ sót làm recall của lớp đó thay đổi khoảng 0,10–0,11. Vì vậy, những chênh lệch nhỏ của AP50 giữa các vòng, ví dụ `truck` 0,469 → 0,473 → 0,485, chưa đủ để kết luận model tốt hơn.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở vòng 2, vì rubric chỉ yêu cầu đến vòng 2 (vòng 3 là tự chọn) và tôi không còn đủ thời gian. Nếu có thêm hai giờ, tôi sẽ chạy vòng 3 (`selections/round3.txt` đã có sẵn), thêm ảnh có nhiều `truck` để bù cho lớp yếu nhất, và train mỗi vòng với nhiều seed để biết kết quả dao động bao nhiêu.
