# Kế hoạch triển khai 3 tuần — Sim2Real Style Transfer

Nhóm gồm 5 người: Lead 1, Lead 2, TV3, TV4 và TV5. Ngày 1 là ngày nhóm chính thức bắt đầu; các mốc là mục tiêu làm việc, chưa phải tiến độ đã hoàn thành. Giữ tên file hiện tại để các liên kết trong repo tiếp tục hoạt động.

> [!IMPORTANT]
> **Nguyên tắc tận dụng Starter Repo:** Các khung code cơ bản (`taxonomy.py`, `fda.py`, `evaluate_prelabel.py`, `consistency_gate.py`, `visualize_comparison.py`) đã có sẵn trong repo theo chuẩn **10 lớp 2D Object Detection của `BDD100K`** (`configs/taxonomy_bdd100k.yaml`). Các thành viên không viết lại từ đầu mà mở rộng/tinh chỉnh trực tiếp trên khung hiện có.

## 1. Mục tiêu và hướng triển khai

**Hoàn thành bài toán bắt buộc trước, sau đó mới triển khai một hướng nâng cao.**

Bài toán chính: chuyển ảnh mô phỏng (`Virtual KITTI 2` / `SHIFT`) sang phong cách ảnh giao thông thực (`BDD100K`) bằng style transfer, rồi đo chất lượng pre-label trước và sau. Dùng cùng một mô hình sinh nhãn tự động (pre-labeler) cho cả hai phía để xác định tác động của style transfer.

Codebase hiện tại đã chuẩn hóa theo **10 lớp 2D Object Detection gốc của `BDD100K`** (`configs/taxonomy_bdd100k.yaml`, `configs/cvat_labels.json`) với bộ chấm 2D BBox. Lead 1 đối chiếu bản đề/rubric gốc trong ngày 1 để xác nhận có yêu cầu bổ sung **mask mAP@[.5:.95]** (`COCOeval segm`) hay dùng **2D BBox mAP** làm chỉ số chính; nếu cần mask, ghi rõ điều chỉnh và ưu tiên bổ sung mask trước khi chốt kết quả chính.

Hướng ban đầu là **img2img pretrained với ControlNet Canny**, tận dụng runner đã có (`src/style_transfer/diffusion_controlnet.py`). FDA là baseline phụ để kiểm tra luồng dữ liệu. Không đặt yêu cầu train mô hình từ đầu. Fine-tune là tinh chỉnh trọng số pretrained; chỉ thực hiện khi có nhu cầu cụ thể, dữ liệu phù hợp và ước lượng thời gian.

## 2. Hai mức bàn giao

| Mức | Công việc | Điều kiện hoàn thành |
| --- | --- | --- |
| **A — Bắt buộc** | Chuẩn hóa ảnh và GT (10 lớp `BDD100K`; bổ sung mask nếu rubric yêu cầu); chạy img2img pretrained; sinh pre-label trước/sau; chấm điểm; dựng demo | Có bộ ảnh chạy xuyên suốt, đầu ra đúng quy ước, bảng điểm và demo chạy lại được |
| **B — Nâng cao** | Chọn một cải tiến: bảo vệ vật thể nhỏ (`instance_protect.py`), fine-tune nhẹ mô hình chuyển phong cách (LoRA / CycleGAN-Turbo), hoặc thêm baseline CycleGAN/CUT | So sánh với bản A trên cùng tập đánh giá và cùng checkpoint pre-labeler; ghi cả kết quả tốt và xấu |

Chỉ bắt đầu mức B khi bản A đáp ứng checklist ở mục 8. Giữ bản A chạy được trong suốt thời gian phát triển nâng cao. Nếu mức A trễ, giảm phạm vi mức B để bảo đảm bàn giao.

Trong 3 tuần này, chưa triển khai đồng thời CycleGAN, CUT, CycleGAN-Turbo, nhiều ControlNet, LoRA và SAM gate. Huấn luyện detector trên ảnh stylized rồi đánh giá trên ảnh thật là hướng mở rộng riêng, chưa thuộc đường bàn giao chính.

## 3. Các quyết định phải chốt trong ngày 1

| Quyết định | Người chốt | Bằng chứng cần có |
| --- | --- | --- |
| Máy GPU và môi trường chung | Lead 2 | Chạy thành công một ảnh; ghi GPU, VRAM sử dụng, thời gian và phiên bản thư viện |
| Một nguồn Sim: SHIFT hoặc VKITTI2 | TV3 + Lead 1 | Đọc và vẽ đúng ảnh với GT (box/mask); thống kê các lớp thực sự có trong subset |
| Nguồn ảnh thực BDD100K | TV3 | Danh sách ảnh tham chiếu và điều kiện thời tiết/ánh sáng; chưa tải toàn bộ dataset |
| Checkpoint pre-labeler và chuẩn 10 lớp BDD100K | Lead 1 | Vẽ được prediction; bảng lớp hỗ trợ, lớp thiếu (ví dụ `rider`, `traffic sign` ở YOLO COCO) và xác nhận yêu cầu box vs. mask theo rubric |
| Cấu hình img2img và kích thước ảnh | Lead 2 + TV4 | Một cặp ảnh trước/sau, cùng tên file; nhãn và ảnh còn khớp tọa độ |
| Lệnh chạy và nơi lưu kết quả | Lead 1 + TV5 | Hướng dẫn chung đủ để người thứ hai chạy lại |

Nếu checkpoint chưa phủ đủ 10 lớp `BDD100K`, Lead 1 đánh giá cách ánh xạ hoặc nhu cầu fine-tune pre-labeler (ví dụ cờ `--bdd10-weights`) trong bước chuẩn bị. Đây là điểm chặn phải xử lý sớm. Khi đã chốt, giữ nguyên checkpoint cho phép so sánh trước/sau; nếu đổi checkpoint phải chạy lại cả hai phía.

Không giả định một dataset hay subset có đủ cả 10 lớp. Giữ schema 10 lớp trong `configs/taxonomy_bdd100k.yaml`, báo số instance từng lớp và lớp không có GT; không trình bày kết quả trên vài lớp như bằng chứng đã đánh giá đủ toàn bộ hệ lớp.

## 4. Dữ liệu và cách đánh giá

### Quy mô ban đầu

- **2 ảnh tích hợp:** mọi thành viên dùng chung ngay ngày 1 để kiểm tra định dạng và đường dẫn.
- **20–50 ảnh demo / gói mồi:** dùng phát hiện lỗi và chuẩn bị trình diễn; chưa đủ để kết luận hiệu quả chung.
- **Tập đánh giá mở rộng:** mục tiêu làm việc ban đầu 100–300 ảnh (có thể mở rộng lên 1.000–3.000 ảnh nếu tốc độ GPU cho phép), điều chỉnh sau khi đo tốc độ và kiểm tra độ phủ lớp. Đây là quy mô dự kiến, chưa phải bảo đảm về độ tin cậy thống kê.

TV3 tạo manifest, tức danh sách ID ảnh cố định, trong `data/splits/`. Tách ảnh chỉnh tham số khỏi tập đánh giá cuối theo scene/video; tránh frame gần nhau hoặc biến thể cùng cảnh nằm ở các tập khác nhau. Nếu fine-tune, có tập train riêng và không dùng test để học phong cách hay chọn checkpoint. Nếu đánh giá trên ảnh thật về sau, ảnh BDD100K test cũng phải tách khỏi ảnh tham chiếu/học phong cách.

GT phải đến từ nhãn nguồn đã kiểm tra hoặc nhãn được người kiểm định. Không dùng prediction của pre-labeler làm GT để chấm chính nó. Nếu rubric yêu cầu mask mà nguồn chỉ có box, cần bổ sung mask hợp lệ trước khi báo điểm chính.

### Chỉ số cần báo cáo

| Chỉ số | Cách hiểu và quy tắc |
| --- | --- |
| **mAP@[.5:.95] và chênh lệch sau − trước ($\Delta\text{mAP}$)** | Chỉ số chính (2D BBox hiện có; dùng `pycocotools.COCOeval` chế độ `segm` nếu đề yêu cầu mask) |
| AP50, AP theo lớp/kích thước ($\text{AP}_{\text{small}}$) | Giải thích nhóm vật thể được cải thiện hoặc bị ảnh hưởng; ghi N/A nếu không có GT phù hợp |
| Precision/recall & Retention tại ngưỡng cố định | Chỉ số tự động về nhãn dùng được; ghi confidence, IoU và mẫu số; matching cùng lớp, một-một |
| Kiểm tra thủ công (CVAT) & `consistency_gate.py` | Ghi tỷ lệ nhãn giữ nguyên, sửa, xóa, vật thể bỏ sót và vật thể bị biến dạng sau dịch ảnh |
| Thời gian xử lý | Ghi riêng chuyển phong cách, pre-label và phần cứng; phân biệt kết quả lưu sẵn với chạy trực tiếp |

Khóa confidence và IoU trước khi đánh giá cuối. Precision/Retention tự động không đồng nghĩa với tỷ lệ nhãn được người gán nhãn chấp nhận trên CVAT. Chỉ tuyên bố tiết kiệm thời gian khi đã đo cả thời gian sửa và bổ sung nhãn bỏ sót.

Không xóa GT khó dựa trên kết quả detector để tăng điểm. Giữ bộ đánh giá và mẫu số ban đầu; báo riêng vật thể hỏng do style transfer. Thống kê ảnh chuyển đổi thất bại và cách xử lý, không âm thầm bỏ khỏi kết quả. Báo cả chênh lệch âm, không cải thiện và giới hạn độ phủ lớp. Nếu đủ dữ liệu, lấy mẫu lại theo scene/video để ước lượng khoảng tin cậy của chênh lệch.

## 5. Phân công 5 thành viên

| Vai trò | Phần bắt buộc — tuần 1 | Sau khi bản A ổn định | Sản phẩm bàn giao |
| --- | --- | --- | --- |
| **Lead 1 — Pre-label và đánh giá** | Chốt checkpoint, mapping 10 lớp BDD100K; xác nhận box/mask (tích hợp COCOeval `segm` nếu cần); quản lý phép so sánh | Khóa cấu hình đánh giá; chạy `consistency_gate.py`, kiểm tra kết quả nâng cao và tổng hợp số liệu cuối | Prediction JSON, bảng điểm, cấu hình và hướng dẫn đánh giá |
| **Lead 2 — Chuyển phong cách** | Dựng môi trường GPU; chạy img2img pretrained (ControlNet); lưu seed, prompt, checkpoint và thời gian | Triển khai một cải tiến đã chọn (`instance_protect.py`, Depth ControlNet, hoặc fine-tune nhẹ), phối hợp TV4 | Ảnh stylized và thông tin tái lập từng lượt chạy |
| **TV3 — Dữ liệu và nhãn** | Bàn giao 2 ảnh ngày 1, sau đó gói 20–50 ảnh; chuẩn hóa GT 10 lớp BDD100K, mapping và split | Mở rộng tập đánh giá; kiểm tra phân bố lớp, kích thước, nguồn và tách scene | Ảnh, COCO annotations, manifest và thống kê lớp |
| **TV4 — FDA và tích hợp** | Chạy FDA (`fda.py`); kiểm tra tên file, kích thước, nhãn; hỗ trợ Lead 2 chạy batch | Hỗ trợ cải tiến (hoặc CycleGAN/CUT & đo FID/KID nếu chọn) và so sánh bật/tắt; chạy lại pipeline để giảm phụ thuộc Lead 1 | Baseline FDA, kiểm tra tích hợp và nhật ký lỗi |
| **TV5 — Demo và kiểm định (CVAT)** | Tạo lưới so sánh (`visualize_comparison.py`) và màn hình đọc kết quả lưu sẵn; dựng project CVAT từ `configs/cvat_labels.json`; ghi lỗi quan sát | Kiểm định thủ công trên CVAT; phân tích lỗi hallucination; báo cáo, slide, video và diễn tập | Demo, bảng kiểm nhãn CVAT và tài liệu trình bày |

TV4 phối hợp Lead 1 để chạy lại đánh giá; TV5 phụ trách hướng dẫn demo. Tích hợp mỗi ngày trên cùng bộ mẫu, không chờ mỗi người hoàn thành toàn bộ phần việc mới ghép code.

## 6. Lịch thực hiện 21 ngày

| Thời gian | Trọng tâm | Kết quả phải kiểm tra |
| --- | --- | --- |
| **Ngày 1** | Chốt các quyết định ở mục 3; tích hợp 2 ảnh | GT vẽ đúng; img2img và pre-labeler chạy trên mẫu; liệt kê thiếu sót về lớp/mask |
| **Ngày 2** | Nối dữ liệu → chuyển ảnh → prediction → đánh giá | Có điểm đánh giá trên mẫu kiểm tra; tên file, lớp và tọa độ khớp nhau |
| **Ngày 3–4** | Demo nhỏ trên 20 ảnh | Xem ảnh gốc, ảnh stylized, GT và prediction; kết quả lưu sẵn; người thứ hai chạy lại được |
| **Ngày 5–7** | Hoàn thiện bản A | Sửa lỗi mapping 10 lớp (và mask nếu cần); khóa checkpoint, cấu hình, manifest; kiểm tra checklist mục 8 |
| **Ngày 8** | Quyết định có làm nâng cao không | Chỉ chọn một cải tiến nếu A đã đạt; ghi vấn đề cần giải quyết, chi phí và tiêu chí so sánh |
| **Ngày 9–12** | Cải tiến hoặc tiếp tục hoàn thiện A | Thử trên validation; cùng ảnh và seed tương ứng khi so bật/tắt; giữ pre-labeler cố định |
| **Ngày 13–14** | Chọn cấu hình bằng validation, đóng phát triển mô hình | Lưu checkpoint/cấu hình; dừng fine-tune nếu chưa ổn; giữ bản pretrained dự phòng |
| **Ngày 15–17** | Đánh giá cuối | Chạy test đã khóa; tổng hợp lỗi, thất bại, chi phí và giới hạn; không chọn cấu hình theo test |
| **Ngày 18–19** | Đóng gói | Báo cáo, slide, hướng dẫn, video; đóng băng tính năng cuối ngày 19 |
| **Ngày 20–21** | Diễn tập và bàn giao | Chạy lại bản đóng gói; kiểm tra kết quả lưu sẵn và phương án khi mất mạng/GPU |

Mốc ngày 3–4 là mục tiêu demo nhỏ, phụ thuộc dữ liệu và GPU. Nếu ngày 2 chưa có nhãn hợp lệ hoặc mapping phù hợp, ưu tiên xử lý điểm chặn, cập nhật mốc và giảm phần nâng cao.

## 7. Quyết định phần nâng cao

Hai lựa chọn dưới đây là đề xuất, chưa phải kết quả đã được chứng minh.

| Lựa chọn | Khi nên làm | Cách kiểm tra |
| --- | --- | --- |
| **Bảo vệ vật thể nhỏ bằng blending (`instance_protect.py`)** | Quan sát thấy vật thể nhỏ bị hỏng; muốn tận dụng module sẵn có | So img2img tắt/bật bảo vệ trên cùng ảnh, seed và pre-labeler; kiểm tra AP vật thể nhỏ và lỗi biến dạng |
| **Fine-tune nhẹ mô hình chuyển phong cách** | Pretrained đổi phong cách chưa phù hợp; có dữ liệu train riêng, GPU và ước lượng thời gian | So pretrained/fine-tuned bằng cùng quy trình; chọn checkpoint trên validation |

Ưu tiên lựa chọn giải quyết lỗi đã quan sát và hoàn thành trong ngân sách còn lại. Không mặc định fine-tune tốt hơn. Nếu hết ngày 14 chưa có bản nâng cao chạy ổn, dùng A cho bàn giao và ghi thử nghiệm chưa hoàn tất trong phần giới hạn.

## 8. Checklist nghiệm thu bản bắt buộc

- [ ] Đã đối chiếu yêu cầu đề/rubric và ghi rõ các điểm chưa xác nhận (đặc biệt: BBox vs. Mask).
- [ ] Ảnh và GT đọc đúng; schema 10 lớp `BDD100K` nhất quán, có thống kê lớp hỗ trợ/thiếu.
- [ ] Img2img chạy được; liên kết tên file, kích thước và tọa độ đúng.
- [ ] Một checkpoint pre-labeler cố định cho trước/sau.
- [ ] Điểm chính là mAP (và `COCOeval segm` nếu đề yêu cầu mask); kiểm tra trường hợp đúng, sai và không có prediction.
- [ ] Demo hiển thị ảnh gốc, stylized, GT, prediction và số liệu thực; phân biệt ảnh trưng bày với tập đánh giá.
- [ ] Có kiểm tra thủ công (CVAT) và nhật ký lỗi vật thể; không loại trường hợp khó để tăng điểm.
- [ ] Có lệnh chạy lại, phiên bản môi trường, manifest, seed và kết quả lưu sẵn; người thứ hai đã chạy lại.
- [ ] Bản ổn định được gắn tag `demo-v1` sau kiểm tra; nâng cao làm trên nhánh riêng.

## 9. Khoảng thiếu hiện tại trong repo

Trạng thái dưới đây là quan sát từ mã nguồn khi lập kế hoạch, chưa phải danh sách chức năng đã hoàn thành.

| Thành phần | Hiện có | Việc còn phải làm |
| --- | --- | --- |
| `src/data/` | Converter box và mapping 10 lớp `BDD100K` | Bổ sung split theo scene, kiểm tra mapping trên dữ liệu thực tế (và bổ sung mask nếu rubric yêu cầu) |
| `src/prelabeling/` | Runner YOLO xuất box; mapping COCO mặc định thiếu `rider` riêng & `traffic sign` tổng quát | Chốt checkpoint BDD100K (`--bdd10-weights`) hoặc bảng ánh xạ rõ ràng (và xuất mask nếu cần) |
| `src/evaluation/` | AP box tự viết, retention; `consistency_gate.py` so khớp box | Thống nhất mẫu số và ngưỡng; tích hợp `COCOeval segm` nếu đề yêu cầu mask |
| `diffusion_controlnet.py` | SD1.5 + ControlNet Canny, có blending `instance_protect.py` | Khóa cấu hình, điều khiển seed, đo tài nguyên và kiểm tra hình học |
| `configs/experiment.yaml` | Một số tham số chưa được mọi runner tự đọc | Đồng bộ với lệnh chạy; không coi YAML là cấu hình đã được mọi runner đọc |
| `src/qa/` | Trực quan hóa box 3 cột | Thêm phân biệt TP/FP/FN (overlay mask nếu cần) và demo đọc kết quả |
| `cyclegan_runner.py`, `consistency_gate.py` | Chuẩn bị dữ liệu CycleGAN; so IoU box | Chưa có train/inference CycleGAN hay SAM mask gate; chưa thuộc phạm vi bắt buộc |

Kế hoạch này là nguồn điều phối cho 3 tuần. [Báo cáo nghiên cứu](01_research_report.md) cung cấp hướng tham khảo, không phải toàn bộ việc bắt buộc. Quy tắc bàn giao nằm trong [quy trình Git](03_git_workflow_5_members.md).
