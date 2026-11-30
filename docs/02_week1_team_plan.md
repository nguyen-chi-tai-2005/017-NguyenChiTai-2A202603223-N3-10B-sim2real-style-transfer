# Kế hoạch Phân công Công việc Tuần 1 (Dự án 2 Tuần — Nhóm 5 Người)

**Mục tiêu chiến lược của Tuần 1 (Ngày 1 $\rightarrow$ Ngày 7):**  
Với tổng thời gian chỉ có **2 tuần**, Tuần 1 bắt buộc phải khóa xong **100% Dữ liệu + Pipeline Chấm điểm Tự động + Kết quả Baseline + Kết quả Pilot đợt 1 (CycleGAN & bản thử nghiệm `img2img`)**. Tuần 2 sẽ dành trọn cho tối ưu mô hình nâng cao (bảo vệ vật thể nhỏ, lọc ảo giác nhãn), chạy thực nghiệm diện rộng và viết báo cáo/slide bảo vệ.

> [!IMPORTANT]
> **Tỷ trọng phân bổ khối lượng công việc Tuần 1:**
> * **2 Người dẫn đầu (Lead 1 & Lead 2):** Đảm nhận **~60% tổng khối lượng** và toàn bộ các nút thắt kỹ thuật khó nhất (Kiến trúc đánh giá Pre-label, tích hợp hệ thống, và mô hình Diffusion/ControlNet/`CycleGAN-Turbo`).
> * **3 Thành viên (TV3, TV4, TV5):** Đảm nhận **~40% khối lượng**, được chia thành các gói việc độc lập, đầu vào/đầu ra rõ ràng để chạy song song không bị chờ đợi lẫn nhau.

---

## 1. Sơ đồ Phối hợp & Luồng Bàn giao trong Tuần 1

```mermaid
flowchart LR
    TV3["TV3: Data Pipeline (VKITTI2/SHIFT + BDD100K)"] -->|"Ngày 2-3: Bộ dữ liệu chuẩn COCO/YOLO"| L1["Lead 1: Kiến trúc Pre-label & Script Chấm mAP / Retention"]
    TV3 -->|"Ngày 3: Tập Unpaired Sim & Real"| TV4["TV4: Classical Style Transfer (FDA + CycleGAN/CUT)"]
    TV3 -->|"Ngày 3: Ảnh Sim + Depth/Seg Mask"| L2["Lead 2: Advanced img2img (CycleGAN-Turbo / ControlNet)"]

    L1 -->|"Ngày 4: Chốt số liệu Baseline"| Gate["Ngày 6-7: Chấm điểm Đồng bộ (Baseline vs. Pilot 1)"]
    TV4 -->|"Ngày 5-6: Ảnh Stylized (FDA, CycleGAN)"| Gate
    L2 -->|"Ngày 6: Ảnh Stylized (Diffusion img2img v1)"| Gate

    Gate --> TV5["TV5: Kiểm định CVAT, Phân tích Lỗi Hallucination & Khung Báo cáo"]
```

---

## 2. Chi tiết Phân công theo Vai trò (Tuần 1)

### 👑 Lead 1 — Trưởng nhóm Kỹ thuật & Phụ trách Pipeline Pre-labeling / Đánh giá (~30% khối lượng)
*Đóng vai trò "nhạc trưởng" dự án và nắm giữ thước đo chuẩn để mọi mô hình Style Transfer đều được chấm trên cùng một hệ quy chiếu.*

* **Quản trị & Thiết kế thực nghiệm (Ngày 1–2):**
  * Chốt phạm vi dữ liệu với TV3 (khuyến nghị: subset **3.000–5.000 ảnh SHIFT hoặc VKITTI2** + **5.000 ảnh BDD100K** để vừa sức GPU trong 2 tuần) và bảng ánh xạ lớp thống nhất (theo quy ước tại [labeling_guideline.md](file:///Users/tcnvp/Documents/AI%20Th%E1%BB%B1c%20Chi%E1%BA%BFn%20VinUni/Hackathon/labeling_guideline.md)).
  * Quản lý Git repository, cấu hình môi trường chuẩn (`requirements.txt`, cấu trúc thư mục đầu vào/đầu ra cho ảnh sau dịch).
* **Xây dựng Core Pre-labeling Pipeline (Ngày 2–4):**
  * Dựng pipeline sinh nhãn tự động (ví dụ `YOLOv8/v11-seg` hoặc `GroundingDINO` kết hợp trọng số [sam3.pt](file:///Users/tcnvp/Documents/AI%20Th%E1%BB%B1c%20Chi%E1%BA%BFn%20VinUni/Hackathon/sam3.pt) sẵn có).
  * Viết script chấm điểm tự động duy nhất `evaluate_prelabel.py` xuất ra đồng thời:
    1. $\text{mAP}_{50}$, $\text{mAP}_{50:95}$ (tổng thể và tách theo kích thước vật thể $\text{AP}_S, \text{AP}_M, \text{AP}_L$).
    2. **Tỉ lệ nhãn Pre-label được giữ lại ($R_{\text{retain}}$)** ở ngưỡng $\text{IoU} \ge 0.5$ và $\ge 0.75$.
* **Chạy Baseline & Tích hợp Pilot 1 (Ngày 4–7):**
  * Chạy xong toàn bộ con số **Baseline (trước Style Transfer)** vào cuối Ngày 4.
  * Xây dựng mô-đun **SAM-IoU Label Gate** (dùng box gốc + SAM kiểm tra xem vật thể sau Style Transfer có bị biến dạng/biến mất không).
  * Nhận ảnh đã dịch từ Lead 2 và TV4 vào Ngày 6 để chạy bảng so sánh $\Delta\text{mAP}$ đầu tiên của toàn nhóm vào Ngày 7.

---

### 👑 Lead 2 — Trưởng nhóm Mô hình Sinh & Style Transfer Nâng cao (~30% khối lượng)
*Chịu trách nhiệm phần nặng nhất về GPU, giải quyết bài toán cốt lõi: làm ảnh giống thật nhất nhưng không làm hỏng nhãn vật thể nhỏ.*

* **Nghiên cứu & Dựng Hạ tầng Generative I2I (Ngày 1–3):**
  * Thiết lập môi trường GPU cho nhánh mô hình hiện đại: **CycleGAN-Turbo** (dịch ảnh 1 bước tốc độ cao) hoặc **Stable Diffusion `img2img` + ControlNet (Depth + Segmentation)**.
  * Viết pipeline trích xuất điều kiện hình học (Depth map, Instance/Semantic mask, Canny edge) từ VKITTI2/SHIFT để khóa cứng biên vật thể trong quá trình sinh ảnh.
* **Huấn luyện / Tinh chỉnh Phong cách BDD100K (Ngày 3–5):**
  * Huấn luyện LoRA phong cách BDD100K (hoặc fine-tune `CycleGAN-Turbo` unpaired trên cặp Sim $\leftrightarrow$ BDD100K).
  * Khảo sát thực nghiệm tham số *denoising strength* $t_0 \in \{0.3, 0.45, 0.6\}$ trên một tập validation nhỏ (200 ảnh) để quan sát ngưỡng bắt đầu xảy ra hiện tượng xóa biển báo/đèn giao thông.
* **Thử nghiệm Cải tiến Bảo vệ Thực thể & Xuất ảnh Pilot (Ngày 5–7):**
  * Cài đặt thử nghiệm bản v1 của cơ chế **Mask-Guided / Instance-Protected Blending** (chuyển đổi mạnh vùng nền đường/trời/nhà, giữ cấu trúc chặt cho vật thể nhỏ $< 32\times32$ px).
  * Xuất bộ ảnh Sim-to-Real chất lượng cao đợt 1 (tối thiểu 1.000–2.000 ảnh) bàn giao cho Lead 1 chấm $\Delta\text{mAP}$ vào cuối Ngày 6.

---

### 🛠️ Thành viên 3 — Kỹ sư Dữ liệu & Tiền xử lý (Data Pipeline) (~15% khối lượng)
*Mắt xích mở đường trong 3 ngày đầu tiên để cả nhóm có dữ liệu sạch chạy mô hình.*

* **Ngày 1–3 (Trọng tâm cao nhất):**
  * Tải và trích xuất subset chuẩn của **Virtual KITTI 2 / SHIFT** (ảnh RGB + 2D bbox/instance mask + depth) và **BDD100K** (chọn lọc ảnh rõ nét, phân loại sẵn theo tag thời tiết: `clear`, `overcast`, `rainy`, `dawn/dusk`).
  * Viết script ánh xạ tên lớp và ID về đúng một chuẩn thống nhất; loại bỏ các box quá nhỏ dưới ngưỡng quy định ($< 1.25\%$ cạnh dài ảnh).
  * Chia tập `train_style` / `eval_prelabel` cố định (kèm file danh sách ID ảnh) để đảm bảo mọi thành viên test trên đúng một tập ảnh.
* **Ngày 4–7:**
  * Thống kê EDA ngắn gọn cho báo cáo (số lượng instance theo lớp, tỷ lệ vật thể nhỏ/vừa/lớn giữa Sim và BDD100K).
  * Viết script đóng gói nhãn đầu ra sang định dạng **CVAT XML / COCO** để hỗ trợ TV5 kiểm thử quy trình gán nhãn thực tế.

---

### ⚙️ Thành viên 4 — Phụ trách Baseline Style Transfer Cổ điển (`FDA` & `CycleGAN`/`CUT`) (~15% khối lượng)
*Đảm bảo nhóm chắc chắn có kết quả đúng yêu cầu đề bài ("CycleGAN hoặc img2img") ngay cả khi các mô hình lớn gặp sự cố GPU.*

* **Ngày 1–3:**
  * Cài đặt ngay phương pháp **FDA (Fourier Domain Adaptation)** (chỉ mất ~50 dòng code NumPy/PyTorch, không cần train). Ngay khi TV3 giao dữ liệu vào Ngày 3, xuất bộ ảnh `Sim-FDA` đầu tiên để Lead 1 test thông luồng pipeline chấm điểm.
  * Thiết lập repo chính thức của **CycleGAN** và/hoặc **CUT (Contrastive Unpaired Translation)**.
* **Ngày 4–6:**
  * Huấn luyện mô hình **CycleGAN** (và **CUT** nếu kịp GPU) trên tập ảnh Sim $\leftrightarrow$ BDD100K ở độ phân giải phù hợp ($512\times512$ hoặc crop theo tỷ lệ khung hình lái xe).
  * Xuất bộ ảnh đã chuyển đổi phong cách từ CycleGAN và tính chỉ số khoảng cách phân bố ảnh (**FID / KID** trước và sau style transfer).
* **Ngày 7:**
  * Phối hợp với Lead 1 đối chiếu kết quả $\Delta\text{mAP}$ của FDA và CycleGAN, ghi nhận các hiện tượng nhòe biên hoặc sai màu đèn giao thông.

---

### 📊 Thành viên 5 — Kiểm định Chất lượng Pre-label (CVAT QA), Phân tích Lỗi & Báo cáo (~10–15% khối lượng)
*Chịu trách nhiệm góc nhìn thực tiễn của bài toán Pre-labeling (Human-in-the-loop) và tài liệu hóa kết quả liên tục.*

* **Ngày 1–3:**
  * Hoàn thiện phần **Tổng quan nghiên cứu (Related Work)** và **Cơ sở lý thuyết** dựa trên báo cáo tổng hợp đã có; tạo sẵn sườn báo cáo cuối kỳ (LaTeX/Word/Markdown) để có kết quả tới đâu điền ngay tới đó.
  * Dựng môi trường **CVAT** (hoặc công cụ review nhãn tương đương của nhóm) sẵn sàng nhận file pre-label.
* **Ngày 4–5:**
  * Viết script xuất ảnh trực quan hóa dạng lưới 3 cột (*Ảnh gốc + Pre-label* | *Ảnh Style Transfer + Pre-label* | *Ground Truth*) đánh dấu màu riêng cho: Box đúng (TP), Box thừa (FP), Box sót (FN).
* **Ngày 6–7:**
  * Thực hiện **Human-in-the-loop Mini-Audit**: lấy ngẫu nhiên 50–100 ảnh trước và sau Style Transfer nạp vào CVAT, đo thực tế: (1) % nhãn giữ lại dùng ngay không cần sửa, (2) % nhãn chỉ cần kéo nhẹ biên, (3) % nhãn phải xóa bỏ; đồng thời đo thời gian gán nhãn tiết kiệm được.
  * Tổng hợp bảng phân tích lỗi (Error Taxonomy) cuối Tuần 1 để họp nhóm chốt hướng tinh chỉnh cho Tuần 2.

---

## 3. Lịch trình Cột mốc Theo Ngày (Tuần 1: Ngày 1 $\rightarrow$ Ngày 7)

| Thời điểm | Cột mốc Bàn giao Bắt buộc (Deliverables) | Người chịu trách nhiệm chính |
| :--- | :--- | :--- |
| **Cuối Ngày 2** | Chốt kiến trúc thí nghiệm, bảng ánh xạ lớp, cấu trúc Git repo & xong subset dữ liệu thô. | **Lead 1**, TV3 |
| **Cuối Ngày 3** | Bàn giao bộ dữ liệu chuẩn hóa + Chạy xong bản nháp **FDA** đầu tiên để thông luồng code. | TV3, TV4, **Lead 2** (xong môi trường GPU) |
| **Cuối Ngày 4** | Hoàn thành script `evaluate_prelabel.py` + **Chốt toàn bộ chỉ số Baseline** ($\text{mAP}_{\text{before}}, R_{\text{retain, before}}$). | **Lead 1**, TV5 (xong sườn báo cáo & script vẽ ảnh) |
| **Cuối Ngày 6** | Xuất xong bộ ảnh Pilot từ **CycleGAN/CUT** và **Diffusion `img2img` / ControlNet v1**. | **Lead 2**, TV4 |
| **Cuối Ngày 7** | **Review Tuần 1:** Có bảng so sánh đầy đủ *Baseline vs. FDA vs. CycleGAN vs. Diffusion v1* ($\Delta\text{mAP}$, $R_{\text{retain}}$, FID, kiểm thử CVAT) $\rightarrow$ Chốt cấu hình mạnh nhất để mở rộng ở Tuần 2. | **Lead 1**, **Lead 2**, TV5 (tổng hợp lỗi) |

---

## 4. Quy tắc Quản trị Rủi ro trong Tuần 1 (Dành cho 2 Lead)

> [!WARNING]
> **3 bẫy tiến độ phổ biến nhất trong dự án Sim2Real 2 tuần và cách phòng tránh:**
> 1. **Tải toàn bộ tập dữ liệu gốc quá nặng (hàng trăm GB) làm mất 3–4 ngày đầu:** TV3 chỉ tải đúng các gói con cần thiết (ví dụ VKITTI2 ~21k ảnh hoặc gói `discrete/images_front` nhỏ của SHIFT + gói `10k/100k images` của BDD100K) và chốt subset $\le 5.000$ ảnh trong 48 giờ đầu.
> 2. **Huấn luyện CycleGAN/Diffusion trên độ phân giải Full HD gây tràn VRAM hoặc quá lâu:** Thống nhất resize/crop hợp lý trong Tuần 1 (ví dụ chiều dài $640 - 1024$ px giữ nguyên tỷ lệ khung hình) và quy đổi chuẩn hóa tọa độ bounding box/mask tương ứng.
> 3. **Mỗi thành viên tự viết hàm tính mAP/Retention khác nhau dẫn đến lệch số liệu:** Mọi kết quả bắt buộc phải đi qua duy nhất script `evaluate_prelabel.py` do **Lead 1** khóa phiên bản từ Ngày 4.
