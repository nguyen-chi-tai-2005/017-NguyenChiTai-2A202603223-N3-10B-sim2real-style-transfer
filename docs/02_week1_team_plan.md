# Kế hoạch Phân công Công việc Tuần 1 (Đã Cập nhật theo Starter Repo & Chuẩn BDD100K)

**Thời lượng tổng dự án:** 2 Tuần | **Quy mô nhóm:** 5 Thành viên (2 Lead + 3 Thành viên)  
**Chuẩn dữ liệu & nhãn:** `Virtual KITTI 2 / SHIFT` (Sim) $\rightarrow$ `BDD100K` (Real — 10 lớp 2D Object Detection gốc).

> [!IMPORTANT]
> **Nguyên tắc phân công sau khi đã có Starter Repo:**
> * Các khung code cơ bản (`taxonomy.py`, `fda.py`, `evaluate_prelabel.py`, `visualize_comparison.py`) **đã có sẵn trong repo** — các thành viên **không viết lại từ đầu** mà sử dụng ngay để đẩy nhanh tiến độ thêm ~2 ngày.
> * **2 Người dẫn đầu (Lead 1 & Lead 2 — ~60% khối lượng):** Chịu trách nhiệm toàn bộ phần nặng nhất về thực nghiệm, huấn luyện/tinh chỉnh mô hình trên GPU, nâng cấp chất lượng Pre-labeler 10 lớp `BDD100K` và tích hợp bảng kết quả chuẩn của nhóm.
> * **3 Thành viên (TV3, TV4, TV5 — ~40% khối lượng):** Phụ trách 3 luồng độc lập gồm Dữ liệu thật, Huấn luyện `CycleGAN/CUT` + đo `FID`, và Kiểm định thực tế trên `CVAT` + Báo cáo.

---

## 1. Sơ đồ Phối hợp & Bàn giao Tuần 1

```mermaid
flowchart LR
    TV3["TV3: Tải & Đóng gói Subset (VKITTI2/SHIFT + BDD100K 100k)"] -->|"Ngày 1: Gói mồi 50 ảnh / Ngày 2: Subset 3k-5k ảnh"| L1["Lead 1: Tinh chỉnh Pre-labeler BDD10 & Chấm ΔmAP / Retention"]
    TV3 -->|"Ngày 2: Tập Unpaired Sim & BDD100K"| TV4["TV4: Chạy FDA + Train CycleGAN/CUT & Tính FID"]
    TV3 -->|"Ngày 2: Ảnh Sim + Depth Map"| L2["Lead 2: Train LoRA BDD100K + ControlNet / CycleGAN-Turbo"]

    L1 -->|"Ngày 3: Chốt số liệu Baseline"| Gate["Ngày 6-7: Chấm điểm Đồng bộ (Baseline vs. FDA vs. CycleGAN vs. Diffusion)"]
    TV4 -->|"Ngày 3: Ảnh FDA / Ngày 5-6: Ảnh CycleGAN & CUT"| Gate
    L2 -->|"Ngày 5-6: Ảnh Diffusion ControlNet + Bảo vệ vật thể nhỏ"| Gate

    Gate --> TV5["TV5: Audit nhãn trên CVAT, Phân tích Lỗi Hallucination & Khung Báo cáo"]
```

---

## 2. Chi tiết Nhiệm vụ Từng Thành viên (Tuần 1: Ngày 1 $\rightarrow$ Ngày 7)

### 👑 Lead 1 — Trưởng nhóm Kỹ thuật & Phụ trách Pre-labeling / Đánh giá (~30% khối lượng)
* **Đã có sẵn trong Repo:** `src/evaluation/evaluate_prelabel.py`, `src/evaluation/consistency_gate.py`, `src/prelabeling/run_prelabeler.py`.
* **Nhiệm vụ thực tế phải làm trong Tuần 1:**
  1. **Ngày 1 (Kick-off & Môi trường):** Quản lý nhánh `main` trên GitHub, lập bảng Google Sheets theo dõi thực nghiệm chung; kiểm thử luồng chạy `run_prelabeler.py` $\rightarrow$ `evaluate_prelabel.py` ngay trên gói mồi 50 ảnh của TV3.
  2. **Ngày 2–3 (Chuẩn hóa Bộ Pre-labeler 10 lớp BDD100K & Chốt Baseline):**
     * Bộ YOLO mặc định trên COCO 80 lớp thiếu lớp `rider` riêng và chỉ có `stop sign` thay vì toàn bộ `traffic sign`. **Lead 1** cần fine-tune nhanh một bản `YOLOv8m` / `RT-DETR` trên tập train `BDD100K` (hoặc dùng checkpoint pretrained BDD100K) với cờ `--bdd10-weights` để bộ Pre-labeler bắt đủ cả 10 lớp chuẩn của `BDD100K`.
     * Chạy và khóa cứng toàn bộ con số **Baseline (trước Style Transfer)** vào cuối Ngày 3 ($\text{mAP}_{50}$, $\text{mAP}_{50:95}$, $\text{AP}_S$, $R_{\text{retain}}$).
  3. **Ngày 4–7 (Vận hành Cổng Lọc Ảo giác & Tổng hợp Pilot 1):**
     * Chạy thực nghiệm `consistency_gate.py` trên các bộ ảnh do TV4 và Lead 2 sinh ra để đo **Tỉ lệ Bảo toàn Nhãn Gốc (*Label Preservation Rate*)** khi dịch ảnh.
     * Chấm điểm đồng bộ tất cả phương pháp (`FDA`, `CycleGAN`, `CUT`, `ControlNet / CycleGAN-Turbo`) để xuất bảng tổng hợp $\Delta\text{mAP}$ và *Retention Rate* cuối Tuần 1.

---

### 👑 Lead 2 — Trưởng nhóm Mô hình Sinh & Style Transfer Nâng cao (~30% khối lượng)
* **Đã có sẵn trong Repo:** Khung cơ bản `src/style_transfer/diffusion_controlnet.py` (Canny ControlNet) và hàm trộn hộp nhỏ `src/style_transfer/instance_protect.py`.
* **Nhiệm vụ thực tế phải làm trong Tuần 1:**
  1. **Ngày 1–2 (Dựng GPU & Nâng cấp Đa điều kiện Hình học):**
     * Dựng môi trường GPU (`diffusers`, `peft`, `accelerate`) và chạy thử 10 ảnh demo từ gói mồi để đo tốc độ/VRAM.
     * Mở rộng `diffusion_controlnet.py` để nạp trực tiếp **Depth Map gốc** có sẵn từ `Virtual KITTI 2 / SHIFT` (`lllyasviel/sd-controlnet-depth` kết hợp Canny) thay vì chỉ dùng biên Canny đơn lẻ, đồng thời tích hợp thử nghiệm **CycleGAN-Turbo (`img2img-turbo`)** (sinh ảnh 1 bước cực nhanh).
  2. **Ngày 3–5 (Huấn luyện Phong cách `BDD100K` & Khảo sát Ngưỡng Nhiễu):**
     * Huấn luyện **LoRA trên tập ảnh thật `BDD100K`** (hoặc fine-tune `CycleGAN-Turbo` unpaired Sim $\leftrightarrow$ BDD100K) để mô hình học đúng chất liệu nhựa đường, màu bầu trời và nhiễu camera thực tế của BDD100K thay vì sinh ảnh nghệ thuật chung chung.
     * Khảo sát thực nghiệm đường cong *denoising strength* $t_0 \in \{0.25, 0.40, 0.55, 0.70\}$ trên tập validation 200 ảnh để tìm điểm cân bằng tối ưu giữa độ chân thực và độ giữ nhãn.
  3. **Ngày 5–7 (Tối ưu Bảo vệ Thực thể Nhỏ & Xuất tập Pilot):**
     * Tinh chỉnh tham số của `instance_protect.py` (hoặc dùng trực tiếp mask của simulator nếu có) để bảo vệ tuyệt đối nhóm vật thể dễ hỏng nhãn (`traffic sign`, `traffic light`, `pedestrian`, `rider`, `bicycle` ở xa).
     * Sinh trọn bộ 2.000–3.000 ảnh Sim-to-Real bàn giao cho Lead 1 chấm điểm vào Ngày 6.

---

### 🛠️ Thành viên 3 — Kỹ sư Dữ liệu & Tiền xử lý (`VKITTI2/SHIFT` + `BDD100K`) (~15% khối lượng)
* **Đã có sẵn trong Repo:** `configs/taxonomy_bdd100k.yaml`, `src/data/taxonomy.py`, `src/data/prepare_datasets.py`, `src/data/vkitti2_converter.py`.
* **Nhiệm vụ thực tế phải làm trong Tuần 1:**
  1. **Ngày 1 (Ưu tiên số 1 — Mở đường dữ liệu):**
     * Tải gói **`bdd100k_images_100k.zip`** (~6.5 GB) + **`bdd100k_labels.zip`** và bộ mô phỏng (**`Virtual KITTI 2`** ~13 GB hoặc gói `discrete/front` của **`SHIFT`**).
     * Trong 2–3 giờ đầu, trích ngay **gói mồi 50 ảnh Sim + 50 ảnh BDD100K** chạy qua script chuyển đổi và đẩy lên Drive chung cho cả nhóm test thông code.
  2. **Ngày 2–3 (Đóng gói Subset Chuẩn & Depth Map):**
     * Lọc và đóng gói subset chính thức cho Tuần 1: **3.000–5.000 ảnh Sim** (kèm Depth map tương ứng cho Lead 2) + **5.000–8.000 ảnh `BDD100K`** lấy mẫu phân tầng đều theo điều kiện thời tiết/ánh sáng (`clear`, `overcast`, `rainy`, `dawn/dusk`).
     * Chạy kiểm tra chất lượng file COCO JSON đầu ra (vẽ thử 20 ảnh kiểm tra box 10 lớp không bị lệch tọa độ) và khóa file danh sách ID ảnh đánh giá.
  3. **Ngày 4–7 (Phân tích Phân bố Dữ liệu & Hỗ trợ Xuất CVAT):**
     * Lập bảng thống kê & biểu đồ EDA so sánh phân bố 10 lớp và kích thước vật thể (Small/Medium/Large) giữa Sim và `BDD100K` đưa vào chương Thực nghiệm của báo cáo.
     * Hỗ trợ chuyển đổi gói dự đoán pre-label sang định dạng nạp vào CVAT cho TV5.

---

### ⚙️ Thành viên 4 — Phụ trách Baseline Style Transfer Cổ điển (`FDA` & `CycleGAN`/`CUT`) (~15% khối lượng)
* **Đã có sẵn trong Repo:** `src/style_transfer/fda.py` và `src/style_transfer/cyclegan_runner.py`.
* **Nhiệm vụ thực tế phải làm trong Tuần 1:**
  1. **Ngày 1–2 (Tối ưu & Xuất kết quả thật cho `FDA`):**
     * Chạy khảo sát tham số $\beta \in \{0.005, 0.01, 0.02, 0.05\}$ trên `fda.py` (kết hợp ghép cặp ảnh cùng điều kiện sáng giữa Sim và `BDD100K` để tránh hiện tượng ảnh ban ngày ghép phổ tần số với ảnh ban đêm gây lóa/tối).
     * Xuất xong toàn bộ tập ảnh `Sim-FDA` bàn giao cho Lead 1 ngay cuối Ngày 2 – đầu Ngày 3.
  2. **Ngày 3–6 (Huấn luyện `CycleGAN` và `CUT` trên GPU):**
     * Tích hợp repo `pytorch-CycleGAN-and-pix2pix` và `CUT`, dùng `cyclegan_runner.py` dựng tập `trainA` (Sim) / `trainB` (BDD100K) và trực tiếp huấn luyện trên GPU (theo dõi loss, xử lý hiện tượng sai màu đèn giao thông hoặc vân nhiễu).
     * Chạy inference xuất trọn bộ ảnh `Sim-CycleGAN` (và `Sim-CUT` nếu kịp GPU) giữ nguyên kích thước & tên file gốc.
  3. **Ngày 6–7 (Đo Khoảng cách Miền bằng `FID / KID`):**
     * Viết script sử dụng `clean-fid` tính điểm **FID** và **KID** so sánh độ gần với `BDD100K` của: *Ảnh Sim gốc* vs. *FDA* vs. *CycleGAN* vs. *CUT* vs. *Diffusion của Lead 2*.

---

### 📊 Thành viên 5 — Kiểm định Chất lượng Pre-label (`CVAT`), Phân tích Lỗi & Báo cáo (~10–15% khối lượng)
* **Đã có sẵn trong Repo:** `configs/cvat_labels.json` (10 lớp BDD100K), `docs/01_research_report.md`, `src/qa/visualize_comparison.py`.
* **Nhiệm vụ thực tế phải làm trong Tuần 1:**
  1. **Ngày 1–2 (Dựng CVAT & Viết Phần Lý thuyết Báo cáo):**
     * Khởi tạo Project trên **CVAT** nạp sẵn 10 lớp `BDD100K` từ `configs/cvat_labels.json`.
     * Tạo file Báo cáo cuối kỳ của nhóm (Overleaf LaTeX / Google Docs), biên tập hoàn chỉnh Chương 1 (*Đặt vấn đề Sim2Real*) và Chương 2 (*Tổng quan CycleGAN, CUT, Diffusion ControlNet & Tập dữ liệu VKITTI2/SHIFT/BDD100K*).
  2. **Ngày 3–5 (Trực quan hóa & Thử nghiệm Kiểm định Đợt 1 với `FDA`):**
     * Chạy `visualize_comparison.py` trên kết quả Baseline và FDA đầu tiên; nâng cấp script để tô màu phân biệt rõ Box đúng (TP), Box dư (FP) và Vật thể bị bỏ sót (FN).
  3. **Ngày 6–7 (Thực nghiệm Human-in-the-loop trên CVAT & Phân loại Lỗi):**
     * Nạp ngẫu nhiên **50 ảnh Sim gốc + pre-label** và **50 ảnh sau Style Transfer + pre-label** lên CVAT, trực tiếp duyệt/chỉnh sửa để đo con số thực chứng: (1) % box giữ nguyên dùng ngay, (2) % box phải kéo lại biên, (3) % box ảo giác phải xóa, và (4) thời gian gán nhãn tiết kiệm được.
     * Tổng hợp bộ ảnh minh họa các ca thành công và thất bại điển hình (ví dụ: CycleGAN làm nhòe biển báo vs. ControlNet giữ nét biển báo) phục vụ họp chốt hướng tối ưu Tuần 2.

---

## 3. Lịch trình Cột mốc Bàn giao Đã Điều chỉnh (Tuần 1)

| Thời điểm | Cột mốc Bàn giao Bắt buộc (Deliverables) | Phụ trách chính |
| :--- | :--- | :--- |
| **Cuối Ngày 1** | Xong GitHub + Drive chung; có gói mồi 50 ảnh; Lead 1, Lead 2, TV4 chạy thông code trên ảnh thật. | Cả nhóm (TV3 mở đường) |
| **Cuối Ngày 2** | Bàn giao trọn bộ Subset chuẩn hóa (`Sim` + `BDD100K` 10 lớp + Depth) & Xong bộ ảnh **FDA**. | TV3, TV4 |
| **Cuối Ngày 3** | Fine-tune/chốt xong bộ Pre-labeler 10 lớp BDD100K + **Khóa bảng điểm Baseline** ($\text{mAP}_{\text{before}}, R_{\text{retain, before}}$). | **Lead 1**, TV5 (xong Chương 1–2 báo cáo) |
| **Cuối Ngày 5** | Huấn luyện xong **CycleGAN/CUT** và **LoRA BDD100K + ControlNet/Turbo**; khảo sát xong ngưỡng $t_0$. | **Lead 2**, TV4 |
| **Cuối Ngày 6** | Xuất đủ bộ ảnh Pilot của tất cả mô hình + tính xong bảng điểm **FID / KID**. | **Lead 2**, TV4 |
| **Cuối Ngày 7** | **Tổng kết Tuần 1:** Có bảng so sánh đầy đủ $\Delta\text{mAP}$, $R_{\text{retain}}$, *Label Preservation Rate* và kết quả kiểm thử thực tế trên **CVAT** $\rightarrow$ Chốt phương án tốt nhất chạy mở rộng ở Tuần 2. | **Lead 1**, **Lead 2**, TV5 |
