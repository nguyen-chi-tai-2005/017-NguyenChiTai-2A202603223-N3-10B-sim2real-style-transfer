# Sim2Real Style Transfer & Pre-label Quality Evaluation

**Chủ đề 10 · Sim2Real:** Thu hẹp khoảng cách miền từ dữ liệu mô phỏng (**Virtual KITTI 2 / SHIFT**) sang dữ liệu thực tế (**BDD100K**) bằng **Style Transfer** (`FDA`, `CycleGAN/CUT`, `ControlNet + Diffusion img2img`) và đánh giá sự cải thiện chất lượng gán nhãn tự động (**Pre-labeling**).

## Kế hoạch hiện hành: 3 tuần, hoàn thành phần bắt buộc trước

Đọc [kế hoạch triển khai và phân công 21 ngày](docs/02_week1_team_plan.md) để biết đầu việc, người phụ trách, tiêu chí bàn giao và các điểm chặn cần giải quyết.

- **Bắt buộc:** một pipeline img2img pretrained → pre-label trước/sau bằng cùng checkpoint → đánh giá theo chuẩn 10 lớp `BDD100K` (2D BBox, và bổ sung mask nếu rubric yêu cầu) → demo có kết quả lưu sẵn. Mục tiêu demo nhỏ ngày 3–4, hoàn thiện bản bắt buộc trong tuần 1; phụ thuộc dữ liệu và GPU.
- **Nâng cao:** sau khi nghiệm thu bản bắt buộc, chọn một cải tiến bảo vệ vật thể nhỏ hoặc fine-tune nhẹ mô hình chuyển phong cách. Tuần 3 dành cho đánh giá cuối và bàn giao.
- **Trạng thái code:** repo là starter kit đã chuẩn hóa về **10 lớp 2D Object Detection của `BDD100K`** (`configs/taxonomy_bdd100k.yaml`). Converter, pre-labeler, đánh giá và trực quan hóa hiện xử lý **2D BBox**. Nếu đề/rubric gốc yêu cầu mask, cần bổ sung mask và COCOeval `segm`. Mapping pre-labeler YOLO mặc định chưa phủ đủ toàn bộ 10 lớp BDD100K (thiếu `rider` riêng và `traffic sign` tổng quát); CycleGAN runner mới chuẩn bị dữ liệu; `consistency_gate.py` so khớp box IoU.

Các phương pháp trong báo cáo nghiên cứu là hướng tham khảo, không phải tất cả đều cần triển khai trong 3 tuần. Kết quả trên ảnh Sim đã chuyển phong cách chưa chứng minh cải thiện trên ảnh thật BDD100K.

---

## 1. Chỉ số Đầu ra Cốt lõi (Baseline $\rightarrow$ Pilot)

1. **Chênh lệch độ chính xác ($\Delta\text{mAP}$):** So sánh $\text{mAP}_{50:95}$ sau trừ trước style transfer, báo thêm $\text{AP}_{50}$ và $\text{AP}$ theo lớp/kích thước ($\text{AP}_{\text{small}}$) trên chuẩn 10 lớp `BDD100K` (2D BBox hiện có trong repo; bổ sung mask `segm` nếu đề/rubric gốc yêu cầu).
2. **Chất lượng pre-label (*Pre-label Retention Rate* — $R_{\text{retain}}$):** Báo precision và recall tại ngưỡng confidence/IoU cố định ($\tau_{\text{conf}} \ge 0.40$, $\text{IoU} \ge 0.50 / 0.75$). Retention tự động hiện có là số prediction khớp GT chia số prediction vượt ngưỡng; đây là chỉ số thay thế, cần đối chiếu thêm bằng kiểm định thủ công trên CVAT.
3. **Bảo toàn vật thể (*Label Preservation Rate*):** Kiểm soát hiện tượng ảo giác (*hallucination*) làm mất/biến dạng vật thể nhỏ sau dịch ảnh qua `consistency_gate.py` kết hợp kiểm tra thủ công; báo riêng, không lọc bỏ GT khó để tăng điểm.

---

## 2. Cấu trúc Thư mục & Phân quyền cho Nhóm 5 Thành viên

```text
sim2real-style-transfer/
├── configs/
│   ├── experiment.yaml              # Tham số thực nghiệm chuẩn (Baseline -> Pilot)
│   ├── taxonomy_bdd100k.yaml        # Chuẩn 10 lớp gốc của BDD100K ánh xạ với SHIFT & VKITTI2
│   └── cvat_labels.json             # Cấu hình 10 lớp BDD100K import trực tiếp vào CVAT
├── docs/
│   ├── 01_research_report.md        # Tổng quan bài báo nghiên cứu & đề xuất cải tiến
│   ├── 02_week1_team_plan.md        # Kế hoạch 3 tuần: bắt buộc trước, nâng cao sau (5 thành viên)
│   └── 03_git_workflow_5_members.md # Quy tắc chia nhánh Git không xung đột code
├── src/
│   ├── data/                        # [TV3] Chuẩn hóa SHIFT / VKITTI2 / BDD100K -> COCO 10 lớp
│   ├── style_transfer/              # [Lead 2 & TV4] img2img chính, FDA phụ; cải tiến & CycleGAN/CUT sau
│   ├── prelabeling/                 # [Lead 1] Sinh nhãn tự động 2D BBox xuất chuẩn COCO JSON
│   ├── evaluation/                  # [Lead 1] Tính ΔmAP, Retention Rate & Consistency Gate (bổ sung mask nếu cần)
│   └── qa/                          # [TV5] Xuất ảnh so sánh 3 cột phục vụ kiểm định CVAT & báo cáo
├── tests/
│   └── test_starter_kit.py          # Smoke test logic cơ bản; chưa kiểm thử pipeline mask
├── data/                            # Dữ liệu raw / processed / stylized (đã chặn bởi .gitignore)
├── weights/                         # Trọng số mô hình .pt / .safetensors (đã chặn bởi .gitignore)
└── outputs/                         # Kết quả JSON metrics, pre-labels và hình ảnh trực quan
```

---

## 3. Hướng dẫn Chạy Nhanh (Quickstart)

Các lệnh dưới đây chạy các thành phần starter kit hiện có, chủ yếu cho box; chưa phải lệnh nghiệm thu pipeline mask. Runner ControlNet hiện dùng SD1.5 + Canny, có blending. `experiment.yaml` chưa được mọi runner đọc; kiểm tra tham số dòng lệnh thực tế trước khi chạy.

Trên Windows PowerShell, nếu đã có `uv`, có thể tạo môi trường và chạy kiểm tra cơ bản như sau (chưa xác nhận cài đặt/chạy thành công trên máy hiện tại):

```powershell
uv venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
```

Các bước dưới dùng cú pháp Bash; trong PowerShell, gọi `.\.venv\Scripts\python.exe` và viết lệnh một dòng hoặc dùng dấu backtick để xuống dòng.

### Bước 1: Cài đặt môi trường
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Chuẩn hóa dữ liệu về 10 lớp `BDD100K` (TV3)
```bash
# Chuyển đổi SHIFT hoặc BDD100K
python -m src.data.prepare_datasets \
  --input data/raw/shift/det_2d.json \
  --output data/processed/shift_val_bdd10.json \
  --dataset shift --max-images 3000

# Hoặc chuyển đổi Virtual KITTI 2
python -m src.data.vkitti2_converter \
  --rgb-dir data/raw/vkitti2/Scene01/clone/frames/rgb/Camera_0 \
  --bbox-txt data/raw/vkitti2/Scene01/clone/bbox.txt \
  --info-txt data/raw/vkitti2/Scene01/clone/info.txt \
  --output data/processed/vkitti2_scene01_bdd10.json
```

### Bước 3: Chạy Style Transfer từ Sim sang BDD100K (TV4 & Lead 2)
```bash
# [TV4] Fast Baseline không cần GPU: Fourier Domain Adaptation (FDA)
python -m src.style_transfer.fda \
  --sim-dir data/raw/shift/images \
  --real-dir data/raw/bdd100k/images \
  --out-dir data/stylized/fda_beta001/images \
  --beta 0.01

# [Lead 2] Structure-Guided Diffusion img2img + ControlNet + Bảo vệ vật thể nhỏ
python -m src.style_transfer.diffusion_controlnet \
  --sim-dir data/raw/shift/images \
  --out-dir data/stylized/controlnet_s040/images \
  --coco-gt data/processed/shift_val_bdd10.json \
  --strength 0.40
```

### Bước 4: Sinh Pre-label & Chấm điểm $\Delta\text{mAP}$ + Retention Rate (Lead 1)
```bash
# Sinh pre-label trước và sau Style Transfer
python -m src.prelabeling.run_prelabeler \
  --image-dir data/raw/shift/images \
  --coco-gt data/processed/shift_val_bdd10.json \
  --out-pred outputs/prelabels/pred_before.json

python -m src.prelabeling.run_prelabeler \
  --image-dir data/stylized/controlnet_s040/images \
  --coco-gt data/processed/shift_val_bdd10.json \
  --out-pred outputs/prelabels/pred_after_controlnet.json

# Xuất bảng so sánh ΔmAP & Pre-label Retention Rate chuẩn của nhóm
python -m src.evaluation.evaluate_prelabel \
  --gt data/processed/shift_val_bdd10.json \
  --pred-before outputs/prelabels/pred_before.json \
  --pred-after outputs/prelabels/pred_after_controlnet.json \
  --method-name "ControlNet img2img (t0=0.40)" \
  --out-json outputs/metrics/controlnet_s040.json
```

### Bước 5: Xuất lưới ảnh đối chiếu 3 cột cho CVAT & Báo cáo (TV5)
```bash
python -m src.qa.visualize_comparison \
  --sim-dir data/raw/shift/images \
  --stylized-dir data/stylized/controlnet_s040/images \
  --gt data/processed/shift_val_bdd10.json \
  --pred-before outputs/prelabels/pred_before.json \
  --pred-after outputs/prelabels/pred_after_controlnet.json \
  --out-dir outputs/visualizations/controlnet_s040
```

---

## 4. Kiểm thử Tự động (Smoke Test)
```bash
pytest -v
```
