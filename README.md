# Sim2Real Style Transfer & Pre-label Quality Evaluation

**Chủ đề 10 · Sim2Real:** Thu hẹp khoảng cách miền từ dữ liệu mô phỏng (**Virtual KITTI 2 / SHIFT**) sang dữ liệu thực tế (**BDD100K**) bằng **Style Transfer** (`FDA`, `CycleGAN/CUT`, `ControlNet + Diffusion img2img`) và đánh giá sự cải thiện chất lượng gán nhãn tự động (**Pre-labeling**).

---

## 1. Chỉ số Đầu ra Cốt lõi (Baseline $\rightarrow$ Pilot)

1. **Chênh lệch độ chính xác ($\Delta\text{mAP}$):** So sánh $\text{mAP}_{50}$, $\text{mAP}_{50:95}$ và $\text{AP}_{\text{small}}$ trước và sau khi chuyển đổi phong cách ảnh mô phỏng (trên hệ 10 lớp Object Detection chuẩn của `BDD100K`).
2. **Tỉ lệ nhãn Pre-label được giữ lại (*Pre-label Retention Rate* — $R_{\text{retain}}$):** Tỉ lệ phần trăm nhãn dự đoán đạt ngưỡng tin cậy ($\tau_{\text{conf}} \ge 0.40$) và khớp hình học với Ground Truth ($\text{IoU} \ge 0.50$ / $0.75$) mà người gán nhãn giữ lại dùng ngay trên CVAT.
3. **Tỉ lệ Bảo toàn Nhãn Gốc (*Label Preservation Rate*):** Kiểm soát hiện tượng ảo giác (*hallucination*) làm biến dạng/mất vật thể nhỏ sau khi dịch ảnh thông qua `consistency_gate.py`.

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
│   ├── 02_week1_team_plan.md        # Kế hoạch phân công Tuần 1 cho 5 thành viên (2 Lead + 3 TV)
│   └── 03_git_workflow_5_members.md # Quy tắc chia nhánh Git không xung đột code
├── src/
│   ├── data/                        # [TV3] Chuẩn hóa SHIFT / VKITTI2 / BDD100K -> COCO 10 lớp
│   ├── style_transfer/              # [TV4 & Lead 2] FDA, CycleGAN/CUT, ControlNet + Instance Protect
│   ├── prelabeling/                 # [Lead 1] Sinh nhãn tự động 2D BBox xuất chuẩn COCO JSON
│   ├── evaluation/                  # [Lead 1] Tính ΔmAP, Retention Rate & Consistency Gate
│   └── qa/                          # [TV5] Xuất ảnh so sánh 3 cột phục vụ kiểm định CVAT & báo cáo
├── tests/
│   └── test_starter_kit.py          # Kiểm thử tự động toàn bộ pipeline
├── data/                            # Dữ liệu raw / processed / stylized (đã chặn bởi .gitignore)
├── weights/                         # Trọng số mô hình .pt / .safetensors (đã chặn bởi .gitignore)
└── outputs/                         # Kết quả JSON metrics, pre-labels và hình ảnh trực quan
```

---

## 3. Hướng dẫn Chạy Nhanh (Quickstart)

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
