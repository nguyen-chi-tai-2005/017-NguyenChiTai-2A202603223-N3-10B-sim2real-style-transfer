# Quy ước Làm việc Nhóm 5 Người trên Git (Dự án 2 Tuần)

## 1. Phân nhánh theo Vai trò (Branching Strategy)

Nhánh `main` luôn chứa code chạy ổn định và script chấm điểm chuẩn đã được **Lead 1** kiểm duyệt. Mỗi thành viên làm việc trên nhánh riêng của mình và tạo Pull Request (PR) về `main`:

| Thành viên | Nhánh làm việc chính | Thư mục sở hữu chính (tránh xung đột Merge) |
| :--- | :--- | :--- |
| **Lead 1** (Pre-label & Eval Lead) | `feat/lead1-eval-prelabel` | `src/evaluation/`, `src/prelabeling/`, `configs/experiment.yaml` |
| **Lead 2** (Diffusion & ControlNet Lead) | `feat/lead2-diffusion-controlnet` | `src/style_transfer/diffusion_controlnet.py`, `src/style_transfer/instance_protect.py` |
| **TV3** (Data Pipeline) | `feat/tv3-data-pipeline` | `src/data/`, `configs/taxonomy_11classes.yaml`, `data/splits/` |
| **TV4** (FDA & CycleGAN/CUT) | `feat/tv4-fda-cyclegan` | `src/style_transfer/fda.py`, `src/style_transfer/cyclegan_runner.py` |
| **TV5** (CVAT QA & Analytics) | `feat/tv5-qa-visualization` | `src/qa/`, `docs/` |

## 2. Quy tắc Bắt buộc để Không Xung đột Dữ liệu & Số liệu

1. **Không đẩy ảnh, dataset hoặc trọng số `.pt`/`.safetensors` lên Git:** Tất cả đặt trong `data/` và `weights/` (đã được chặn sẵn trong `.gitignore`). Chia sẻ tập dữ liệu chuẩn và checkpoint qua Google Drive / OneDrive / Server chung của nhóm.
2. **Giữ nguyên tên file ảnh khi chạy Style Transfer:** Khi dịch ảnh `000123.png` từ tập Sim sang phong cách BDD100K, bắt buộc lưu đúng tên `000123.png` trong `data/stylized/<method_name>/images/` để khớp 1-1 với file nhãn COCO Ground Truth gốc.
3. **Mọi thực nghiệm chấm điểm phải xuất JSON vào `outputs/metrics/`:** Chỉ sử dụng `python -m src.evaluation.evaluate_prelabel` để mọi bảng số $\Delta\text{mAP}$ và *Retention Rate* đồng nhất tuyệt đối.
