# Quy ước làm việc nhóm 5 người trên Git (dự án 3 tuần)

Phạm vi và mốc bàn giao theo [kế hoạch 21 ngày](02_week1_team_plan.md): hoàn thành bản bắt buộc trước, sau đó mới triển khai một cải tiến.

## 1. Phân nhánh theo Vai trò (Branching Strategy)

Nhánh `main` luôn chứa code chạy ổn định và script chấm điểm chuẩn đã được **Lead 1** kiểm duyệt. Mỗi thành viên làm việc trên nhánh riêng của mình và tạo Pull Request (PR) về `main`:

| Thành viên | Nhánh làm việc chính | Thư mục sở hữu chính (tránh xung đột Merge) |
| :--- | :--- | :--- |
| **Lead 1** (Pre-label & Eval Lead) | `feat/lead1-eval-prelabel` | `src/evaluation/`, `src/prelabeling/`, `configs/experiment.yaml` |
| **Lead 2** (Diffusion & ControlNet Lead) | `feat/lead2-diffusion-controlnet` | `src/style_transfer/diffusion_controlnet.py`, `src/style_transfer/instance_protect.py` |
| **TV3** (Data Pipeline) | `feat/tv3-data-pipeline` | `src/data/`, `configs/taxonomy_bdd100k.yaml`, `data/splits/` |
| **TV4** (FDA & tích hợp / CycleGAN) | `feat/tv4-fda-integration` | `src/style_transfer/fda.py`, `src/style_transfer/cyclegan_runner.py`; hỗ trợ tích hợp và chạy lại đánh giá cùng Lead 1 |
| **TV5** (CVAT QA & Analytics) | `feat/tv5-qa-visualization` | `src/qa/`, `docs/` |

## 2. Quy tắc Bắt buộc để Không Xung đột Dữ liệu & Số liệu

1. **Không đẩy ảnh, dataset hoặc trọng số `.pt`/`.safetensors` lên Git:** Tất cả đặt trong `data/` và `weights/` (đã được chặn sẵn trong `.gitignore`). Chia sẻ tập dữ liệu chuẩn và checkpoint qua Google Drive / OneDrive / Server chung của nhóm.
2. **Giữ nguyên tên file ảnh khi chạy Style Transfer:** Khi dịch ảnh `000123.png` từ tập Sim sang phong cách BDD100K, bắt buộc lưu đúng tên `000123.png` trong `data/stylized/<method_name>/images/` để khớp 1-1 với file nhãn COCO Ground Truth gốc.
3. **Mọi thực nghiệm chấm điểm xuất JSON vào `outputs/metrics/`:** Dùng một pipeline đánh giá chung do Lead 1 quản lý. Module `src.evaluation.evaluate_prelabel` hiện tính box; cần tích hợp COCOeval `segm` trước khi báo mask mAP chính thức. Lưu checkpoint, phiên bản code, cấu hình, seed và manifest cùng kết quả.

## 3. Giữ bản demo ổn định

1. Sau khi đạt checklist bản bắt buộc, tạo tag `demo-v1` và ghi lệnh chạy lại. Tag là mốc đã kiểm tra, không phải tên gọi cho code chưa nghiệm thu.
2. Làm cải tiến trên nhánh riêng, ví dụ `feat/instance-protection` hoặc `feat/style-finetune`; chỉ chọn một hướng trong ngân sách còn lại. Không đổi checkpoint pre-labeler giữa hai phía của phép so sánh.
3. PR cần ghi đầu vào, thay đổi hành vi, kết quả kiểm tra và giới hạn. Thành viên khác chạy lại trước khi nhập thay đổi ảnh hưởng pipeline chung; thống nhất trước nếu sửa file do người khác phụ trách.
4. Cuối ngày 19 đóng băng tính năng. Hai ngày cuối dành cho kiểm tra, sửa lỗi bàn giao và diễn tập; giữ kết quả lưu sẵn cùng video dự phòng.
