# Báo cáo Nghiên cứu: Thu hẹp Khoảng cách Miền (Sim2Real) bằng Style Transfer và Đánh giá Chất lượng Pre-label

> **Phạm vi triển khai hiện hành:** Theo [kế hoạch 3 tuần](02_week1_team_plan.md), nhóm hoàn thành img2img pretrained và so sánh pre-label mask trước/sau trước, sau đó mới chọn một cải tiến. Các phương pháp, luồng train detector và tác động kỳ vọng bên dưới là hướng tham khảo; không phải tất cả đều là đầu việc bắt buộc hoặc kết quả đã được kiểm chứng. Các diễn đạt tuyệt đối như “bảo toàn 100%”, “khóa cứng” hay “ngăn chặn hoàn toàn” không được dùng làm kết luận cho dự án khi chưa có đánh giá. Điểm chính theo hướng dẫn repo là mask mAP; code hiện tại còn thiếu pipeline mask.

**Chủ đề gốc:** 10 · Sim2Real — Tạo và tìm dữ liệu thu hẹp khoảng cách miền bằng Style Transfer  
**Tập dữ liệu trọng tâm:** `Virtual KITTI 2` / `SHIFT` (Miền mô phỏng - Source) $\rightarrow$ `BDD100K` (Miền thực tế - Target)  
**Chỉ số đánh giá cốt lõi:** Chênh lệch $\text{mAP}$ trước/sau style transfer ($\Delta\text{mAP}$) & Tỉ lệ nhãn pre-label được giữ lại (*Pre-label Retention Rate*).

---

## 1. Đặt vấn đề & Bản chất Khoảng cách Miền (Sim2Real Gap)

Trong bài toán nhận thức thị giác cho xe tự hành (Object Detection / Instance Segmentation), dữ liệu mô phỏng từ game engine (Unity trong **Virtual KITTI 2**, Unreal Engine/CARLA trong **SHIFT**) cung cấp nhãn Ground Truth (bounding box 2D/3D, instance mask, depth) chính xác tuyệt đối đến từng pixel với chi phí gần như bằng 0. Tuy nhiên, khi đưa vào quy trình **Pre-labeling** (gán nhãn tự động/bán tự động) hoặc huấn luyện mô hình cho ảnh thực tế (**BDD100K**), hiệu năng sụt giảm nghiêm trọng do hai thành phần của **Domain Gap**:

1. **Appearance / Style Gap (Khoảng cách diện mạo - Cấp độ Pixel):** Khác biệt về kết cấu mặt đường (nhựa đường quá mịn trong CGI), phân bố ánh sáng, bóng đổ, hiện tượng lóa ống kính, nhiễu cảm biến camera (sensor noise, motion blur) và điều kiện thời tiết.
2. **Content / Layout Gap (Khoảng cách bố cục - Cấp độ Ngữ nghĩa):** Khác biệt về mật độ phương tiện, góc đặt camera, tỷ lệ kích thước vật thể và sự xuất hiện của các lớp đặc thù (ví dụ trong quy ước 11 lớp tại [labeling_guideline.md](file:///Users/tcnvp/Documents/AI%20Th%E1%BB%B1c%20Chi%E1%BA%BFn%20VinUni/Hackathon/labeling_guideline.md): tách bạch `Motorcycle` với `Motorcyclist`, `Bicycle` với `Cyclist`, hoặc vật thể nhỏ như `Sign`, `Traffic light`).

> [!IMPORTANT]
> **Mục tiêu cốt lõi của Style Transfer trong Sim2Real** là thu hẹp tối đa *Appearance Gap* (biến ảnh Sim trông giống ảnh Real về màu sắc, kết cấu, ánh sáng) nhưng phải **bảo toàn nghiêm ngặt hình học và ngữ nghĩa (Semantic & Geometric Consistency)** để nhãn bounding box/mask không bị lệch hoặc biến mất.

---

## 2. Tổng quan các Nghiên cứu & Bài báo Nền tảng (Literature Review)

Quá trình phát triển của hướng nghiên cứu **Unpaired Image-to-Image Translation (I2I) cho Sim2Real** trải qua 4 thế hệ chính:

### 2.1. Thế hệ 1: Đối kháng Chu trình & Căn chỉnh Đặc trưng (GAN-based Global Translation)
* **CycleGAN** — *Zhu et al., "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks" (ICCV 2017):*  
  Đặt nền móng cho dịch ảnh không cặp (unpaired) nhờ hàm mất mát nhất quán chu trình $F(G(x)) \approx x$. Dù chuyển đổi tốt màu sắc tổng thể (bầu trời, mặt đường), CycleGAN thuần túy không có ràng buộc ngữ nghĩa nên thường gây **biến dạng biên vật thể** hoặc sinh vân nhiễu giả (checkerboard artifacts).
* **CyCADA** — *Hoffman et al., "CyCADA: Cycle-Consistent Adversarial Domain Adaptation" (ICML 2018):*  
  Khắc phục nhược điểm của CycleGAN bằng cách kết hợp dịch ảnh mức pixel với căn chỉnh mức đặc trưng (feature-level alignment) và **semantic consistency loss** (ép dự đoán phân vùng ngữ nghĩa trước và sau khi dịch ảnh phải khớp nhau). Trên các benchmark Sim2Real kinh điển (GTA5 $\rightarrow$ Cityscapes / KITTI), CyCADA cải thiện đáng kể mIoU/mAP so với chỉ train trên ảnh Sim gốc.
* **FDA (Fourier Domain Adaptation)** — *Yang & Soatto, "FDA: Fourier Domain Adaptation for Semantic Segmentation" (CVPR 2020):*  
  Phương pháp phi tham số (không cần train GAN): tráo đổi phổ biên độ tần số thấp (low-frequency amplitude spectrum) trong miền biến đổi Fourier giữa ảnh Sim và ảnh BDD100K/Cityscapes. **Ưu điểm đặc biệt:** Giữ nguyên 100% pha (phase) nên biên cạnh và vị trí vật thể không bao giờ bị méo — rất phù hợp làm *fast baseline* bên cạnh CycleGAN.

### 2.2. Thế hệ 2: Bảo toàn Cấu trúc Cục bộ & Nhận biết Vật thể (Patch-wise & Object-aware GANs)
* **CUT (Contrastive Unpaired Translation)** — *Park et al., "Contrastive Learning for Unpaired Image-to-Image Translation" (ECCV 2020):*  
  Thay thế chu trình kép nặng nề của CycleGAN bằng học tương phản theo vùng ảnh (*PatchNCE loss*), tối đa hóa thông tin tương hỗ giữa patch đầu vào và patch đầu ra tại cùng vị trí không gian. CUT giữ biên vật thể sắc nét hơn CycleGAN và giảm mạnh hiện tượng ảo giác nền.
* **DUNIT** — *Bhattacharjee et al., "DUNIT: Detection-based Unsupervised Image-to-Image Translation" (CVPR 2020):*  
  Tích hợp trực tiếp một nhánh Object Detector vào kiến trúc dịch ảnh, tách riêng biểu diễn của **nền (background)** và **từng thực thể (object instances)** (xe cộ, người đi bộ). Kết quả thử nghiệm Sim2Real trên giao thông đường bộ cho thấy $\text{mAP}$ tăng vượt trội ở nhóm vật thể nhỏ so với CycleGAN/MUNIT vì xe và người không bị hòa lẫn vào nền đường hay cây cối.
* **EPE (Enhancing Photorealism Enhancement)** — *Richter, AlHaija & Koltun (TPAMI 2022):*  
  Tận dụng trực tiếp các bộ đệm dựng hình trung gian (**G-buffers**: depth, normal, albedo, segmentation mask — vốn có sẵn trong Virtual KITTI 2 và SHIFT) đưa vào mạng dịch ảnh, đồng thời lấy mẫu patch có đối sánh bố cục với tập ảnh thật (KITTI, BDD100K, Cityscapes) để ngăn hiện tượng "mọc cây trên bầu trời" khi tỷ lệ khung cảnh giữa hai tập dữ liệu lệch nhau.

### 2.3. Thế hệ 3: Mô hình Khuếch tán có Điều kiện Không gian (Diffusion img2img & ControlNet)
* **SDEdit** — *Meng et al., "SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations" (ICLR 2022):*  
  Cơ chế `img2img` kinh điển của Diffusion: cộng nhiễu Gaussian vào ảnh Sim đến bước thời gian $t_0 \in (0, 1)$ (*denoising strength*), sau đó khử nhiễu theo phân bố miền đích (được fine-tune bằng LoRA trên BDD100K). Nếu $t_0$ thấp ($0.25 - 0.4$), cấu trúc hộp bao và hình dáng xe được giữ tốt nhưng phong cách đổi ít; nếu $t_0$ cao ($> 0.6$), ảnh rất thật nhưng vật thể nhỏ (`Sign`, `Traffic light`, `Pedestrian`) dễ bị xóa hoặc đổi hình dạng.
* **ControlNet** — *Zhang et al., "Adding Conditional Control to Text-to-Image Diffusion Models" (ICCV 2023):*  
  Bước ngoặt cho Sim2Real: khóa cứng hình học bằng cách truyền **Depth Map + Semantic/Instance Mask + Canny Edge** (trích xuất sẵn từ VKITTI2/SHIFT) vào nhánh điều khiển của Stable Diffusion kết hợp LoRA phong cách BDD100K. Nhờ điều kiện không gian tường minh, ranh giới mask/box của vật thể được giữ khớp gần như tuyệt đối với nhãn gốc.
* **CycleGAN-Turbo / pix2pix-Turbo** — *Parmar et al., "One-Step Image Translation with Text-to-Image Models" (2024):*  
  Kết hợp tri thức tiền huấn luyện của mạng khuếch tán một bước (**SD-Turbo**) với hàm mục tiêu đối kháng CycleGAN/CUT. Mô hình cho chất lượng chân thực vượt xa CycleGAN truyền thống trên các bài toán dịch miền lái xe (Day $\leftrightarrow$ Night, Clear $\leftrightarrow$ Rainy, Sim $\rightarrow$ Real BDD100K) với tốc độ suy luận chỉ **1 bước (~0.1–0.3 giây/ảnh)** và bảo toàn cấu trúc không gian rất tốt nhờ skip-connections trong VAE.

### 2.4. Nghiên cứu về Tập dữ liệu Nguồn & Đích trong Bài toán
* **Virtual KITTI 2** (*Cabon et al., arXiv 2020*): Bản nâng cấp bằng Unity với post-processing hiện đại từ 5 chuỗi video KITTI gốc, cung cấp đa dạng góc quay và thời tiết (`clone`, `fog`, `rain`, `morning`, `sunset`, `overcast`), có đầy đủ 2D/3D bbox, instance & semantic segmentation, depth. Tuy quy mô nhỏ (~21.260 frames, ít đa dạng bối cảnh đô thị Mỹ), đây là tập dữ liệu lý tưởng để chạy vòng lặp thử nghiệm nhanh.
* **SHIFT** (*Sun et al., CVPR 2022 - "SHIFT: A Synthetic Driving Dataset for Continuous Multi-Task Domain Adaptation"*): Tập dữ liệu mô phỏng quy mô lớn từ CARLA được thiết kế **song hành trực tiếp với BDD100K** (cùng hệ thống phân lớp phương tiện/người đi bộ, đa dạng thời tiết liên tục và thời gian ngày/đêm). Bài báo gốc chứng minh xu hướng suy giảm $\text{mAP}$ trên SHIFT tương quan chặt chẽ với BDD100K.
* **BDD100K** (*Yu et al., CVPR 2020*): 100.000 video thực tế đa dạng điều kiện thời tiết, ánh sáng (ngày, đêm, hoàng hôn, mưa, tuyết) — đóng vai trò miền đích phong phú để huấn luyện bộ chuyển đổi phong cách và kiểm định chất lượng pre-label.

### Bảng Tổng hợp So sánh các Phương pháp Dịch ảnh cho Sim2Real

| Phương pháp | Cơ chế chính | Mức độ chân thực (FID) | Bảo toàn hình học / Nhãn | Tốc độ xử lý | Rủi ro hỏng nhãn Pre-label |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FDA** (CVPR'20) | Tráo phổ biên độ Fourier | Thấp – Trung bình | **Tuyệt đối (100%)** | Rất nhanh (CPU) | Không méo hình, nhưng đôi khi xuất hiện quầng màu |
| **CycleGAN** (ICCV'17) | GAN + Cycle-consistency | Trung bình | Yếu – Trung bình | Nhanh | Dễ nhòe biên, biến dạng vật thể nhỏ ở xa |
| **CUT / DUNIT** (2020) | PatchNCE / Instance-aware GAN | Khá | Khá – Tốt | Nhanh | Đôi khi sai lệch màu đèn giao thông / biển báo |
| **SDEdit (`img2img`)** | Diffusion khử nhiễu từ $t_0$ | Cao | Phụ thuộc mạnh vào $t_0$ | Chậm (20–30 steps) | $t_0 > 0.5$ gây xóa/ảo giác vật thể nhỏ |
| **ControlNet + LoRA** | Diffusion + Depth/Seg/Edge | **Rất cao** | **Rất tốt** | Trung bình – Chậm | Thấp nếu kết hợp đồng thời Depth + Segmentation |
| **CycleGAN-Turbo** (2024) | 1-step Diffusion + Adversarial | **Cao** | **Tốt** | **Rất nhanh (1 step)** | Thấp; cân bằng tối ưu giữa tốc độ và chất lượng |

---

## 3. Phân tích Chuyên sâu Hai Kịch bản Đo lường Chất lượng Pre-label

Trong đề bài *"Biến ảnh mô phỏng cho giống ảnh thật rồi so chất lượng pre-label trước và sau"*, có **2 luồng thực nghiệm bổ trợ nhau** để định nghĩa chặt chẽ hai chỉ số $\Delta\text{mAP}$ và **Tỉ lệ nhãn pre-label được giữ lại**:

```mermaid
flowchart TD
    Sim["Ảnh Mô phỏng Gốc (VKITTI2 / SHIFT) + GT Hoàn hảo"] --> ST["Style Transfer (CycleGAN / CUT / Diffusion img2img)"]
    Real["Ảnh Thật Không Nhãn (BDD100K)"] -. "Huấn luyện Unpaired / LoRA Style" .-> ST
    ST --> Stylized["Ảnh Sim đã Chuyển Phong cách (Sim-to-Real)"]

    subgraph Luong1["Luồng Đánh giá 1: Zero-Shot Pre-labeler trên Ảnh Sim (Đo trực tiếp bằng GT Sim)"]
        Sim --> Pre1["Chạy Bộ Pre-labeler có sẵn (YOLO / GroundingDINO + SAM3)"]
        Stylized --> Pre2["Chạy cùng Bộ Pre-labeler lên Ảnh sau Style Transfer"]
        Pre1 --> Eval1["So sánh với GT Sim: mAP_before & Tỉ lệ nhãn đạt chuẩn giữ lại"]
        Pre2 --> Eval2["So sánh với GT Sim: mAP_after & Tỉ lệ nhãn đạt chuẩn giữ lại"]
    end

    subgraph Luong2["Luồng Đánh giá 2: Lọc Nhãn Sim2Real & Sinh Pre-label trên Ảnh Thật BDD100K"]
        Stylized --> Filter["Kiểm định Bảo toàn Nhãn (Semantic/IoU Consistency Filter)"]
        Filter --> RetRate["Đo Tỉ lệ Nhãn Sim giữ lại được (không bị ảo giác/biến dạng)"]
        Filter --> TrainDet["Train Detector/Segmenter trên Ảnh Stylized đã lọc"]
        TrainDet --> PreBDD["Sinh Pre-label trên tập BDD100K Val"]
        PreBDD --> EvalBDD["Đo ΔmAP & Tỉ lệ Pre-label giữ lại khi đưa vào CVAT"]
    end
```

### 3.1. Công thức hóa các Chỉ số Đo (Metrics)

1. **Chênh lệch độ chính xác ($\Delta\text{mAP}$):**
   $$\Delta\text{mAP} = \text{mAP}_{\text{after}} - \text{mAP}_{\text{before}}$$
   Đo trên cả $\text{mAP}_{50}$ (đánh giá khả năng phát hiện đúng vị trí/lớp) và $\text{mAP}_{50:95}$ (đánh giá độ bám sát biên bounding box / instance mask — đặc biệt quan trọng nếu dùng cho bài toán chấm điểm $100 \times \text{mask mAP}_{50:95}$).

2. **Tỉ lệ nhãn Pre-label được giữ lại (*Pre-label Retention Rate* — $R_{\text{retain}}$):**  
   Trong quy trình gán nhãn bán tự động (Human-in-the-loop trên CVAT), một nhãn pre-label chỉ thực sự "được giữ lại" (annotator không phải xóa đi vẽ lại) khi nó dự đoán **đúng lớp**, vượt ngưỡng tự tin $\tau_{\text{conf}}$, và khớp hình học với vật thể thật ở ngưỡng $\text{IoU} \ge \tau_{\text{IoU}}$ (thường chọn $\tau_{\text{IoU}} = 0.5$ cho box hoặc $0.75$ cho mask chất lượng cao):
   $$R_{\text{retain}} = \frac{\left| \{ \hat{y}_i \in \mathcal{P} \mid \text{conf}(\hat{y}_i) \ge \tau_{\text{conf}} \;\wedge\; \max_{y_j \in \mathcal{G},\, c(\hat{y}_i)=c(y_j)} \text{IoU}(\hat{y}_i, y_j) \ge \tau_{\text{IoU}} \} \right|}{|\mathcal{P}|}$$
   Đồng thời cần theo dõi **Recall của nhãn giữ lại** (số nhãn tốt sinh ra chia cho tổng số vật thể thực tế $|\mathcal{G}|$) để tránh trường hợp mô hình sinh rất ít nhãn nhằm đẩy $R_{\text{retain}}$ cao giả tạo.

3. **Tỉ lệ Bảo toàn Nhãn Gốc sau Style Transfer (*Label Preservation Rate* — dành cho kiểm soát Hallucination):**  
   Khi dùng CycleGAN hoặc `img2img` biến đổi ảnh Sim, một số vật thể nhỏ có thể bị xóa mờ. Dùng một mô hình phân vùng/phát hiện kiểm chứng để đo phần trăm số bounding box/mask gốc của Simulator vẫn còn tồn tại rõ ràng trên ảnh sau dịch ($\text{IoU}_{\text{consistency}} \ge 0.5$).

> [!WARNING]
> **Hiện tượng Đánh đổi "Chân thực vs. Trung thực Nhãn" (Realism–Faithfulness Trade-off):**  
> Các nghiên cứu về SDEdit và CycleGAN chỉ ra rằng khi tăng cường độ chuyển đổi phong cách để giảm FID (ảnh trông thật hơn), $\Delta\text{mAP}$ ban đầu tăng mạnh nhưng sau ngưỡng tới hạn sẽ **giảm ngược trở lại** vì các vật thể nhỏ (`Traffic light`, `Sign`, `Pedestrian`, `Cyclist`) bị biến dạng làm hỏng nhãn. Đây chính là điểm nhấn khoa học đắt giá nhất nếu khai thác trong báo cáo thực nghiệm.

---

## 4. Đề xuất Hướng Phát triển Đề tài & Lộ trình Thực nghiệm (Baseline $\rightarrow$ Pilot)

Để đề tài vừa bám sát yêu cầu cốt lõi, vừa có **điểm mới (novelty)** rõ rệt và khả thi về mặt tài nguyên tính toán, dưới đây là lộ trình 3 giai đoạn cùng 3 hướng nâng cấp giá trị cao:

### 4.1. Lộ trình Triển khai Chuẩn (Baseline $\rightarrow$ Pilot)

| Giai đoạn | Thiết lập Dữ liệu & Mô hình | Nội dung Thực hiện | Đầu ra Kỳ vọng |
| :--- | :--- | :--- | :--- |
| **Bước 0: Chuẩn bị & Ánh xạ Lớp** | **SHIFT** (ưu tiên 2.000–5.000 ảnh đa thời tiết) hoặc **VKITTI2** + **BDD100K** (5.000 ảnh ngày/mưa/hoàng hôn) | Chuẩn hóa không gian nhãn chung giữa Sim và BDD100K (`Car`, `Truck`, `Bus`, `Pedestrian`, `Cyclist`, `Motorcyclist`, `Traffic light`, `Sign`). Tách tập test cố định. | Bộ dữ liệu chuẩn hóa định dạng COCO/YOLO. |
| **Bước 1: Baseline (Trước Style Transfer)** | Ảnh Sim gốc + Bộ Pre-labeler (ví dụ: `YOLOv8/v11-seg` hoặc `GroundingDINO + SAM3`) | 1) Đo chất lượng Pre-labeler chạy trực tiếp trên ảnh Sim gốc.<br>2) Train detector chỉ trên ảnh Sim gốc $\rightarrow$ sinh pre-label trên BDD100K val. | Chỉ số nền: $\text{mAP}_{\text{before}}$, $R_{\text{retain, before}}$, FID gốc. |
| **Bước 2: Pilot 1 — Classical Style Transfer** | **FDA** (không cần train) & **CycleGAN / CUT** (unpaired Sim $\leftrightarrow$ BDD100K) | Dịch bộ ảnh Sim sang phong cách BDD100K. Đánh giá lại cả 2 luồng pre-label. Phân tích lỗi biến dạng theo kích thước vật thể ($\text{AP}_S, \text{AP}_M, \text{AP}_L$). | Bảng so sánh $\Delta\text{mAP}$ và $R_{\text{retain}}$ của CycleGAN/CUT so với Baseline. |
| **Bước 3: Pilot 2 — Structure-Guided `img2img`** | **CycleGAN-Turbo** hoặc **SD1.5/SDXL `img2img` + ControlNet (Depth/Seg)** + LoRA BDD100K | Điều khiển quá trình dịch ảnh bằng Depth/Mask có sẵn từ VKITTI2/SHIFT; khảo sát đường cong *denoising strength* $t_0 \in \{0.25, 0.40, 0.55, 0.70\}$. | Tìm được điểm tối ưu Pareto giữa độ chân thực và tỉ lệ giữ lại nhãn. |

### 4.2. Ba Đề xuất Đột phá (Novelty) giúp Đề tài Nổi bật

> [!TIP]
> Thay vì chỉ dừng ở việc chạy lại CycleGAN hay `img2img` mặc định, nhóm có thể chọn **1 trong 3 ý tưởng cải tiến nhẹ nhưng hiệu quả cao** dưới đây làm đóng góp chính:

1. **Đề xuất 1 — Cơ chế Dịch ảnh Bảo toàn Thực thể Nhỏ (*Instance-Protected / Mask-Blended Style Transfer*):**
   * *Vấn đề:* CycleGAN và SDEdit rất giỏi đổi kết cấu mặt đường, bầu trời, tòa nhà, nhưng thường làm hỏng mặt biển báo (`Sign`), hộp đèn (`Traffic light`) và người đi xe 2 bánh ở xa.
   * *Giải pháp:* Tận dụng mask có sẵn của VKITTI2/SHIFT để áp dụng **cường độ dịch ảnh thích nghi theo vùng (Spatially-Adaptive Strength)**: chuyển đổi mạnh trên vùng nền (`road`, `sky`, `building`, `vegetation`) để thu hẹp khoảng cách miền toàn cục, nhưng giảm denoising strength hoặc ràng buộc chặt bằng Edge/Segmentation đối với các instance nhỏ (< $32 \times 32$ px).
   * *Tác động:* Ngăn chặn hoàn toàn hiện tượng mất nhãn vật thể nhỏ, giúp tăng mạnh cả $\Delta\text{mAP}_S$ lẫn *Pre-label Retention Rate*.

2. **Đề xuất 2 — Bộ lọc Kiểm định Nhãn Tự động sau Style Transfer (*Cycle-Semantic / SAM-IoU Label Gate*):**
   * *Vấn đề:* Không phải 100% ảnh sinh ra từ GAN/Diffusion đều tốt; đưa các box đã bị biến dạng vào tập train/pre-label sẽ gây nhiễu nhãn (*label noise*).
   * *Giải pháp:* Sau khi dịch ảnh Sim sang Real, dùng trực tiếp các bounding box gốc làm box prompt đưa vào **SAM / SAM3** (hiện đã có sẵn trọng số [sam3.pt](file:///Users/tcnvp/Documents/AI%20Th%E1%BB%B1c%20Chi%E1%BA%BFn%20VinUni/Hackathon/sam3.pt) trong workspace) trên ảnh đã dịch để trích xuất mask mới, rồi tính $\text{IoU}(\text{Mask}_{\text{SAM, stylized}}, \text{Mask}_{\text{GT, sim}})$. Bất kỳ instance nào có $\text{IoU} < 0.6$ bị đánh dấu là "hỏng do ảo giác" và loại bỏ hoặc khôi phục từ ảnh gốc trước khi huấn luyện.
   * *Tác động:* Trực tiếp định lượng được tỉ lệ nhãn hợp lệ giữ lại sau dịch ảnh và nâng cao chất lượng mô hình downstream trên BDD100K.

3. **Đề xuất 3 — Style Transfer Phân tầng theo Điều kiện Thời tiết / Ánh sáng (*Condition-Matched Sim2Real: SHIFT $\leftrightarrow$ BDD100K*):**
   * *Vấn đề:* Huấn luyện một mô hình CycleGAN duy nhất trộn lẫn cả ngày, đêm, mưa, nắng giữa SHIFT và BDD100K dễ gây hiện tượng *mode collapse* hoặc đổi ngày thành đêm làm mất tính nhìn thấy của vật thể (vi phạm nguyên tắc "chỉ gán phần nhìn thấy").
   * *Giải pháp:* Ghép cặp miền con tương ứng theo metadata có sẵn ở cả SHIFT và BDD100K (`Clear-Day` $\rightarrow$ `Clear-Day`, `Rainy` $\rightarrow$ `Rainy`, `Night/Twilight` $\rightarrow$ `Night/Twilight`) hoặc điều khiển bằng text prompt trong Diffusion/CycleGAN-Turbo.
   * *Tác động:* Giữ nguyên độ tương phản vật lý của vật thể theo thời gian trong ngày, đặc biệt cải thiện chất lượng pre-label trong điều kiện thời tiết xấu và ban đêm trên BDD100K.

---

## 5. Danh mục Tài liệu Tham khảo Trọng tâm

1. **Zhu et al.** (ICCV 2017) — *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks (CycleGAN).*
2. **Hoffman et al.** (ICML 2018) — *CyCADA: Cycle-Consistent Adversarial Domain Adaptation.*
3. **Park et al.** (ECCV 2020) — *Contrastive Learning for Unpaired Image-to-Image Translation (CUT).*
4. **Bhattacharjee et al.** (CVPR 2020) — *DUNIT: Detection-based Unsupervised Image-to-Image Translation.*
5. **Yang & Soatto** (CVPR 2020) — *FDA: Fourier Domain Adaptation for Semantic Segmentation.*
6. **Cabon et al.** (arXiv 2020) — *Virtual KITTI 2.*
7. **Yu et al.** (CVPR 2020) — *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning.*
8. **Richter, AlHaija & Koltun** (TPAMI 2022) — *Enhancing Photorealism Enhancement (EPE).*
9. **Sun et al.** (CVPR 2022) — *SHIFT: A Synthetic Driving Dataset for Continuous Multi-Task Domain Adaptation.*
10. **Meng et al.** (ICLR 2022) — *SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations.*
11. **Zhang, Rao & Agrawala** (ICCV 2023) — *Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet).*
12. **Parmar et al.** (arXiv 2024) — *One-Step Image Translation with Text-to-Image Models (CycleGAN-Turbo / pix2pix-Turbo).*
