# 步安 • Pose Lab
Bản thử nghiệm một người. Dùng camera cố định, đủ sáng và thấy toàn thân. Trình duyệt xử lý tại máy. Chỉ dùng video có sự đồng ý. Không dựa vào bản demo để giám sát an toàn hoặc cấp cứu.

## GitHub Pages
Giải nén, mở thư mục và tải tất cả tệp cùng cấp với index.html lên thư mục gốc của nhánh main. Nếu đã có README.md, có thể bỏ qua tệp hướng dẫn này. Settings → Pages → Deploy from a branch → main → /(root) → Save. Mở Visit site bằng Safari hoặc Chrome qua HTTPS. Không mở index.html bằng cách nhấp đúp.
- 開啟攝影機 mở camera. Chọn 後鏡頭 (sau) hoặc 前鏡頭 (trước) trước khi mở. 停止 dừng.
- 選擇影片 chọn video thử. Nên thử MP4 H.264. 下載 CSV tải chỉ số gần nhất.
- Chờ khoảng hai giây có đủ tư thế rõ. Nếu điểm trống, thử máy tính nhanh hơn và tránh che vai, hông. Phân tích trực tiếp có thể bỏ khung hình. CSV ghi thời điểm, nhãn, góc, điểm FALL, độ hạ, vận tốc dọc và khu vực đồ đạc.
- 疑似跌倒，請確認 = nghi ngờ té, cần kiểm tra. 多人入鏡 = nhiều người. 未見明顯跌倒 = chưa thấy dấu hiệu rõ, không đảm bảo an toàn.

## Implementation
YOLO11n-pose person boxes + MediaPipe Pose Landmarker Lite 33 keypoints, Kalman, 24 samples at 12 Hz, 113 features, Transformer from fall_kf.npz (training hashes omitted). YOLO11n COCO couch and bed boxes. Web-specific single-person continuity, furniture and alert rules differ from Colab. The score is uncalibrated. No remote notifications.
Models and scripts are downloadable on a public site. Do not publish private footage or model weights without authorization.

## Dependencies
- Ultralytics YOLO11n and YOLO11n-pose, exported ONNX 640, metadata AGPL-3.0. https://github.com/ultralytics/ultralytics
- ONNX Runtime Web 1.22.0, WASM, MIT. https://github.com/microsoft/onnxruntime
- MediaPipe Tasks Vision 0.10.22-rc.20250304 and Pose Landmarker Lite float16 v1. https://github.com/google-ai-edge/mediapipe
See included license files. Check redistribution rights before public release.
