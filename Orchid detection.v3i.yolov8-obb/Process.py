from ultralytics import YOLO
import cv2
import numpy as np



# Load model
model = YOLO(r"D:\Orchid detection.v3i.yolov8-obb\best.pt")

# Load image
image_path = r"D:\Orchid detection.v3i.yolov8-obb\test\images\1033_png.rf.842accf0a90ded27c6036f0fa2eed528.jpg"
image = cv2.imread(image_path)

if image is None:
    print("❌ Lỗi: Không đọc được ảnh. Kiểm tra lại đường dẫn.")
    exit()

# Run inference
results = model(image)
obb_results = results[0].obb  # YOLOv8 OBB result

# Class names đúng thứ tự bạn train
class_names = ['bud', 'darken', 'leaf']  # ⚠️ sửa nếu bạn train theo thứ tự khác

colors = {
    'bud': (0, 255, 0),       # Xanh lá
    'darken': (0, 0, 255),    # Đỏ
}


# Lặp qua các bounding box
for box, conf, cls_id in zip(obb_results.xywhr, obb_results.conf, obb_results.cls):
    class_name = class_names[int(cls_id)]
    
    # Lọc chỉ 'bud' và 'darken'
    if class_name in ['bud', 'darken']:
        x, y, w, h, theta = map(float, box)

        # Tạo box xoay
        angle_deg = theta * 180 / np.pi  # rad -> degree
        rect = ((x, y), (w, h), angle_deg)
        box_pts = cv2.boxPoints(rect).astype(int)
        
        color = colors[class_name]

        # Vẽ contour box
        cv2.drawContours(image, [box_pts], 0, color, 2)
        cv2.putText(image, f'{class_name} {conf:.2f}', (int(x), int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        length = 40  # độ dài mũi tên
        end_x = int(x + length * np.cos(theta))
        end_y = int(y + length * np.sin(theta))
        cv2.arrowedLine(image, (int(x), int(y)), (end_x, end_y), color, 2, tipLength=0.3)


# Hiển thị ảnh
cv2.imshow("Filtered Result", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
# Hoặc lưu lại nếu bạn muốn
# cv2.imwrite("filtered_output.jpg", image)
