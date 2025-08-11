# # Case22.py
import cv2
import numpy as np

def draw_obb_results(img, results, class_names, allowed_classes=None):
    """
    Hiển thị kết quả YOLOv8-OBB model chỉ cho các class được chỉ định.

    Args:
        img: ảnh gốc (BGR).
        results: YOLOv8 inference result.
        class_names: danh sách tên class.
        allowed_classes: list[int] chứa các class_id được phép hiển thị.

    Returns:
        img_out: ảnh đã vẽ.
    """
    img_out = img.copy()
    obb_array = results.obb.xyxyxyxy.cpu().numpy()

    for i, box in enumerate(obb_array):
        cls_id = int(results.obb.cls[i])
        if allowed_classes is not None and cls_id not in allowed_classes:
            continue  # bỏ qua class không nằm trong danh sách

        points = box.reshape(4, 2).astype(int)

        for j in range(4):
            pt1 = tuple(points[j])
            pt2 = tuple(points[(j + 1) % 4])
            cv2.line(img_out, pt1, pt2, (0, 255, 0), 2)

        cx = int(np.mean(points[:, 0]))
        cy = int(np.mean(points[:, 1]))
        cv2.circle(img_out, (cx, cy), 3, (0, 255, 255), -1)

        conf = results.obb.conf[i]
        label = f"{class_names[cls_id]} {conf:.2f}"
        # cv2.putText(img_out, label, (cx, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return img_out





def draw_obb_four_directions(img, results_obb, color=(255, 0, 255), thickness=2):
    """
    Hiển thị 4 hướng của mỗi OBB từ YOLOv8 lên ảnh bằng mũi tên từ tâm đến giữa mỗi cạnh,
    sử dụng trực tiếp định dạng xyxyxyxy.

    Args:
        img: ảnh gốc (BGR).
        results_obb: kết quả từ model(img)[0].
        color: màu mũi tên.
        thickness: độ dày mũi tên.

    Returns:
        img_out: ảnh đã vẽ hướng.
    """
    img_out = img.copy()
    obb_array = results_obb.obb.xyxyxyxy.cpu().numpy()  # (N, 8)

    for box in obb_array:
        points = box.reshape(4, 2).astype(int)  # chuyển về (4, 2)
        center = np.mean(points, axis=0).astype(int)

        for j in range(4):
            pt1 = points[j]
            pt2 = points[(j + 1) % 4]
            mid = ((pt1 + pt2) // 2).astype(int)

            # Vẽ mũi tên từ tâm đến midpoint cạnh
            cv2.arrowedLine(img_out, tuple(center), tuple(mid), color, thickness, tipLength=0.3)

    return img_out


def angle_between_vectors(v1, v2):
    """Tính góc giữa 2 vector theo độ (0–180°)."""
    v1 = v1 / (np.linalg.norm(v1) + 1e-6)
    v2 = v2 / (np.linalg.norm(v2) + 1e-6)
    dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
    return np.degrees(np.arccos(dot))


def select_best_vector_from_longest_edges(center_mask, obb_xyxyxyxy, center_obb, img_debug=None):
    """
    Chọn vector song song với 2 cạnh dài nhất của OBB, có hướng gần nhất với vector từ OBB → mask.
    Ưu tiên vector cùng chiều. Nếu không có, chọn góc nhỏ nhất bất kể chiều.

    Args:
        center_mask: (x, y) tọa độ tâm mask
        obb_xyxyxyxy: mảng 8 phần tử dạng [x1, y1, ..., x4, y4]
        center_obb: tâm OBB (cx, cy)
        img_debug: nếu truyền ảnh, vẽ 2 cạnh dài nhất màu đỏ

    Returns:
        best_vector: vector đơn vị (np.array) hướng tốt nhất
        best_angle: góc lệch (float)
        best_mid: điểm kết thúc để vẽ mũi tên
    """
    points = np.array(obb_xyxyxyxy, dtype=np.float32).reshape((4, 2))
    v_connect = np.array(center_mask, dtype=np.float32) - np.array(center_obb, dtype=np.float32)

    # Tính vector các cạnh
    edges = []
    for i in range(4):
        pt1 = points[i]
        pt2 = points[(i + 1) % 4]
        vec = pt2 - pt1
        length = np.linalg.norm(vec)
        edges.append((length, vec, i, pt1, pt2))

    # Sắp xếp theo độ dài giảm dần → lấy 2 cạnh dài nhất
    edges.sort(reverse=True, key=lambda x: x[0])
    long_edges = edges[:2]

    # Debug: vẽ 2 cạnh dài nhất nếu img_debug được truyền
    if img_debug is not None and len(long_edges) == 2:
        for _, _, _, pt1, pt2 in long_edges:
            pt1 = tuple(np.round(pt1).astype(int))
            pt2 = tuple(np.round(pt2).astype(int))
            #cv2.line(img_debug, pt1, pt2, (0, 0, 255), 2)

    # Tìm vector tốt nhất từ 2 cạnh dài nhất
    best_vector = None
    best_angle = float("inf")
    candidates = []

    for length, vec, idx, pt1, pt2 in long_edges:
        if length < 1e-3:
            continue  # bỏ cạnh quá ngắn

        vec_unit = vec / (np.linalg.norm(vec) + 1e-6)
        dot = np.dot(v_connect, vec_unit)
        angle = angle_between_vectors(v_connect, vec_unit)

        if dot > 0:
            candidates.append((angle, vec_unit))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        best_vector = candidates[0][1]
        best_angle = candidates[0][0]
    else:
        # fallback: lấy vector có góc nhỏ nhất (dù ngược hướng)
        for length, vec, idx, pt1, pt2 in long_edges:
            vec_unit = vec / (np.linalg.norm(vec) + 1e-6)
            angle = angle_between_vectors(v_connect, vec_unit)
            if angle < best_angle:
                best_angle = angle
                best_vector = vec_unit

    # Bắt buộc đảm bảo hướng về phía mask
    if np.dot(best_vector, v_connect) < 0:
        best_vector = -best_vector

    best_mid = np.array(center_obb, dtype=np.float32) + best_vector * 200  # vector cố định độ dài

    return best_vector, best_angle, best_mid

def extract_rotated_roi(image, roi_box):
    center, size, angle = roi_box
    center = tuple(map(float, center))
    size = tuple(map(float, size))

    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, rot_mat, (image.shape[1], image.shape[0]))

    x, y = int(center[0]), int(center[1])
    w, h = int(size[0]), int(size[1])
    x1 = max(x - w//2, 0)
    x2 = min(x + w//2, rotated.shape[1])
    y1 = max(y - h//2, 0)
    y2 = min(y + h//2, rotated.shape[0])

    cropped = rotated[y1:y2, x1:x2]
    return cropped


def extract_roi_mask_from_segmentation(seg_results, roi_box, class_names=("branch", "darken")):
    target_cls_ids = [k for k, v in seg_results.names.items() if v in class_names]
    mask_canvas = np.zeros((seg_results.orig_shape[0], seg_results.orig_shape[1]), dtype=np.uint8)

    for idx, mask_tensor in enumerate(seg_results.masks.data):
        cls = int(seg_results.boxes.cls[idx])
        if cls in target_cls_ids:
            mask = mask_tensor.cpu().numpy().astype(np.uint8) * 255
            if mask.shape != mask_canvas.shape:
                mask = cv2.resize(mask, (mask_canvas.shape[1], mask_canvas.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask_canvas = cv2.bitwise_or(mask_canvas, mask)

    (cx, cy), (w, h), angle = roi_box
    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    mask_rotated = cv2.warpAffine(mask_canvas, rot_mat, (mask_canvas.shape[1], mask_canvas.shape[0]))

    x = int(cx - w / 2)
    y = int(cy - h / 2)
    mask_roi = mask_rotated[y:y+int(h), x:x+int(w)]
    return mask_roi


def apply_mask_to_roi(roi_cropped, roi_mask, background_color=(255, 255, 255)):
    roi_mask = cv2.resize(roi_mask, (roi_cropped.shape[1], roi_cropped.shape[0]), interpolation=cv2.INTER_NEAREST)
    _, roi_mask_bin = cv2.threshold(roi_mask, 127, 255, cv2.THRESH_BINARY)
    roi_mask_rgb = cv2.merge([roi_mask_bin] * 3)
    foreground = cv2.bitwise_and(roi_cropped, roi_mask_rgb)
    background = np.full_like(roi_cropped, background_color, dtype=np.uint8)
    roi_segmented = np.where(roi_mask_rgb == 0, background, foreground)
    return roi_segmented


def detect_shoot_separation_point(img_rgb, bud_infos, darken_center, seg_results,
                                   class_names=("branch", "darken"),
                                   roi_height=100, mask_hsv_thresh=(0, 0, 180),
                                   circle_radius=30, extension_length=50, scale=2.0):
    if len(bud_infos) < 2:
        print("Need at least two buds.")
        return img_rgb, None

    img = img_rgb.copy()
    b1 = bud_infos[0]['center']
    b2 = bud_infos[1]['center']
    v = b2 - b1
    v_perp = np.array([-v[1], v[0]])
    v_perp_unit = v_perp / np.linalg.norm(v_perp) * 50
    midpoint = (b1 + b2) / 2
    angle_deg = np.degrees(np.arctan2(v[1], v[0]))
    roi_box = (tuple(midpoint), (np.linalg.norm(v), roi_height), angle_deg)

    # Vẽ ROI và đường vuông góc
    cv2.drawContours(img, [np.int0(cv2.boxPoints(roi_box))], 0, (0, 255, 0), 2)
    cv2.line(img, tuple((darken_center - v_perp_unit).astype(int)), tuple((darken_center + v_perp_unit).astype(int)), (0, 0, 255), 2)

    roi_cropped = extract_rotated_roi(img_rgb, roi_box)
    roi_cropped = cv2.resize(roi_cropped, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    roi_mask_seg = extract_roi_mask_from_segmentation(seg_results, roi_box, class_names=class_names)
    roi_mask_seg = cv2.resize(roi_mask_seg, (roi_cropped.shape[1], roi_cropped.shape[0]), interpolation=cv2.INTER_NEAREST)

    hsv = cv2.cvtColor(roi_cropped, cv2.COLOR_BGR2HSV)
    hsv_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, mask_hsv_thresh[2]]))
    combined_mask = cv2.bitwise_and(roi_mask_seg, hsv_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

    roi_segmented = apply_mask_to_roi(roi_cropped, combined_mask)

    roi_mask_blur = cv2.GaussianBlur(combined_mask, (5, 5), 0)
    edges = cv2.Canny(roi_mask_blur, 50, 150)
    edges = cv2.dilate(edges, None, iterations=1)
    edges = cv2.erode(edges, None, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return img, None

    longest_contour = max(contours, key=lambda c: cv2.arcLength(c, closed=False))
    lowest_point = max(longest_contour, key=lambda pt: pt[0][1])
    center_point = tuple(map(int, lowest_point[0]))

    # Chuyển tọa độ về ảnh gốc
    (cx, cy), (w, h), angle = roi_box
    w, h = int(w), int(h)
    x_rot = center_point[0] / scale + (cx - w / 2)
    y_rot = center_point[1] / scale + (cy - h / 2)

    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    inverse_rot_mat = cv2.invertAffineTransform(rot_mat)
    pt_rot = np.array([x_rot, y_rot, 1.0])
    point_in_full = inverse_rot_mat @ pt_rot
    point_in_full = tuple(map(int, point_in_full))

    cv2.circle(img_rgb, point_in_full, 3, (0, 0, 255), -1)
    v_dir = np.array(point_in_full) - darken_center
    unit_v = v_dir / np.linalg.norm(v_dir)
    extended_start = darken_center - unit_v * extension_length
    cv2.line(img_rgb, tuple(extended_start.astype(int)), point_in_full, (255, 0, 255), 2)

    return img_rgb, point_in_full

def draw_shoot_trimming_line(image, bud_center, direction_vec, bud_length=60, cut_ratio=0.3, color=(0, 165, 255), thickness=2):
    """
    Vẽ đường trimming và trả về:
        - trimming_point: tọa độ điểm cắt
        - perp: vector đơn vị vuông góc với bud (dùng để định hướng lưỡi dao robot)
    """
    direction = direction_vec / (np.linalg.norm(direction_vec) + 1e-6)
    cut_distance = bud_length * cut_ratio
    trimming_point = bud_center + direction * cut_distance

    # Vector vuông góc
    perp = np.array([-direction[1], direction[0]])  # đơn vị

    # Vẽ đường vuông góc tại trimming_point
    pt1 = (trimming_point - perp * 40).astype(int)
    pt2 = (trimming_point + perp * 40).astype(int)
    cv2.line(image, tuple(pt1), tuple(pt2), color, thickness)
    cv2.circle(image, tuple(trimming_point.astype(int)), 4, color, -1)

    return trimming_point, perp,pt1,pt2

def angle_between_vectors(v1, v2):
    v1 = v1 / (np.linalg.norm(v1) + 1e-6)
    v2 = v2 / (np.linalg.norm(v2) + 1e-6)
    dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
    return np.degrees(np.arccos(dot))

def detect_with_fallback(image, model_new, model_old):
    results = model_new(image)[0]
    bud_found = any(model_new.names[int(cls)] == "bud" for cls in results.obb.cls)
    if bud_found:
        return results, bud_found, model_new
    print("⚠️ Model mới không detect bud → thử model cũ.")
    results = model_old(image)[0]
    bud_found = any(model_old.names[int(cls)] == "bud" for cls in results.obb.cls)
    return results, bud_found, model_old


