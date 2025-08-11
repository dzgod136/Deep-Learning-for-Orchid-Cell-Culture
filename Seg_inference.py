# Case21.py
import cv2
import numpy as np
import matplotlib.pyplot as plt  # dùng để lấy bảng màu rõ ràng

def draw_segmentation_results(img, results, class_names):
    """
    Hiển thị kết quả segmentation từ YOLOv8 segmentation model.

    Args:
        img: Ảnh gốc (numpy array BGR).
        results: YOLOv8 inference result (model(img)[0]).
        class_names: model.names (dictionary hoặc list).
    
    Returns:
        img_out: Ảnh đã overlay mask + bbox + class.
    """
    img_out = img.copy()
    cmap = plt.get_cmap("tab20")  # bảng màu đẹp
    num_colors = 20

    for idx, mask_tensor in enumerate(results.masks.data):
        mask = mask_tensor.cpu().numpy().astype(np.uint8)

        # Màu khác nhau cho từng object
        color = np.array(cmap(idx % num_colors)[:3]) * 255
        color = color.astype(np.uint8)

        # Tạo mask màu overlay
        colored_mask = np.zeros_like(img_out)
        for c in range(3):
            colored_mask[:, :, c] = mask * color[c]
        img_out = cv2.addWeighted(img_out, 1.0, colored_mask, 0.4, 0)

        # Vẽ bbox
        box = results.boxes.xyxy[idx].cpu().numpy().astype(int)
        cls_id = int(results.boxes.cls[idx])
        class_name = class_names[cls_id] if cls_id in class_names else "bud_leaf"
        # cv2.rectangle(img_out, (box[0], box[1]), (box[2], box[3]), color.tolist(), 2)
        #cv2.putText(img_out, class_name, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color.tolist(), 2)

        # Vẽ tâm mask
        M = cv2.moments(mask)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.circle(img_out, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(img_out, f"({cx},{cy})", (cx + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    return img_out

def get_mask_centroid(mask):
    M = cv2.moments(mask)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy)

def connect_obbs_to_segments(img, results_seg, results_obb):
    img_out = img.copy()

    segment_contours = []
    segment_centers = []

    for mask_tensor in results_seg.masks.data:
        mask = mask_tensor.cpu().numpy().astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        center = get_mask_centroid(mask)
        if center:
            segment_contours.append(contour)
            segment_centers.append(center)

    obb_array = results_obb.obb.xyxyxyxy.cpu().numpy()

    for obb_points in obb_array:
        points = obb_points.reshape((4, 2)).astype(np.int32)
        cx = int(np.mean(points[:, 0]))
        cy = int(np.mean(points[:, 1]))
        obb_center = (cx, cy)

        best_dist = float("inf")
        best_center = None

        for contour, seg_center in zip(segment_contours, segment_centers):
            # Kiểm tra tâm OBB có nằm trong contour mask
            if cv2.pointPolygonTest(contour, obb_center, measureDist=False) >= 0:
                dist = np.linalg.norm(np.array(seg_center) - np.array(obb_center))
                if dist < best_dist:
                    best_dist = dist
                    best_center = seg_center

        # if best_center:
        #     cv2.line(img_out, best_center, obb_center, (0, 0, 0), 2, cv2.LINE_AA)

    return img_out

def tta_segmentation_inference_multiclass(model, image, class_ids):
    """
    Thực hiện TTA segmentation và trả về mask từng class (multi-class mask).
    Args:
        model: YOLOv8 segmentation model
        image: ảnh đầu vào (numpy array BGR)
        class_ids: list các class_id muốn lấy mask, ví dụ [0, 1]
    Returns:
        dict: {class_id: mask nhị phân (0-1) của từng class sau khi TTA}
    """
    h, w = image.shape[:2]
    masks_all = {cls_id: [] for cls_id in class_ids}

    def predict_and_unflip(img_aug, flip_type):
        result = model(img_aug)[0]
        if result.masks is None:
            return None
        mask_per_class = {cls_id: np.zeros((h, w), dtype=np.float32) for cls_id in class_ids}
        for idx, mask_tensor in enumerate(result.masks.data):
            mask = mask_tensor.cpu().numpy()
            if flip_type == 'h':
                mask = np.fliplr(mask)
            elif flip_type == 'v':
                mask = np.flipud(mask)
            elif flip_type == 'hv':
                mask = np.flipud(np.fliplr(mask))
            cls_id = int(result.boxes.cls[idx])
            if cls_id in class_ids:
                mask_per_class[cls_id] += mask.astype(np.float32)
        return mask_per_class

    # Augmentations: gốc, flip ngang, flip dọc, flip cả 2
    aug_types = [
        (image, None),
        (cv2.flip(image, 1), 'h'),
        (cv2.flip(image, 0), 'v'),
        (cv2.flip(image, -1), 'hv'),
    ]
    for img_aug, flip_type in aug_types:
        mask_per_class = predict_and_unflip(img_aug, flip_type)
        if mask_per_class is not None:
            for cls_id in class_ids:
                masks_all[cls_id].append(mask_per_class[cls_id])

    merged_masks = {}
    for cls_id in class_ids:
        merged_mask = np.mean(masks_all[cls_id], axis=0)
        merged_masks[cls_id] = (merged_mask > 0.5).astype(np.uint8)
    return merged_masks


def draw_global_darken_cut_at_centroid(
    image,
    darken_mask,
    bud_main_vec,
    bud_length=None,  # <--- thêm tham số mới
    offset_mm=0,
    pixel_per_mm=4,
    color=(0, 0, 255),
    thickness=2,
    offset_along='perp'
):
    mask_bin = (darken_mask > 0.5).astype(np.uint8)
    moments = cv2.moments(mask_bin)
    if moments["m00"] == 0:
        print("Không tìm thấy darken mask.")
        return None, None

    # Tính centroid (tâm)
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    centroid = np.array([cx, cy], dtype=np.float32)

    direction = bud_main_vec / (np.linalg.norm(bud_main_vec) + 1e-6)
    perp = np.array([-direction[1], direction[0]])
    length = max(image.shape[:2]) * 0.1

    # ===== Chọn hướng offset =====
    if offset_along == 'perp':
        direction_offset = direction
    else:  # mặc định 'perp'
        direction_offset = perp

    # ==== Tính offset theo bud_length nếu có ====
    if bud_length is not None:
        offset_px = bud_length * 0.3
    else:
        offset_px = offset_mm * pixel_per_mm

    trimming_point = centroid + direction_offset * offset_px

    pt1 = (trimming_point - perp * length).astype(int)
    pt2 = (trimming_point + perp * length).astype(int)
    #cv2.line(image, tuple(pt1), tuple(pt2), color, thickness)
    #cv2.circle(image, tuple(trimming_point.astype(int)), 4, color, -1)
    return trimming_point, perp,pt1,pt2