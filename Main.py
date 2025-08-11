import pyrealsense2 as rs
import cv2
import numpy as np
from ultralytics import YOLO
from Seg_inference import draw_segmentation_results, connect_obbs_to_segments, get_mask_centroid, tta_segmentation_inference_multiclass, draw_global_darken_cut_at_centroid
from OBB_inference import draw_obb_results, select_best_vector_from_longest_edges, draw_obb_four_directions, extract_roi_mask_from_segmentation, draw_shoot_trimming_line, angle_between_vectors, detect_with_fallback
from Robot_controller import Dobot_connection_control, convert_to_robot_coordinate, Dobot_pick_coordinate,Dobot_pick_from_pixel_depth
import json
import math
import DobotDllType as dType
import threading
import queue
import os

# ==== Load YOLOv8 Models ====

model_seg_new = YOLO(r"D:\demo-magician-python-64-master\demo-magician-python-64-master\best_seg.pt")
print(model_seg_new.names)
model_seg_old = YOLO(r"D:\Seg_branches_augment.v1i.yolov8\best_seg2.pt")
model_obb_new= YOLO(r"D:\Seg_branches_augment.v1i.yolov8\best_obb2.pt")
model_obb_old = YOLO(r"D:\Seg_branches_augment.v1i.yolov8\best_obb2.pt")

# ==== RealSense camera init ====
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)
align = rs.align(rs.stream.color)

# ==== Global variables ====
selected_pts = []
cropping = False
crop_ready = False
run_detection = False
paused = False
zoom_frame = None
frame = None
line_pts = {'pts': None}
darken_center = None
crop_only_mode = False
darken_cut_done = False
detect_hsv_crop_mode = False
bud_cut_done = False


def map_point_from_zoom_to_original(pt, M_inv):
    point = np.array([pt[0], pt[1], 1.0])
    mapped = M_inv @ point
    mapped /= mapped[2]
    return (mapped[0], mapped[1])


def detect_hsv_in_crop(frame, selected_pts):
    """
    Cắt ảnh theo selected_pts, xử lý HSV, vẽ tất cả contour hợp lệ và trả về center contour nhỏ nhất.
    """
    pts_src = np.array(selected_pts, dtype=np.float32)
    pts_dst = np.array([[0, 0], [640, 0], [640, 640], [0, 640]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts_src, pts_dst)
    zoom_frame = cv2.warpPerspective(frame, M, (640, 640))
    hsv_crop = cv2.cvtColor(zoom_frame, cv2.COLOR_BGR2HSV)

    # Trackbar HSV
    h_min = cv2.getTrackbarPos("H Min", "HSV Adjust")
    h_max = cv2.getTrackbarPos("H Max", "HSV Adjust")
    s_min = cv2.getTrackbarPos("S Min", "HSV Adjust")
    s_max = cv2.getTrackbarPos("S Max", "HSV Adjust")
    v_min = cv2.getTrackbarPos("V Min", "HSV Adjust")
    v_max = cv2.getTrackbarPos("V Max", "HSV Adjust")

    # Lưu cấu hình HSV
    hsv_config = {
        "H Min": h_min, "H Max": h_max,
        "S Min": s_min, "S Max": s_max,
        "V Min": v_min, "V Max": v_max
    }
    with open("hsv_config.json", "w") as f:
        json.dump(hsv_config, f)

    # Tạo mask và tìm contour
    lower = np.array([h_min, s_min, v_min])
    upper = np.array([h_max, s_max, v_max])
    mask = cv2.inRange(hsv_crop, lower, upper)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = float("inf")
    min_center = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100:
            continue

        # Vẽ tất cả contour hợp lệ
        cv2.drawContours(zoom_frame, [cnt], -1, (255, 0, 0), 2)

        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.circle(zoom_frame, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(zoom_frame, f"({cx},{cy})", (cx+5, cy-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)

            # So sánh để lấy contour nhỏ nhất
            if area < min_area:
                min_area = area
                min_center = (cx, cy)

    return zoom_frame, min_center



# ==== Mouse callback for selecting crop area ====
def click_and_crop(event, x, y, flags, param):
    global selected_pts, crop_ready

    if event == cv2.EVENT_LBUTTONDOWN and not crop_ready:
        if len(selected_pts) < 4:
            selected_pts.append((x, y))
            print(f"📌 Đã chọn điểm {len(selected_pts)}: {x}, {y}")

        if len(selected_pts) == 4:
            crop_ready = True
            print("✅ Đã chọn đủ 4 điểm. Sẵn sàng crop.")

# ==== Setup OpenCV window ====
cv2.namedWindow("Frame")
cv2.setMouseCallback("Frame", click_and_crop)
cv2.namedWindow("HSV Adjust")
cv2.createTrackbar("H Min", "HSV Adjust", 35, 179, lambda x: None)
cv2.createTrackbar("H Max", "HSV Adjust", 85, 179, lambda x: None)
cv2.createTrackbar("S Min", "HSV Adjust", 80, 255, lambda x: None)
cv2.createTrackbar("S Max", "HSV Adjust", 255, 255, lambda x: None)
cv2.createTrackbar("V Min", "HSV Adjust", 30, 255, lambda x: None)
cv2.createTrackbar("V Max", "HSV Adjust", 150, 255, lambda x: None)
# ==== Load HSV values from file if exists ====
if os.path.exists("hsv_config.json"):
    with open("hsv_config.json", "r") as f:
        hsv_config = json.load(f)
        cv2.setTrackbarPos("H Min", "HSV Adjust", hsv_config.get("H Min", 40))
        cv2.setTrackbarPos("H Max", "HSV Adjust", hsv_config.get("H Max", 80))
        cv2.setTrackbarPos("S Min", "HSV Adjust", hsv_config.get("S Min", 70))
        cv2.setTrackbarPos("S Max", "HSV Adjust", hsv_config.get("S Max", 255))
        cv2.setTrackbarPos("V Min", "HSV Adjust", hsv_config.get("V Min", 70))
        cv2.setTrackbarPos("V Max", "HSV Adjust", hsv_config.get("V Max", 255))
        print("✅ Đã load thông số HSV từ file hsv_config.json")



# ==== Init Dobot and queue thread ====
api = dType.load()
Dobot_connection_control(api)
task_queue = queue.Queue()
def robot_worker():
    while True:
        task = task_queue.get()
        if task is None:
            break
        x_robot, y_robot, angle_robot = task
        Dobot_pick_coordinate(api, x_robot, y_robot, angle_robot)
        task_queue.task_done()
threading.Thread(target=robot_worker, daemon=True).start()

# ==== Main loop ====
try:
    while True:
        if os.path.exists("robot_busy.flag"):
            cv2.imshow("Frame", frame if frame is not None else np.zeros((480, 640, 3), dtype=np.uint8))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        if not paused:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            intrin = depth_frame.profile.as_video_stream_profile().intrinsics
            frame = np.asanyarray(color_frame.get_data())
        if crop_ready and len(selected_pts) == 4 and crop_only_mode:
            if detect_hsv_crop_mode:
                # 👉 Chạy HSV detect và hiển thị
                zoom_frame = detect_hsv_in_crop(frame, selected_pts)
                cv2.imshow("HSV Crop", zoom_frame)
                key = cv2.waitKey(1)
                if key == ord('q'):
                    break  # ⚠️ Bắt buộc để hiển thị không bị đơ
            else:
                # 👉 Nếu không phải HSV thì chỉ crop như thường
                pts_src = np.array(selected_pts, dtype=np.float32)
                pts_dst = np.array([[0, 0], [640, 0], [640, 640], [0, 640]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(pts_src, pts_dst)
                zoom_frame = cv2.warpPerspective(frame, M, (640, 640))
                cv2.imshow("Frame", zoom_frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord('d'):
                    run_detection = True
                    crop_only_mode = False
                    detect_hsv_crop_mode = False  # Tắt HSV sau khi detect
                    print("➡️ Nhấn D: Detect/model lại trên vùng crop!")
                elif key == ord('q'):
                    break
            continue

        display = frame.copy()
        for pt in selected_pts:
            cv2.circle(display, pt, 4, (0, 255, 255), -1)

        # Nếu đủ 4 điểm thì vẽ khung và crop
        if crop_ready and len(selected_pts) == 4:
            pts_src = np.array(selected_pts, dtype=np.float32)
            pts_dst = np.array([[0, 0], [640, 0], [640, 640], [0, 640]], dtype=np.float32)

            # Perspective transform
            M = cv2.getPerspectiveTransform(pts_src, pts_dst)
            zoom_frame = cv2.warpPerspective(frame, M, (640, 640))

            display = zoom_frame.copy()
            #cv2.polylines(display, [pts_src.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)

            if run_detection:
                    results_seg = model_seg_new(zoom_frame)[0]
                    
                    #Chạy mô hình detect bud bằng OBB và mô hình segmentation để chạy TTA
                    # --- TTA segmentation cho cả 2 model ---
                    class_ids = [0, 1]  # ví dụ 0: bud, 1: darken
                    tta_masks_new = tta_segmentation_inference_multiclass(model_seg_new, zoom_frame, class_ids)
                    tta_masks_old = tta_segmentation_inference_multiclass(model_seg_old, zoom_frame, class_ids)

                    # Hợp nhất mask từng class nếu muốn (union 2 model)
                    bud_mask_tta = np.logical_or(tta_masks_new[0], tta_masks_old[0]).astype(np.uint8)
                    darken_mask_tta = np.logical_or(tta_masks_new[1], tta_masks_old[1]).astype(np.uint8)
                    # --- VẼ MASK TTA LÊN ẢNH ---
                    # Vẽ overlay
                    overlay = display.copy()
                    overlay[bud_mask_tta > 0] = [0, 255, 0]      # xanh lá: bud
                    overlay[darken_mask_tta > 0] = [0, 0, 255]   # đỏ: darken
                    display = cv2.addWeighted(display, 0.7, overlay, 0.3, 0)
                    results_obb, bud_found, model_used = detect_with_fallback(zoom_frame, model_obb_new, model_obb_old)
                    if bud_found:
                        for i in range(len(results_obb.obb)):
                            cls = int(results_obb.obb.cls[i])
                            name = model_used.names[cls]
                            if name == 'bud':
                                conf = results_obb.obb.conf[i].item()
                                xywhr = results_obb.obb.xywhr[i].cpu().numpy()
                                print(f"✅ OBB detect bud [{i}]: xywhr = {xywhr}, conf = {conf:.2f}")
                    
                    display = draw_segmentation_results(display, results_seg, model_seg_new.names)
                    display = draw_obb_results(display, results_obb, model_used.names, allowed_classes= [0])
                    display = connect_obbs_to_segments(display, results_seg, results_obb)
                    

                    segment_masks = []
                    segment_centers = []
                    darken_center = None

                    for idx, mask_tensor in enumerate(results_seg.masks.data):
                        mask = mask_tensor.cpu().numpy().astype(np.uint8)
                        center = get_mask_centroid(mask)

                        cls_id = int(results_seg.boxes.cls[idx])
                        cls_name = model_seg_new.names[cls_id]

                        if center:
                            segment_masks.append(mask)
                            segment_centers.append(center)

                            if cls_name == 'darken' and darken_center is None:
                                darken_center = center

                    allowed_obb_classes = [0]
                    list_direction_vectors = []
                    bud_centers = []

                    for i, obb in enumerate(results_obb.obb.xyxyxyxy):
                        cls_id = int(results_obb.obb.cls[i])
                        conf = results_obb.obb.conf[i]
                        if cls_id not in allowed_obb_classes:
                            continue  # Bỏ qua OBB không đúng class hoặc độ tin cậy thấp

                        obb_np = obb.cpu().numpy()
                        center_obb = results_obb.obb.xywhr[i].cpu().numpy()[:2]
                        center_obb = np.array(center_obb, dtype=np.float32)
                        bud_centers.append(center_obb)
                        print("So luong bud_center",len(bud_centers))

                        cx, cy = int(center_obb[0]), int(center_obb[1])
                        conf = results_obb.obb.conf[i]  # lấy độ tin cậy
                        label = f"{model_used.names[cls_id]} {conf:.2f}"
                        #cv2.putText(display, label, (cx, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                        for mask, center_mask in zip(segment_masks, segment_centers):
                            cx, cy = int(center_obb[0]), int(center_obb[1])
                            if 0 <= cx < mask.shape[1] and 0 <= cy < mask.shape[0] and mask[cy, cx]:
                                vec, angle, mid = select_best_vector_from_longest_edges(
                                    center_mask, obb_np, center_obb, img_debug=display
                                )
                                list_direction_vectors.append(vec)

                                mid = tuple(np.round(mid).astype(int))
                                cv2.arrowedLine(display, tuple(center_obb.astype(int)), mid, (0, 255, 255), 2, tipLength=0.1)
                        
                        obb_np = results_obb.obb.xyxyxyxy[0].cpu().numpy()  # (8,) → 4 điểm
                        main_vec = list_direction_vectors[0]
                        for idx, mask_tensor in enumerate(results_seg.masks.data):
                            cls_id = int(results_seg.boxes.cls[idx])
                            if model_seg_new.names[cls_id] == 'darken':
                                darken_mask = mask_tensor.cpu().numpy()
                                
                                
                                
                                # trimming_point_dark, perp_dark = draw_global_darken_cut_at_centroid(display, darken_mask_tta, main_vec, offset_mm=3, pixel_per_mm=4, thickness=4)
#                                 trimming_point_dark, perp_dark = draw_global_darken_cut_at_centroid(
#     display, darken_mask_tta, main_vec, bud_length=bud_length,
#     color=(0, 0, 255), thickness=2
                            break
                        
                        for i, (center_obb, vec) in enumerate(zip(bud_centers, list_direction_vectors)):
                            obb_np = results_obb.obb.xyxyxyxy[i].cpu().numpy()
                            obb_pts = obb_np.reshape((4, 2)).astype(np.float32)
                            edge_lengths = [np.linalg.norm(obb_pts[j] - obb_pts[(j + 1) % 4]) for j in range(4)]
                            bud_length = max(edge_lengths)

                            trimming_point_dark, perp_dark, pt1_zoom, pt2_zoom = draw_global_darken_cut_at_centroid(display, darken_mask_tta, main_vec, bud_length=bud_length,color=(0, 0, 255), thickness=2)
                            if trimming_point_dark is not None and perp_dark is not None: 
                                pts_src = np.array(selected_pts, dtype=np.float32)
                                pts_dst = np.array([[0, 0], [640, 0], [640, 640], [0, 640]], dtype=np.float32)
                                M = cv2.getPerspectiveTransform(pts_src, pts_dst)
                                M_inv = np.linalg.inv(M)
                                pt_on_frame_dark = map_point_from_zoom_to_original(trimming_point_dark, M_inv)
                                pt_on_frame_dark = (int(round(pt_on_frame_dark[0])), int(round(pt_on_frame_dark[1])))
                                frames = pipeline.wait_for_frames()
                                aligned_frames = align.process(frames)
                                depth_frame = aligned_frames.get_depth_frame()
                                intrin = depth_frame.profile.as_video_stream_profile().intrinsics
                                distance_dark = depth_frame.get_distance(pt_on_frame_dark[0], pt_on_frame_dark[1])

                            
                                pt1_orig = map_point_from_zoom_to_original(pt1_zoom, M_inv)
                                pt2_orig = map_point_from_zoom_to_original(pt2_zoom, M_inv)

                                pt1_orig = tuple(np.round(pt1_orig).astype(int))
                                pt2_orig = tuple(np.round(pt2_orig).astype(int))
                                if len(bud_centers) < 2:
                                    cv2.line(frame, pt1_orig, pt2_orig, (0, 0, 255), 2)  # Vẽ lên ảnh gốc

                                if 0 < distance_dark <= 2.0:
                                    X, Y, Z = rs.rs2_deproject_pixel_to_point(intrin, list(pt_on_frame_dark), distance_dark)
                                    perp_dark_robot = np.array([perp_dark[1], -perp_dark[0]])  # Xoay vuông góc theo hệ robot
                                    angle_deg_dark = np.degrees(np.arctan2(perp_dark_robot[1], perp_dark_robot[0]))
                                    angle_deg_dark = ((angle_deg_dark + 180) % 360) - 180
                                    if angle_deg_dark > 90:
                                        angle_deg_dark -= 180
                                    elif angle_deg_dark < -90:
                                        angle_deg_dark += 180

                                    x_robot_dark, y_robot_dark, angle_robot_dark = convert_to_robot_coordinate(
                                        X * 1000 + 1, Y * 1000 - 15, Z * 1000, angle_deg_dark)
                            trimming_point, perp, pt1_bud_zoom, pt2_bud_zoom = draw_shoot_trimming_line(display, center_obb, vec, bud_length=bud_length, cut_ratio=0.4, thickness=2)
                            pts_src = np.array(selected_pts, dtype=np.float32)
                            pts_dst = np.array([[0, 0], [640, 0], [640, 640], [0, 640]], dtype=np.float32)
                            M = cv2.getPerspectiveTransform(pts_src, pts_dst)
                            M_inv = np.linalg.inv(M)
                            pt_on_frame = map_point_from_zoom_to_original(trimming_point, M_inv)
                            pt_on_frame = (int(round(pt_on_frame[0])), int(round(pt_on_frame[1])))

                            frames = pipeline.wait_for_frames()
                            aligned_frames = align.process(frames)
                            depth_frame = aligned_frames.get_depth_frame()
                            intrin = depth_frame.profile.as_video_stream_profile().intrinsics
                            distance_obb = depth_frame.get_distance(pt_on_frame[0], pt_on_frame[1])
                            pt1_bud_orig = map_point_from_zoom_to_original(pt1_bud_zoom, M_inv)
                            pt2_bud_orig = map_point_from_zoom_to_original(pt2_bud_zoom, M_inv)
                            pt1_bud_orig = tuple(np.round(pt1_bud_orig).astype(int))
                            pt2_bud_orig = tuple(np.round(pt2_bud_orig).astype(int))
                            cv2.line(frame, pt1_bud_orig, pt2_bud_orig, (0, 255, 255), 2)  # Vàng cho bud

                            
                        
                            if 0 < distance_obb <= 2.0:
                                X, Y, Z = rs.rs2_deproject_pixel_to_point(intrin, list(pt_on_frame), distance_obb)
                                perp_bud_robot = np.array([perp[1], -perp[0]])
                                angle_deg_bud = np.degrees(np.arctan2(perp_bud_robot[1], perp_bud_robot[0]))
                                angle_deg_bud = ((angle_deg_bud + 180) % 360) - 180
                                if angle_deg_bud > 90:
                                    angle_deg_bud -= 180
                                elif angle_deg_bud < -90:
                                    angle_deg_bud += 180

                                x_robot_bud, y_robot_bud, angle_robot_bud = convert_to_robot_coordinate(
                                    X * 1000 + 1, Y * 1000 - 15, Z * 1000, angle_deg_bud
                                )
                                



                    if len(bud_centers) >= 2:
                        bud1_center = bud_centers[0]
                        bud2_center = bud_centers[1]

                        # Tính vector chính giữa 2 bud
                        v = bud2_center - bud1_center
                        v_unit = v / (np.linalg.norm(v) + 1e-6)
                        

                        # Góc giữa vector bud và trục Ox
                        angle = angle_between_vectors(v_unit, np.array([1, 0]))
                        print(f"🔄 Góc giữa 2 bud và trục Ox: {angle:.2f}°")

                        # Nếu hai bud không quá lệch (thẳng hàng)
                        if angle < 120:
                            
                            # Vẽ đường nối 2 bud
                            pt1 = tuple(bud1_center.astype(int))
                            pt2 = tuple(bud2_center.astype(int))
                            #cv2.line(display, pt1, pt2, (0, 255, 255), 2)

                            # Vẽ vector vuông góc (không cần dùng nếu chỉ để tham khảo)
                            v_perp = np.array([-v[1], v[0]])
                            v_perp_unit = v_perp / (np.linalg.norm(v_perp) + 1e-6) * 50

                            # Trung điểm giữa 2 bud
                            mid_center = (bud1_center + bud2_center) / 2

                            # Nếu có darken (điểm nối cắt)
                            if darken_center is not None:
                                # Vẽ đường đỏ từ midpoint đến darken
                                pt1 = tuple(mid_center.astype(int))
                                pt2 = tuple(np.round(darken_center).astype(int))
                                cv2.line(display, pt1, pt2, (255, 0, 0), 2)

                                # Chuyển điểm sang frame gốc
                                pts_src = np.array(selected_pts, dtype=np.float32)
                                pts_dst = np.array([[0, 0], [640, 0], [640, 640], [0, 640]], dtype=np.float32)
                                M = cv2.getPerspectiveTransform(pts_src, pts_dst)
                                M_inv = np.linalg.inv(M)
                                pt1_orig = map_point_from_zoom_to_original(mid_center, M_inv)
                                pt2_orig = map_point_from_zoom_to_original(darken_center, M_inv)
                                pt1_orig = tuple(np.round(pt1_orig).astype(int))
                                pt2_orig = tuple(np.round(pt2_orig).astype(int))

                                # Vẽ đường đỏ lên ảnh gốc
                                cv2.line(frame, pt1_orig, pt2_orig, (255, 0, 0), 2)

                                frames = pipeline.wait_for_frames()
                                aligned_frames = align.process(frames)
                                depth_frame = aligned_frames.get_depth_frame()
                                intrin = depth_frame.profile.as_video_stream_profile().intrinsics

                                depth = depth_frame.get_distance(pt1_orig[0], pt1_orig[1])
                                print(f"📏 Điểm cắt = {pt1_orig}, depth = {depth:.3f} m")

                                if 0 < depth <= 2.0:
                                    # Tính vector xoay dao
                                    vec = np.array(pt2_orig) - np.array(pt1_orig)
                                    perp = vec / (np.linalg.norm(vec) + 1e-6)
                                    perp_robot = np.array([perp[1], -perp[0]])
                                    angle_robot_dark = np.degrees(np.arctan2(perp_robot[1], perp_robot[0]))
                                    angle_robot_dark = ((angle_robot_dark + 180) % 360) - 180
                                    if angle_robot_dark > 90:
                                        angle_robot_dark -= 180
                                    elif angle_robot_dark < -90:
                                        angle_robot_dark += 180

                                    # Chuyển sang tọa độ robot
                                    X, Y, Z = rs.rs2_deproject_pixel_to_point(intrin, list(pt1_orig), depth)
                                    x_robot_dark, y_robot_dark, angle_robot_dark = convert_to_robot_coordinate(
                                        X * 1000 + 1, Y * 1000 - 15, Z * 1000, angle_robot_dark
                                    )

                                    print(f"🤖 Gửi cho robot: x = {x_robot_dark:.1f}, y = {y_robot_dark:.1f}, góc = {angle_robot_dark:.1f}")
                                else:
                                    print("⚠️ Không lấy được depth hợp lệ.")

                                # Tạo ROI để debug / xử lý thêm
                                center = mid_center.astype(np.float32)
                                roi_length = np.linalg.norm(vec) + 30
                                roi_height = 70
                                roi_box = (tuple(center), (roi_length, roi_height), angle_robot_dark)
                                # # Crop ROI đã xoay
                                # rot_mat = cv2.getRotationMatrix2D(tuple(center), adjusted_angle, 1.0)
                                # img_rotated = cv2.warpAffine(zoom_frame, rot_mat, (zoom_frame.shape[1], zoom_frame.shape[0]))
                                # x, y = int(center[0] - roi_length / 2), int(center[1] - roi_height / 2)
                                # roi_crop = img_rotated[y:y + int(roi_height), x:x + int(roi_length)]

                                # # Resize
                                # roi_crop = cv2.resize(roi_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

                                # # Mask kết hợp Seg + HSV
                                # tta_mask_resized = cv2.resize(results_seg, (roi_crop.shape[1], roi_crop.shape[0]), interpolation=cv2.INTER_NEAREST)
                                # mask_seg_roi = tta_mask_resized
                                # roi_hsv = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2HSV)
                                # mask_hsv = cv2.inRange(roi_hsv, (0, 0, 0), (180, 255, 150))
                                # mask_combined = cv2.bitwise_and(mask_seg_roi, mask_hsv)
                                # kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                                # mask_combined = cv2.morphologyEx(mask_combined, cv2.MORPH_OPEN, kernel)
                                # mask_combined = cv2.morphologyEx(mask_combined, cv2.MORPH_CLOSE, kernel)
                                # # Tìm lowest point bằng Canny + contour
                                # edges = cv2.Canny(mask_combined, 50, 150)
                                # contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                                # if contours:
                                #     longest = max(contours, key=lambda c: cv2.arcLength(c, closed=False))

                                #     lowest = max(longest, key=lambda pt: pt[0][1])
                                #     lowest = tuple(lowest[0])

                                #     # Convert lowest về zoom_frame
                                #     x_roi = lowest[0] / 2.0 + (center[0] - roi_length / 2)
                                #     y_roi = lowest[1] / 2.0 + (center[1] - roi_height / 2)
                                #     pt_rot = np.array([x_roi, y_roi, 1.0])
                                #     inv_rot = cv2.invertAffineTransform(rot_mat)
                                #     lowest_global = inv_rot @ pt_rot
                                #     lowest_global = np.array(lowest_global[:2])

                                #     # Vẽ đường cam: đi qua darken_center, song song với midpoint → lowest
                                #     vec_dir = lowest_global - mid_center
                                #     unit_vec = vec_dir / (np.linalg.norm(vec_dir) + 1e-6)
                                #     p1 = darken_center - unit_vec * 50
                                #     p2 = darken_center + unit_vec * 50

                                #     cv2.line(display, tuple(p1.astype(int)), tuple(p2.astype(int)), (0, 165, 255), 2)
                                #     cv2.circle(display, tuple(np.array(darken_center, dtype=int)), 4, (0, 165, 255), -1)
                                    

        cv2.imshow("Frame", display)
        cv2.imshow('Frame_goc', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d') and crop_ready:
            run_detection = True
            crop_rect = selected_pts.copy()  # ✅ lưu lại 4 điểm để dùng sau

        elif key == ord('r'):
            selected_pts = []
            crop_ready = False
            run_detection = False
            paused = False
        elif key == ord('j'):
#     # Chỉ cho phép cắt darken 1 lần trên mỗi vùng crop!
            if darken_cut_done and len(bud_centers) < 2:
                print("✅ Đã cắt darken trước đó. Chuyển sang cắt BUD...")
            elif darken_center is not None and len(bud_centers) < 2 and not darken_cut_done:
                print("🔪 Đã phát hiện darken. Robot sẽ cắt darken trước...")
                Dobot_pick_coordinate(api, x_robot_dark - 10, y_robot_dark, angle_robot_dark)
                darken_cut_done = True
                crop_only_mode = True
                
                paused = False
                  # hoặc tiếp tục if muốn cho cắt bud ngay sau đó
        elif key == ord('k'):
            if 'x_robot_bud' in locals():
                print("🔪 Cắt BUD...")
                Dobot_pick_coordinate(api, x_robot_bud - 5, y_robot_bud, angle_robot_bud + 20)
                run_detection = False
                detect_hsv_crop_mode = False
                print("🛑 Dừng detect sau khi cắt BUD.")
            else:
                print("❌ Không tìm thấy BUD để cắt.")

        elif key == ord('l'):
            if crop_ready and len(selected_pts) == 4 and frame is not None:
                
                print("🟢 Đã thực hiện detect HSV trên vùng crop.")
                # ▶️ Thực hiện detect và hút vật HSV nhỏ nhất luôn
                zoom_frame, hsv_center = detect_hsv_in_crop(frame, selected_pts)
                if zoom_frame is not None:
                    cv2.imshow("HSV Crop", zoom_frame)
                    cv2.waitKey(1)

                if hsv_center is not None:
                    # Mapping từ crop về ảnh gốc
                    pts_src = np.array(selected_pts, dtype=np.float32)
                    pts_dst = np.array([[0, 0], [640, 0], [640, 640], [0, 640]], dtype=np.float32)
                    M = cv2.getPerspectiveTransform(pts_src, pts_dst)
                    M_inv = np.linalg.inv(M)
                    pt_on_frame = map_point_from_zoom_to_original(hsv_center, M_inv)
                    pt_on_frame = (int(round(pt_on_frame[0])), int(round(pt_on_frame[1])))

                    # Lấy depth
                    frames = pipeline.wait_for_frames()
                    aligned_frames = align.process(frames)
                    depth_frame = aligned_frames.get_depth_frame()
                    intrin = depth_frame.profile.as_video_stream_profile().intrinsics
                    depth = depth_frame.get_distance(pt_on_frame[0], pt_on_frame[1])

                    print(f"🎯 HSV Center = {pt_on_frame}, depth = {depth:.3f} m")

                    if depth > 0 and depth < 2.0:
                        Dobot_pick_from_pixel_depth(api, pt_on_frame[0], pt_on_frame[1], depth, intrin)
                        
                    else:
                        print("⚠️ Không lấy được depth hợp lệ.")
                else:
                    print("❌ Không tìm thấy contour HSV phù hợp.")
            crop_only_mode = True
            detect_hsv_crop_mode = False
            run_detection = False

        elif key == ord('b'):
            if 'x_robot_dark' in locals() and len(bud_centers) >= 2:
                print("🤖 Thực hiện cắt DARKEN...")
                Dobot_pick_coordinate(api, x_robot_dark -2 , y_robot_dark, angle_robot_dark)
                
            else:
                print("❌ Chưa có thông tin vị trí robot darken.")
                    
            crop_only_mode = True
            detect_hsv_crop_mode = False
      
             #     mid_crop = ((bud_centers[0] + bud_centers[1]) / 2).astype(int)

            #     # ✅ Dùng lại crop_rect đã lưu khi nhấn 'd'
            #     if 'crop_rect' not in globals():
            #         print("❌ Chưa có crop_rect từ detection. Hãy nhấn 'd' sau khi crop.")
            #         continue

            #     x1, y1, x2, y2 = crop_rect
            #     crop_w = x2 - x1
            #     crop_h = y2 - y1

            #     # ✅ Scale ngược từ zoom_frame (640x480) → crop gốc
            #     scale_x = crop_w / 640
            #     scale_y = crop_h / 640
            #     mid_in_crop = np.array([
            #         int(mid_crop[0] * scale_x),
            #         int(mid_crop[1] * scale_y)
            #     ])

            #     # ✅ Chuyển từ crop → ảnh gốc
            #     mid_px = mid_in_crop + np.array([x1, y1])
            #     mid_px[0] = np.clip(mid_px[0], 0, 639)
            #     mid_px[1] = np.clip(mid_px[1], 0, 639)
                
            #     # Tâm darken trong ảnh zoom (640x480)
            #     darken_center_zoom = np.array(darken_center, dtype=np.float32)

            #     # Scale ngược từ zoom → crop gốc
            #     darken_in_crop = np.array([
            #         int(darken_center_zoom[0] * scale_x),
            #         int(darken_center_zoom[1] * scale_y)
            #     ])

            #     # Chuyển từ crop → ảnh gốc
            #     darken_px = darken_in_crop + np.array([x1, y1])
            #     darken_px[0] = np.clip(darken_px[0], 0, 639)
            #     darken_px[1] = np.clip(darken_px[1], 0, 639)  # chú ý: y tối đa là 479

            #     # 🔍 Vẽ điểm trung điểm để xác nhận
            #     cv2.circle(frame, tuple(darken_px), 4, (0, 0, 255), -1)
            #     cv2.imshow("Check mid_px", frame)
            #     cv2.waitKey(100)

            #     # ✅ Tính góc giữa 2 bud (trong crop)
            #     vec_red_cam = np.array(mid_center) - np.array(darken_center)

            #     # Chuyển sang hệ robot (quay -90 độ)
            #     vec_red_robot = np.array([vec_red_cam[1], -vec_red_cam[0]])

            #     # Tính góc trong hệ robot
            #     angle_rad = np.arctan2(vec_red_robot[1], vec_red_robot[0])
            #     angle_deg = np.degrees(angle_rad)

            #     # Chuẩn hóa
            #     angle_deg = ((angle_deg + 180) % 360) - 180
            #     if angle_deg > 90:
            #         angle_deg -= 180
            #     elif angle_deg < -90:
            #         angle_deg += 180



            #     # Chuẩn hóa về [-90, 90] để robot không xoay quá
            #     angle_deg = ((angle_deg + 180) % 360) - 180
            #     if angle_deg > 90:
            #         angle_deg -= 180
            #     elif angle_deg < -90:
            #         angle_deg += 180

            # # ✅ Lấy aligned depth
            #     frames = pipeline.wait_for_frames()
            #     aligned_frames = align.process(frames)
            #     depth_frame = aligned_frames.get_depth_frame()
            #     intrin = depth_frame.profile.as_video_stream_profile().intrinsics

            #     distance = depth_frame.get_distance(int(darken_px[0]), int(darken_px[1]))

            #     if distance == 0 or distance > 2.0:
            #         print(f"⚠️ Độ sâu không hợp lệ: {distance:.3f}m tại {mid_px}")
            #         continue

            #     X, Y, Z = rs.rs2_deproject_pixel_to_point(intrin, darken_px.tolist(), distance)
            #     print(f"📸 CAMERA tọa độ: X = {X:.3f} m, Y = {Y:.3f} m, Z = {Z:.3f} m")

            #     # ✅ Chuyển sang tọa độ robot
                
            #     x_robot, y_robot, angle_robot = convert_to_robot_coordinate(X * 1000 + 4 , Y * 1000 - 13.05, Z * 1000, angle_deg)
                
            #     Dobot_pick_coordinate(api, x_robot, y_robot, angle_robot)  # ❗ gọi trực tiếp (blocking)

            #     print(f"🤖 Robot tọa độ: x = {x_robot:.1f}, y = {y_robot:.1f}, góc = {angle_robot:.1f}")

            #     run_detection = True
            #     paused = False


finally:
    task_queue.put(None)
    pipeline.stop()
    cv2.destroyAllWindows()
    dType.DisconnectDobot(api)


