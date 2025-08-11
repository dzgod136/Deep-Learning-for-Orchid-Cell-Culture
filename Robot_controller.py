import numpy as np
import DobotDllType as dType
import pyrealsense2 as rs

def Dobot_connection_control(api, port="COM3", baudrate=115200):
    """
    Kết nối robot Dobot và cấu hình các tham số cơ bản.
    """
    CON_STR = {
        dType.DobotConnect.DobotConnect_NoError: "DobotConnect_NoError",
        dType.DobotConnect.DobotConnect_NotFound: "DobotConnect_NotFound",
        dType.DobotConnect.DobotConnect_Occupied: "DobotConnect_Occupied"
    }
    state = dType.ConnectDobot(api, port, baudrate)[0]
    print("Connect status:", CON_STR[state])
    if state == dType.DobotConnect.DobotConnect_NoError:
        dType.SetQueuedCmdClear(api)
        dType.SetHOMEParams(api, 200, 0, 100, 0, 0)
        dType.SetPTPCommonParams(api, 100, 50, 0)
        dType.SetEndEffectorType(api, 0, 1)
        dType.SetEndEffectorParams(api, 60, 0, -60, 0)
        dType.SetHOMECmd(api, 0, 1)
        dType.SetQueuedCmdStartExec(api)
    else:
        print("❌ Không kết nối được Dobot!")
        exit()


def convert_to_robot_coordinate(x, y, z, angle):
    """
    Chuyển tọa độ từ hệ camera sang hệ robot.
    """
    M1 = np.array([[1, 0, 0, 68], [0, 1, 0, -302], [0, 0, 1, 282], [0, 0, 0, 1]])
    M2 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    M3 = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    point = np.array([x, y, z, 1])
    new_point = np.linalg.inv(M1 @ M2 @ M3) @ point
    return new_point[0], new_point[1], -angle if angle is not None else 0


def Dobot_pick_coordinate(api, x, y, angle):
    """
    Di chuyển robot đến vị trí (x, y) và thực hiện chuỗi hành động gắp vật.
    """
    z_up = 100
    z_down = -10
    z_down_2 = z_down + 2
    x_off_set = 3
    y_off_set = 3
    print("🤖 Gắp tại:", x, y, "góc:", angle)

    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x - x_off_set , y - y_off_set, z_up, angle, isQueued=1)
    # dType.SetEndEffectorGripper(api, 1, 0, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x, y, z_down, angle, isQueued=1)
    # dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x - 10, y - 15, z_down, angle, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x, y, z_down_2, angle, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x - 15, y - 15, z_down_2, angle, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x, y, z_down, angle, isQueued=1)
    
    # dType.SetEndEffectorGripper(api, 1, 1, isQueued=1)
    dType.SetWAITCmd(api, 1000, isQueued=1)
    # dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x, y, z_down_2, angle, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x, y, z_up, 0, isQueued=1)
    # dType.SetEndEffectorGripper(api, 1, 0, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, 200, 0, z_up, 0, isQueued=1)

    lastIndex = dType.SetWAITCmd(api, 500, isQueued=1)[0]
    while dType.GetQueuedCmdCurrentIndex(api)[0] < lastIndex:
        dType.dSleep(100)

def Dobot_pick_from_pixel_depth(api, u, v, depth, intrinsics, angle_deg=0):
    """
    Nhận tọa độ pixel (u, v) + depth (m), chuyển đổi sang hệ tọa độ robot và hút vật.
    """
    if depth == 0 or depth > 2.0:
        print("⚠️ Depth không hợp lệ:", depth)
        return

    # B1: deproject pixel -> tọa độ điểm thực trong camera (m)
    X, Y, Z = rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], depth)

    # B2: đổi sang mm (camera -> robot)
    x_mm = X * 1000 + 1
    y_mm = Y * 1000 - 15
    z_mm = Z * 1000
    x_robot, y_robot, angle_robot = convert_to_robot_coordinate(x_mm, y_mm, z_mm, angle_deg)

    # B3: điều khiển robot
    print(f"🟢 Gắp tại pixel ({u},{v}), depth={depth:.3f} m → robot ({x_robot:.1f}, {y_robot:.1f})")
    Dobot_suck_coordinate(api, x_robot, y_robot, angle_robot)

def Dobot_suck_coordinate(api, x, y, angle):
    """
    Di chuyển robot đến vị trí (x, y) và thực hiện chuỗi hành động gắp vật.
    """
    z_up = 100
    z_down = -10
    z_down_2 = z_down + 10
    x_off_set = 1
    y_off_set = 5
    print("🤖 Gắp tại:", x, y, "góc:", angle)

    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x - x_off_set , y - y_off_set, z_up, angle, isQueued=1)
    # dType.SetEndEffectorGripper(api, 1, 0, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x - x_off_set, y - y_off_set, z_down, angle, isQueued=1)
    dType.SetEndEffectorSuctionCup(api, 1, 1, isQueued=1)
    dType.SetWAITCmd(api, 1000, isQueued=1)
    # dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x - 10, y - 15, z_down, angle, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x, y, z_up, angle, isQueued=1)
    dType.SetWAITCmd(api, 1000, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, 200, -220, z_up, angle, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, 200, -220, z_down_2, angle, isQueued=1)
    dType.SetEndEffectorSuctionCup(api, 1, 0, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, 200, -190, z_down_2, angle, isQueued=1)
    
    
    dType.SetWAITCmd(api, 500, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, 200, -220, z_up, angle, isQueued=1)
    dType.SetEndEffectorSuctionCup(api, 1, 0, isQueued=1)
    
    # dType.SetEndEffectorGripper(api, 1, 1, isQueued=1)
    
    # dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x, y, z_down_2, angle, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, x, y, z_up, 0, isQueued=1)
    # dType.SetEndEffectorGripper(api, 1, 0, isQueued=1)
    dType.SetPTPCmd(api, dType.PTPMode.PTPMOVLXYZMode, 200, 0, z_up, 0, isQueued=1)

    lastIndex = dType.SetWAITCmd(api, 500, isQueued=1)[0]
    while dType.GetQueuedCmdCurrentIndex(api)[0] < lastIndex:
        dType.dSleep(100)

