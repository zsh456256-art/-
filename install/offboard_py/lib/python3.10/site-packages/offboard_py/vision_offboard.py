# Copyright 2024 Pro-Drone.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleOdometry,
    VehicleStatus,
    VehicleLandDetected,
)
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
import math
from enum import Enum

# 辅助函数：使用四元数旋转向量
def rotate_vector_by_quaternion(v, q):
    """
    通过四元数 q 旋转向量 v。
    q 的格式应为 [w, x, y, z] (px4_msgs 约定)。
    v 的格式应为 numpy 数组 [x, y, z]。
    """
    w, x, y, z = q
    q_vec = np.array([x, y, z])
    t = 2.0 * np.cross(q_vec, v)
    v_rotated = v + w * t + np.cross(q_vec, t)
    return v_rotated

# 定义有限状态机（FSM）的状态
class FSM(Enum):
    INIT = 0          # 初始化
    ARMING = 1        # 解锁
    TAKEOFF = 2       # 起飞
    SEARCH = 3        # 搜索目标
    GO_TO_TARGET = 4  # 飞向目标
    LANDING = 5       # 降落
    DISARMING = 6     # 上锁

class VisionOffboardControl(Node):
    """
    该节点用于在 Offboard 模式下通过视觉寻找目标并控制 PX4 无人机。
    """

    def __init__(self):
        super().__init__('vision_offboard_control')

        # -----------------------------
        # 可调参数（小白常用：直接改这里）
        # -----------------------------
        # NED 坐标系：Z 轴向下为正；因此 “向上飞 8m” 的目标 Z 是 -8
        self.takeoff_height = -8.0

        # Gazebo depth_camera 模型里 gazebo_ros_camera 插件发布的话题（见 depth_camera/model.sdf）
        self.camera_image_topic = '/camera/color/image_raw'
        self.camera_info_topic = '/camera/rgb_camera/camera_info'

        # 视觉检测阈值（HSV）
        self.hsv_lower_green = np.array([35, 100, 100])
        self.hsv_upper_green = np.array([85, 255, 255])

        # 认为“真的找到目标”的连续帧数（防止误检）
        self.target_confirm_frames = 4

        # 对准目标后允许的水平误差（米）
        self.align_tolerance_m = 0.25

        # 视觉伺服相关：希望绿色圆心落在图像中心附近
        # 视差允许的像素误差（越小越“苛刻”）
        self.visual_center_tolerance_px = 20
        # 图像误差 -> 平面移动的“速度系数”（m/s）
        self.visual_servo_gain = 1.0

        # 精准下降阶段的下降速度（m/s，NED 的 z 会从负数逐步增加到 0）
        self.landing_descent_rate = 0.4

        # -----------------------------
        # 相机坐标系 -> 机体坐标系（FRD）旋转
        # -----------------------------
        # Gazebo 中的相机是“朝下”的；我们用一个简单、可解释的默认映射：
        # - 相机光轴 z_cam（前方）≈ 机体 z_body（向下）
        # - 相机 x_cam（向右）≈ 机体 y_body（向右）
        # - 相机 y_cam（向下）≈ 机体 -x_body（向后）
        # => [x_body, y_body, z_body]^T = R_bc * [x_cam, y_cam, z_cam]^T
        self.R_bc = np.array([
            [0.0, -1.0, 0.0],
            [1.0,  0.0, 0.0],
            [0.0,  0.0, 1.0],
        ], dtype=float)

        # 配置 QoS 策略
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # --- 创建发布者 ---
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)

        # --- 创建订阅者 ---
        self.vehicle_odometry_subscriber = self.create_subscription(
            VehicleOdometry, '/fmu/out/vehicle_odometry', self.vehicle_odometry_callback, qos_profile)
        self.vehicle_status_subscriber = self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status', self.vehicle_status_callback, qos_profile)
        self.vehicle_land_detected_subscriber = self.create_subscription(
            VehicleLandDetected, '/fmu/out/vehicle_land_detected', self.vehicle_land_detected_callback, qos_profile)

        # 相机信息/图像：使用 Gazebo 插件实际发布的 topic
        self.camera_info_subscriber = self.create_subscription(
            CameraInfo, self.camera_info_topic, self.camera_info_callback, 10)
        self.image_subscriber = self.create_subscription(
            Image, self.camera_image_topic, self.image_callback, 10)

        # --- 状态机与定时器 ---
        self.state = FSM.INIT
        self.offboard_setpoint_counter = 0
        self.timer_period = 0.02  # 50Hz 主循环
        self.timer = self.create_timer(self.timer_period, self.fsm_run)
        self.offboard_warmup_ticks = int(1.0 / self.timer_period)  # 至少持续发送 1 秒 setpoint

        # 指令节流：避免一口气疯狂发 mode/arm/land
        self._last_cmd_sent_ns = 0
        self._cmd_min_interval_ns = int(0.3 * 1e9)  # 0.3s

        # --- 无人机与目标状态 ---
        self.vehicle_pos = np.array([0.0, 0.0, 0.0])
        self.vehicle_vel = np.array([0.0, 0.0, 0.0])
        self.vehicle_q = np.array([1.0, 0.0, 0.0, 0.0]) # w, x, y, z
        self.nav_state = None
        self.arming_state = None
        self.pre_flight_checks_pass = False
        self.is_landed = None

        self.target_pos = np.array([0.0, 0.0, self.takeoff_height])
        self.target_vel = np.array([0.0, 0.0, 0.0])
        self.target_yaw = 0.0

        # --- 视觉处理 ---
        self.cv_bridge = CvBridge()
        self.camera_intrinsics = None
        self.latest_image = None
        self.target_pixel_pos = None
        self.target_found = False
        self.target_world_pos = None
        self._target_found_streak = 0
        self._aligned_streak = 0

        # --- 搜索逻辑 ---
        self.search_waypoints_offsets = []
        self.search_origin_xy = None
        self.current_waypoint_index = 0
        self.generate_search_path()

    def generate_search_path(self):
        """生成一个“回”字形的扩展搜索路径。"""
        self.get_logger().info("正在生成搜索路径...")
        side_length = 5.0  # 初始边长
        increment = 5.0    # 每次扩展增加的边长
        num_expansions = 4 # 扩展圈数
        current_offset = np.array([0.0, 0.0, 0.0])
        self.search_waypoints_offsets.append(current_offset.copy())

        for i in range(1, num_expansions + 1):
            # 向北飞
            current_offset[0] += side_length
            self.search_waypoints_offsets.append(current_offset.copy())
            # 向东飞
            current_offset[1] += side_length
            self.search_waypoints_offsets.append(current_offset.copy())
            
            side_length += increment
            # 向南飞
            current_offset[0] -= side_length
            self.search_waypoints_offsets.append(current_offset.copy())
            # 向西飞
            current_offset[1] -= side_length
            self.search_waypoints_offsets.append(current_offset.copy())
            side_length += increment

        self.get_logger().info(f"已生成 {len(self.search_waypoints_offsets)} 个航点（相对起飞点的偏移）。")

    # --- 订阅者回调函数 ---
    def vehicle_odometry_callback(self, msg):
        self.vehicle_pos = np.array(msg.position)
        self.vehicle_vel = np.array(msg.velocity)
        self.vehicle_q = np.array(msg.q)

    def vehicle_status_callback(self, msg: VehicleStatus):
        self.nav_state = msg.nav_state
        self.arming_state = msg.arming_state
        self.pre_flight_checks_pass = bool(msg.pre_flight_checks_pass)

    def vehicle_land_detected_callback(self, msg: VehicleLandDetected):
        self.is_landed = bool(msg.landed)

    def camera_info_callback(self, msg):
        if self.camera_intrinsics is None:
            self.camera_intrinsics = np.array(msg.k).reshape((3, 3))
            self.get_logger().info(f"相机内参已接收: \n{self.camera_intrinsics}")
            self.camera_info_subscriber.destroy() # 获取一次后即可销毁

    def image_callback(self, msg):
        self.latest_image = self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")
        self.detect_green_circle()

    # --- 核心逻辑 ---
    def detect_green_circle(self):
        """使用 OpenCV 检测图像中的绿色圆形。"""
        if self.latest_image is None:
            return

        hsv = cv2.cvtColor(self.latest_image, cv2.COLOR_BGR2HSV)
        # 定义绿色的 HSV 阈值
        mask = cv2.inRange(hsv, self.hsv_lower_green, self.hsv_upper_green)

        # 去噪：小白理解为“把散点绿噪声擦掉，让轮廓更干净”
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 寻找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # 寻找最大的轮廓
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)

            # 打印调试信息（每秒一次），帮助确定阈值是否合适
            self.get_logger().info(
                f'检测到绿色区域，最大轮廓面积={area:.1f}',
                throttle_duration_sec=1.0,
            )

            # 检查轮廓面积是否足够大且接近圆形
            if area > 50:
                perimeter = cv2.arcLength(largest_contour, True)
                if perimeter == 0:
                    return
                circularity = 4 * np.pi * (area / (perimeter * perimeter))

                # 允许更大的椭圆形变（斜视时不是完美圆）
                if 0.4 < circularity < 1.6:
                    ((x, y), radius) = cv2.minEnclosingCircle(largest_contour)
                    self.target_pixel_pos = (int(x), int(y))
                    self.target_found = True
                    self._target_found_streak = min(
                        self._target_found_streak + 1, 1000
                    )
                    return

        self.target_found = False
        self.target_pixel_pos = None
        self._target_found_streak = 0

    def project_target_to_world_on_ground(self):
        """
        将目标的 2D 像素坐标投影到世界坐标（假设目标在地面平面 z=0）。

        说明（小白版）：
        - 由于当前 Gazebo 模型只给了 RGB 图像，没有 ROS 输出的深度图；
        - 我们用“相机像素 -> 一条空间射线”，再用无人机当前高度与地面相交，算出地面点坐标。
        """
        if self.target_pixel_pos is None or self.camera_intrinsics is None:
            return None

        # 需要有效的位姿高度：NED 坐标系下，地面近似 z=0；无人机飞起来后 z 是负数
        z_vehicle = float(self.vehicle_pos[2])
        if z_vehicle >= -0.2:
            return None

        u, v = self.target_pixel_pos
        fx = float(self.camera_intrinsics[0, 0])
        fy = float(self.camera_intrinsics[1, 1])
        cx = float(self.camera_intrinsics[0, 2])
        cy = float(self.camera_intrinsics[1, 2])
        if fx <= 0.0 or fy <= 0.0:
            return None

        # 像素 -> 相机光学坐标系中的“方向向量”（不需要深度）
        x_n = (u - cx) / fx
        y_n = (v - cy) / fy
        ray_cam = np.array([x_n, y_n, 1.0], dtype=float)
        ray_cam = ray_cam / (np.linalg.norm(ray_cam) + 1e-9)

        # 相机 -> 机体（FRD）
        ray_body = self.R_bc.dot(ray_cam)

        # 机体 -> 世界 NED（用 PX4 提供的四元数旋转）
        ray_world = rotate_vector_by_quaternion(ray_body, self.vehicle_q)

        # 与地面 z=0 相交：vehicle_z + t*ray_z = 0
        ray_z = float(ray_world[2])
        if ray_z <= 1e-3:
            return None

        t = -z_vehicle / ray_z
        if t <= 0.0 or t > 200.0:
            return None

        p_world = self.vehicle_pos + t * ray_world
        p_world[2] = 0.0
        return p_world

    def visual_servo_update_target(self):
        """
        基于图像中绿色圆的位置，微调无人机的 XY，使圆心尽量靠近画面中心。

        返回值:
            True  - 误差已经足够小（视为对准）
            False - 仍需继续调整
        """
        if self.latest_image is None or self.target_pixel_pos is None:
            return False

        h, w, _ = self.latest_image.shape
        if w <= 0 or h <= 0:
            return False

        cx_img = w / 2.0
        cy_img = h / 2.0
        u, v = self.target_pixel_pos

        err_x = float(u) - cx_img  # 右为正
        err_y = float(v) - cy_img  # 下为正

        # 如果像素误差已经很小，就认为已经对准
        if abs(err_x) < self.visual_center_tolerance_px and abs(err_y) < self.visual_center_tolerance_px:
            # 把目标位置锁定在当前高度和当前位置附近
            self.target_pos = np.array(
                [self.vehicle_pos[0], self.vehicle_pos[1], self.takeoff_height],
                dtype=float,
            )
            return True

        # 归一化到 [-1, 1]，表示在图像中的相对偏移
        nx = err_x / (w / 2.0)
        ny = err_y / (h / 2.0)

        # 在相机坐标系中构造平面误差向量（不考虑深度，只看平面偏移方向）
        move_cam = np.array([nx, ny, 0.0], dtype=float)

        # 相机 -> 机体 -> 世界 NED
        move_body = self.R_bc.dot(move_cam)
        move_world = rotate_vector_by_quaternion(move_body, self.vehicle_q)
        move_world[2] = 0.0

        norm_xy = np.linalg.norm(move_world[:2])
        if norm_xy < 1e-3:
            return False

        # 只关心方向，幅度由 visual_servo_gain 决定（按“速度 * 时间步长”近似成位移）
        move_world /= norm_xy
        step = self.visual_servo_gain * self.timer_period
        delta = move_world * step

        self.target_pos = np.array(
            [
                self.vehicle_pos[0] + delta[0],
                self.vehicle_pos[1] + delta[1],
                self.takeoff_height,
            ],
            dtype=float,
        )

        return False

    # --- 状态机运行 ---
    def fsm_run(self):
        """主状态机循环。"""
        # 持续发布 Offboard 控制模式信号
        self.publish_offboard_control_mode()

        if self.state == FSM.INIT:
            self.state_init()
        elif self.state == FSM.ARMING:
            self.state_arming()
        elif self.state == FSM.TAKEOFF:
            self.state_takeoff()
        elif self.state == FSM.SEARCH:
            self.state_search()
        elif self.state == FSM.GO_TO_TARGET:
            self.state_go_to_target()
        elif self.state == FSM.LANDING:
            self.state_landing()
        elif self.state == FSM.DISARMING:
            self.state_disarming()

        # 根据当前状态的目标发布轨迹设定点
        self.publish_trajectory_setpoint()

    def state_init(self):
        self.get_logger().info("状态: INIT", throttle_duration_sec=1.0)
        # 在解锁前发送几次心跳包
        # PX4 要求：进入 Offboard 前必须连续收到一段时间的 setpoint（这里按 1 秒）
        if self.offboard_setpoint_counter >= self.offboard_warmup_ticks:
            self.get_logger().info("切换到 ARMING 状态")
            self.state = FSM.ARMING
        self.offboard_setpoint_counter += 1

    def state_arming(self):
        self.get_logger().info("状态: ARMING", throttle_duration_sec=1.0)

        # 等待预检通过（QGC 里看到“Ready to fly”）
        if self.pre_flight_checks_pass is False:
            self.get_logger().warn("等待预检通过（pre_flight_checks_pass=false）...", throttle_duration_sec=1.0)

        # 以较低频率反复发送：进入 Offboard + 解锁（避免丢包导致卡住）
        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self._last_cmd_sent_ns > self._cmd_min_interval_ns:
            # Offboard 模式：MAV_MODE=1，PX4 custom mode=6
            self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0
            )
            # Arm
            self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0
            )
            self._last_cmd_sent_ns = now_ns

        is_offboard = (self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        is_armed = (self.arming_state == VehicleStatus.ARMING_STATE_ARMED)

        if is_offboard and is_armed:
            self.get_logger().info("Offboard 已进入 + 已解锁。切换到 TAKEOFF 状态。")
            self.state = FSM.TAKEOFF

    def state_takeoff(self):
        self.get_logger().info("状态: TAKEOFF", throttle_duration_sec=1.0)
        # 设定起飞目标位置（保持当前 XY，高度为 takeoff_height）
        self.target_pos = np.array([self.vehicle_pos[0], self.vehicle_pos[1], self.takeoff_height])
        
        # 检查是否达到起飞高度
        if abs(self.vehicle_pos[2] - self.takeoff_height) < 0.5:
            self.get_logger().info("已达到起飞高度。切换到 SEARCH 状态。")
            self.state = FSM.SEARCH
            # 记录搜索起点（当前起飞点的 XY）
            self.search_origin_xy = np.array([self.vehicle_pos[0], self.vehicle_pos[1]], dtype=float)
            self.current_waypoint_index = 0

    def state_search(self):
        total_wps = len(self.search_waypoints_offsets)
        self.get_logger().info(
            f"状态: SEARCH - 航点 {self.current_waypoint_index + 1}/{total_wps}",
            throttle_duration_sec=1.0
        )
        
        # 如果找到目标，切换到 GO_TO_TARGET 状态
        if self._target_found_streak >= self.target_confirm_frames:
            self.get_logger().info("连续检测到绿色圆，确认目标存在。切换到 GO_TO_TARGET 状态。")
            self._aligned_streak = 0
            self.state = FSM.GO_TO_TARGET
            return

        # 导航到当前航点
        if self.search_origin_xy is None:
            # 还没记录起点就先原地等待（理论上不会发生）
            self.target_pos = np.array([self.vehicle_pos[0], self.vehicle_pos[1], self.takeoff_height])
            return

        offset = self.search_waypoints_offsets[self.current_waypoint_index]
        self.target_pos = np.array([
            self.search_origin_xy[0] + offset[0],
            self.search_origin_xy[1] + offset[1],
            self.takeoff_height
        ])
        dist_to_waypoint = np.linalg.norm(self.vehicle_pos[:2] - self.target_pos[:2])

        if dist_to_waypoint < 1.0: # 到达航点的容忍距离
            self.current_waypoint_index += 1
            if self.current_waypoint_index >= total_wps:
                self.get_logger().info("搜索路径完成，未发现目标。准备降落。")
                self.state = FSM.LANDING
            else:
                self.get_logger().info(f"到达航点。飞往下一个航点。")

    def state_go_to_target(self):
        self.get_logger().info("状态: GO_TO_TARGET", throttle_duration_sec=1.0)
        
        if not self.target_found:
            self.get_logger().warn("目标丢失！返回 SEARCH 状态。")
            self.state = FSM.SEARCH
            return

        # 使用基于图像的“视觉伺服”把绿色圆心拉到画面中心
        centered = self.visual_servo_update_target()

        if centered:
            self._aligned_streak += 1
        else:
            self._aligned_streak = 0

        # 连续一段时间都对准，认为“已经在圆心正上方”，可以进入降落
        if self._aligned_streak >= int(0.8 / self.timer_period):
            self.get_logger().info("视觉伺服已稳定对准绿色圆。切换到 LANDING 状态。")
            self.state = FSM.LANDING

    def state_landing(self):
        self.get_logger().info("状态: LANDING", throttle_duration_sec=1.0)

        # 如果还能看到目标，继续用视觉伺服微调 XY，使圆尽量保持在画面中心
        if self.target_found:
            _ = self.visual_servo_update_target()
        else:
            # 目标丢失时保持当前 XY，不再乱飘
            self.target_pos[0] = self.vehicle_pos[0]
            self.target_pos[1] = self.vehicle_pos[1]

        # 逐步下降：z 从 takeoff_height（负数）慢慢加到接近 0
        self.target_pos[2] = min(self.target_pos[2] + self.landing_descent_rate * self.timer_period, -0.25)

        # 接近地面后，交给 PX4 的 LAND（更稳），并等待落地检测
        if self.vehicle_pos[2] > -0.6:
            now_ns = self.get_clock().now().nanoseconds
            if now_ns - self._last_cmd_sent_ns > int(1.0 * 1e9):
                self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self._last_cmd_sent_ns = now_ns

        if self.is_landed is True:
            self.get_logger().info("PX4 landed 检测为 True。切换到 DISARMING 状态。")
            self.state = FSM.DISARMING

    def state_disarming(self):
        self.get_logger().info("状态: DISARMING")
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0)
        self.get_logger().info("上锁指令已发送。任务完成。")
        rclpy.shutdown()

    # --- 发布者辅助函数 ---
    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.offboard_control_mode_publisher.publish(msg)

    def publish_trajectory_setpoint(self):
        msg = TrajectorySetpoint()
        msg.position = [self.target_pos[0], self.target_pos[1], self.target_pos[2]]
        msg.yaw = self.target_yaw
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_publisher.publish(msg)

    def publish_vehicle_command(self, command, **params):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.param7 = params.get("param7", 0.0)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_publisher.publish(msg)

def main(args=None):
    print('启动视觉 Offboard 控制节点...')
    rclpy.init(args=args)
    node = VisionOffboardControl()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("程序被中断，正在关闭。")
        node.destroy_node()
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()