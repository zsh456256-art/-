#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleOdometry,
    VehicleStatus,
)

import numpy as np
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image


class FlightState:
    INIT = 0
    TAKEOFF = 1
    SEARCH_GRID = 2
    CENTERING = 3
    LANDING = 4


class PID:
    def __init__(self, kp=0.005, ki=0.0, kd=0.001, output_limit=0.8):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.integral = 0.0
        self.prev_error = 0.0
        self.initialized = False

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.initialized = False

    def update(self, error, dt):
        if not self.initialized:
            self.prev_error = error
            self.initialized = True
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt if dt > 0 else 0.0
        self.prev_error = error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return max(min(output, self.output_limit), -self.output_limit)


class VisionGridSearch(Node):
    def __init__(self):
        super().__init__('vision_grid_search')

        # 参数
        self.takeoff_height = -5.0
        self.timer_period = 0.05
        self.centering_threshold_px = 20
        self.centered_ticks_required = 20

        # 搜索区域参数（相对 home_xy）
        self.search_half_size = 10.0   # 20m × 20m
        self.search_step = 2.0         # 2m 步长

        # 状态
        self.flight_state = FlightState.INIT
        self.is_centered_counter = 0
        self.land_command_sent = False

        self.offboard_warmup_ticks = int(2.0 / self.timer_period)
        self.offboard_setpoint_counter = 0

        self.vehicle_pos = np.zeros(3)
        self.nav_state = None
        self.arming_state = None
        self.home_xy = None

        self.target_pos = [0.0, 0.0, 0.0]
        self.target_vel = [0.0, 0.0, 0.0]
        self.target_yaw = 0.0

        self._last_cmd_sent_ns = 0
        self._cmd_min_interval_ns = int(0.3 * 1e9)

        # 视觉
        self.bridge = CvBridge()
        self.target_pixel_offset = np.zeros(2)
        self.image_center = None
        self.lost_target_ticks = 0
        self.lost_target_ticks_threshold = 20

        # PID
        self.pid_x = PID()
        self.pid_y = PID()

        # 网格搜索路径
        self.grid_waypoints = []   # list of [x, y, z]
        self.grid_index = 0

        # QoS
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # 发布者
        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos)
        self.trajectory_setpoint_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos)
        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos)

        # 订阅者
        self.create_subscription(
            VehicleOdometry, '/fmu/out/vehicle_odometry',
            self.vehicle_odometry_callback, qos)
        self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status',
            self.vehicle_status_callback, qos)
        self.create_subscription(
            Image, '/camera/rgb_camera/image_raw',
            self.image_callback, 10)

        # 定时器
        self.timer = self.create_timer(self.timer_period, self.run)

        self.get_logger().info("视觉网格搜索节点已启动。")

    # ================= 回调 =================

    def vehicle_odometry_callback(self, msg: VehicleOdometry):
        self.vehicle_pos = np.array(msg.position, dtype=float)
        if self.home_xy is None:
            self.home_xy = self.vehicle_pos[:2].copy()
            self.get_logger().info(f"记录起飞点 XY: {self.home_xy}")
            self.build_grid_waypoints()

    def vehicle_status_callback(self, msg: VehicleStatus):
        self.nav_state = msg.nav_state
        self.arming_state = msg.arming_state

    def image_callback(self, msg: Image):
        if self.flight_state not in [FlightState.SEARCH_GRID, FlightState.CENTERING]:
            return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().warn(f"CvBridge error: {e}")
            return

        if self.image_center is None:
            h, w, _ = cv_image.shape
            self.image_center = np.array([w / 2.0, h / 2.0])

        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([35, 80, 80]), np.array([85, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5)))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        found = False
        ellipse_draw = None

        if contours:
            c = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            if area > 500 and len(c) >= 5:
                ellipse = cv2.fitEllipse(c)
                (cx, cy), (a, b), _ = ellipse
                ratio = max(a, b) / (min(a, b) + 1e-6)
                if ratio < 3.0:
                    M = cv2.moments(c)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        self.target_pixel_offset = np.array([cx, cy]) - self.image_center
                        found = True
                        ellipse_draw = ellipse

                        if self.flight_state == FlightState.SEARCH_GRID:
                            self.get_logger().info("检测到绿色圆/椭圆 → 切换到居中模式")
                            self.flight_state = FlightState.CENTERING
                            self.pid_x.reset()
                            self.pid_y.reset()

        if not found:
            self.target_pixel_offset[:] = 0.0
            if self.flight_state == FlightState.CENTERING:
                self.lost_target_ticks += 1
                if self.lost_target_ticks > self.lost_target_ticks_threshold:
                    self.get_logger().info("目标丢失 → 返回网格搜索")
                    self.flight_state = FlightState.SEARCH_GRID
                    self.lost_target_ticks = 0
        else:
            self.lost_target_ticks = 0

        # 可视化
        if self.image_center is not None:
            cx, cy = int(self.image_center[0]), int(self.image_center[1])
            cv2.drawMarker(cv_image, (cx, cy), (0, 0, 255),
                           markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)
        if ellipse_draw is not None:
            cv2.ellipse(cv_image, ellipse_draw, (0, 255, 0), 2)

        cv2.imshow("debug_green_ellipse", cv_image)
        cv2.waitKey(1)

    # ================= 网格路径生成 =================

    def build_grid_waypoints(self):
        """
        以 home_xy 为中心，生成 20m × 20m 的割草机式搜索路径，步长 2m。
        """
        if self.home_xy is None:
            return

        x0, y0 = self.home_xy
        x_min = x0 - self.search_half_size
        x_max = x0 + self.search_half_size
        y_min = y0 - self.search_half_size
        y_max = y0 + self.search_half_size

        waypoints = []
        y = y_min
        direction = 1  # 1: x_min→x_max, -1: x_max→x_min

        while y <= y_max + 1e-3:
            if direction == 1:
                xs = np.arange(x_min, x_max + 1e-3, self.search_step)
            else:
                xs = np.arange(x_max, x_min - 1e-3, -self.search_step)

            for x in xs:
                waypoints.append([float(x), float(y), float(self.takeoff_height)])

            y += self.search_step
            direction *= -1

        self.grid_waypoints = waypoints
        self.grid_index = 0
        self.get_logger().info(f"网格搜索路径生成完成，共 {len(self.grid_waypoints)} 个航点。")

    # ================= 主循环 =================

    def run(self):

        # 等待里程计
        if self.home_xy is None:
            self.get_logger().info("等待里程计数据...", throttle_duration_sec=1.0)
            return

        # 降落阶段：停止 Offboard
        if self.flight_state == FlightState.LANDING:
            if not self.land_command_sent:
                self.get_logger().info("发送降落指令！")
                self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.land_command_sent = True
            return

        # 正常 Offboard 控制
        self.publish_offboard_control_mode()

        # Offboard 预热
        if self.offboard_setpoint_counter < self.offboard_warmup_ticks:
            self.offboard_setpoint_counter += 1
            self.target_pos = [
                float(self.home_xy[0]),
                float(self.home_xy[1]),
                float(self.vehicle_pos[2]),
            ]
            self.publish_trajectory_setpoint()
            return

        # 确保 Offboard + 解锁
        if not (self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD and
                self.arming_state == VehicleStatus.ARMING_STATE_ARMED):
            self.send_commands_to_arm_and_offboard()
            return

        # 状态机
        if self.flight_state == FlightState.INIT:
            self.get_logger().info("状态: INIT → TAKEOFF")
            self.flight_state = FlightState.TAKEOFF
            self.target_pos = [
                float(self.home_xy[0]),
                float(self.home_xy[1]),
                float(self.takeoff_height),
            ]

        elif self.flight_state == FlightState.TAKEOFF:
            self.target_pos = [
                float(self.home_xy[0]),
                float(self.home_xy[1]),
                float(self.takeoff_height),
            ]
            if abs(self.vehicle_pos[2] - self.takeoff_height) < 0.3:
                self.get_logger().info("已到达目标高度 → 进入 SEARCH_GRID")
                self.flight_state = FlightState.SEARCH_GRID

        elif self.flight_state == FlightState.SEARCH_GRID:
            if not self.grid_waypoints:
                self.get_logger().warn("网格路径为空，保持悬停。")
            else:
                # 当前目标航点
                gx, gy, gz = self.grid_waypoints[self.grid_index]
                self.target_pos = [gx, gy, gz]

                # 判断是否接近当前航点
                dx = self.vehicle_pos[0] - gx
                dy = self.vehicle_pos[1] - gy
                dist = np.hypot(dx, dy)

                if dist < 0.5:
                    if self.grid_index < len(self.grid_waypoints) - 1:
                        self.grid_index += 1
                        self.get_logger().info(
                            f"到达航点 {self.grid_index}/{len(self.grid_waypoints)}，前往下一个。",
                            throttle_duration_sec=0.5
                        )
                    else:
                        self.get_logger().info("已完成整个网格搜索区域。")
                        # 搜索完但没找到目标：此处可以选择返航或悬停
                        # 这里先保持最后一个点悬停
                # 视觉检测会在 image_callback 中随时打断并切换到 CENTERING

        elif self.flight_state == FlightState.CENTERING:
            dx_px, dy_px = self.target_pixel_offset
            vel_x = self.pid_x.update(-dy_px, self.timer_period)
            vel_y = self.pid_y.update(dx_px, self.timer_period)
            self.target_vel = [float(vel_x), float(vel_y), 0.0]

            pixel_err = np.linalg.norm(self.target_pixel_offset)
            self.get_logger().info(
                f"对准中... 像素误差: {pixel_err:.2f}, vx={vel_x:.3f}, vy={vel_y:.3f}",
                throttle_duration_sec=0.5
            )

            if pixel_err < self.centering_threshold_px:
                self.is_centered_counter += 1
            else:
                self.is_centered_counter = 0

            if self.is_centered_counter >= self.centered_ticks_required:
                self.get_logger().info("已稳定对准目标 → 进入 LANDING")
                self.flight_state = FlightState.LANDING
                return

        self.publish_trajectory_setpoint()

    # ================= 发布辅助函数 =================

    def send_commands_to_arm_and_offboard(self):
        now = self.get_clock().now().nanoseconds
        if now - self._last_cmd_sent_ns > self._cmd_min_interval_ns:
            self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                param1=1.0, param2=6.0
            )
            self.publish_vehicle_command(
                VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                param1=1.0
            )
            self._last_cmd_sent_ns = now
            self.get_logger().info("已发送 Offboard + 解锁 指令", throttle_duration_sec=1.0)

        self.publish_trajectory_setpoint()

    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.position = self.flight_state in [
            FlightState.INIT, FlightState.TAKEOFF, FlightState.SEARCH_GRID
        ]
        msg.velocity = self.flight_state == FlightState.CENTERING
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.offboard_control_mode_pub.publish(msg)

    def publish_trajectory_setpoint(self):
        msg = TrajectorySetpoint()

        if self.flight_state == FlightState.CENTERING:
            msg.position = [float('nan'), float('nan'), float('nan')]
            msg.velocity = [
                float(self.target_vel[0]),
                float(self.target_vel[1]),
                float(self.target_vel[2]),
            ]
        else:
            msg.position = [
                float(self.target_pos[0]),
                float(self.target_pos[1]),
                float(self.target_pos[2]),
            ]
            msg.velocity = [float('nan'), float('nan'), float('nan')]

        msg.yaw = float(self.target_yaw)
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_pub.publish(msg)

    def publish_vehicle_command(self, command, **params):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = float(params.get("param1", 0.0))
        msg.param2 = float(params.get("param2", 0.0))
        msg.param3 = float(params.get("param3", 0.0))
        msg.param4 = float(params.get("param4", 0.0))
        msg.param5 = float(params.get("param5", 0.0))
        msg.param6 = float(params.get("param6", 0.0))
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VisionGridSearch()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
