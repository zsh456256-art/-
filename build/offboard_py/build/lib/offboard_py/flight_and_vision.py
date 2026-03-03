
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

# 定义一个枚举类来表示飞行状态
class FlightState:
    INIT = 0
    TAKEOFF = 1
    FORWARD = 2
    HOVER_AND_DETECT = 3
    DONE = 4


class FlightAndVision(Node):
    """
    一个控制无人机起飞、前飞并进行颜色识别的节点。
    - 起飞到 5 米高度
    - 向 X 轴正方向移动 5 米
    - 悬停并识别相机画面中是否有绿色
    """

    def __init__(self):
        super().__init__('flight_and_vision')

        # --- 飞行控制参数 ---
        self.takeoff_height = -5.0  # 目标高度 (NED, 向上为负)
        self.forward_distance = 3.0   # 向Y轴正方向移动的距离 (米)
        self.climb_rate = 0.8         # 爬升速度 (m/s)
        self.speed = 1.0              # 水平飞行速度 (m/s)

        # --- 状态机 ---
        self.flight_state = FlightState.INIT

        # --- PX4 Offboard 控制 ---
        self.timer_period = 0.02  # 50 Hz
        self.offboard_warmup_ticks = int(2.0 / self.timer_period)  # 2 秒
        self.offboard_setpoint_counter = 0

        # --- 飞机状态 ---
        self.vehicle_pos = np.array([0.0, 0.0, 0.0])
        self.vehicle_q = np.array([1.0, 0.0, 0.0, 0.0])
        self.nav_state = None
        self.arming_state = None

        # --- 起飞点和目标点 ---
        self.home_xy = None
        self.takeoff_pos = None
        self.forward_pos = None
        self.target_pos = np.array([0.0, 0.0, 0.0])
        self.target_yaw = 0.0

        # --- 命令节流 ---
        self._last_cmd_sent_ns = 0
        self._cmd_min_interval_ns = int(0.3 * 1e9)

        # --- 图像处理 ---
        self.bridge = CvBridge()
        self.last_image_ts = None
        self.image_timeout_sec = 1.0 # 超过1秒没收到图像就报 none
        self.green_detected = "none" # "yes", "no", "none"

        # --- QoS ---
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # --- 发布者 ---
        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos
        )
        self.trajectory_setpoint_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos
        )
        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos
        )

        # --- 订阅者 ---
        self.create_subscription(
            VehicleOdometry,
            '/fmu/out/vehicle_odometry',
            self.vehicle_odometry_callback,
            qos,
        )
        self.create_subscription(
            VehicleStatus,
            '/fmu/out/vehicle_status',
            self.vehicle_status_callback,
            qos,
        )
        # 订阅图像话题
        self.create_subscription(
            Image,
            '/camera/rgb_camera/image_raw', # 根据您的描述，选择这个话题
            self.image_callback,
            10 # QoS depth
        )

        # --- 定时器 (主循环) ---
        self.timer = self.create_timer(self.timer_period, self.run)

        self.get_logger().info("无人机起飞、前飞、视觉识别节点已启动。")

    # --- 回调函数 ---
    def vehicle_odometry_callback(self, msg: VehicleOdometry):
        self.vehicle_pos = np.array(msg.position)
        self.vehicle_q = np.array(msg.q)

        if self.home_xy is None:
            self.home_xy = np.array([self.vehicle_pos[0], self.vehicle_pos[1]])
            self.takeoff_pos = np.array([self.home_xy[0], self.home_xy[1], self.takeoff_height])
            self.forward_pos = np.array([self.home_xy[0], self.home_xy[1] + self.forward_distance, self.takeoff_height])
            self.get_logger().info(f"记录起飞点 XY: ({self.home_xy[0]:.2f}, {self.home_xy[1]:.2f})")
            self.get_logger().info(f"目标起飞位置: {self.takeoff_pos}")
            self.get_logger().info(f"目标前飞位置: {self.forward_pos}")


    def vehicle_status_callback(self, msg: VehicleStatus):
        self.nav_state = msg.nav_state
        self.arming_state = msg.arming_state

    def image_callback(self, msg: Image):
        """处理图像数据，检测绿色"""
        self.last_image_ts = self.get_clock().now()
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"CvBridge Error: {e}")
            return

        # 将图像从 BGR 转换到 HSV 色彩空间
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # 定义绿色的 HSV 范围
        # 这个范围可能需要根据实际环境光照和绿色物体进行微调
        lower_green = np.array([35, 100, 100])
        upper_green = np.array([85, 255, 255])

        # 创建一个 mask，只保留在范围内的颜色
        mask = cv2.inRange(hsv, lower_green, upper_green)

        # 如果 mask 中有足够多的非零像素，我们认为检测到了绿色
        if cv2.countNonZero(mask) > 500: # 阈值可以调整
            self.green_detected = "yes"
        else:
            self.green_detected = "no"

    # --- 主循环 ---
    def run(self):
        # 1) 持续发送 Offboard 控制模式
        self.publish_offboard_control_mode()

        # 2) Offboard 预热
        if self.offboard_setpoint_counter < self.offboard_warmup_ticks:
            self.offboard_setpoint_counter += 1
            self.get_logger().info(f"Offboard 预热中 ({self.offboard_setpoint_counter}/{self.offboard_warmup_ticks})", throttle_duration_sec=1.0)
            self.target_pos = np.array([self.vehicle_pos[0], self.vehicle_pos[1], self.vehicle_pos[2]])
            self.publish_trajectory_setpoint()
            return

        # 3) 切换到 Offboard + 解锁
        is_offboard = self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        is_armed = self.arming_state == VehicleStatus.ARMING_STATE_ARMED

        if not (is_offboard and is_armed):
            self.send_commands_to_arm_and_offboard()
            return

        # --- 状态机逻辑 ---
        if self.flight_state == FlightState.INIT:
            self.get_logger().info("状态: INIT -> TAKEOFF")
            self.flight_state = FlightState.TAKEOFF

        elif self.flight_state == FlightState.TAKEOFF:
            self.target_pos = self.takeoff_pos
            self.publish_trajectory_setpoint()
            # 检查是否到达目标高度
            if abs(self.vehicle_pos[2] - self.takeoff_height) < 0.3:
                self.get_logger().info("已到达目标高度，状态: TAKEOFF -> FORWARD")
                self.flight_state = FlightState.FORWARD

        elif self.flight_state == FlightState.FORWARD:
            self.target_pos = self.forward_pos
            self.publish_trajectory_setpoint()
            # 检查是否到达前飞目标点
            dist_xy = np.linalg.norm(self.vehicle_pos[0:2] - self.forward_pos[0:2])
            if dist_xy < 0.5:
                self.get_logger().info("已到达前飞位置，状态: FORWARD -> HOVER_AND_DETECT")
                self.flight_state = FlightState.HOVER_AND_DETECT

        elif self.flight_state == FlightState.HOVER_AND_DETECT:
            self.target_pos = self.forward_pos # 保持在当前位置悬停
            self.publish_trajectory_setpoint()

            # 检查图像是否超时
            if self.last_image_ts is None or (self.get_clock().now() - self.last_image_ts).nanoseconds / 1e9 > self.image_timeout_sec:
                self.green_detected = "none"

            self.get_logger().info(f"颜色识别结果: {self.green_detected}", throttle_duration_sec=0.5)

    # --- 发布辅助函数 ---
    def send_commands_to_arm_and_offboard(self):
        if self.home_xy is not None:
            self.target_pos = np.array([self.home_xy[0], self.home_xy[1], self.vehicle_pos[2]])
        else:
            self.target_pos = np.array([self.vehicle_pos[0], self.vehicle_pos[1], self.vehicle_pos[2]])

        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self._last_cmd_sent_ns > self._cmd_min_interval_ns:
            self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
            self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
            self._last_cmd_sent_ns = now_ns
            self.get_logger().info("已发送 Offboard + 解锁 指令", throttle_duration_sec=1.0)
        self.publish_trajectory_setpoint()

    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.offboard_control_mode_pub.publish(msg)

    def publish_trajectory_setpoint(self):
        msg = TrajectorySetpoint()
        msg.position = [float(self.target_pos[0]), float(self.target_pos[1]), float(self.target_pos[2])]
        msg.yaw = float(self.target_yaw)
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_pub.publish(msg)

    def publish_vehicle_command(self, command, **params):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FlightAndVision()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()