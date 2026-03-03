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


class SimpleTakeoffHover(Node):
    """
    极简 Offboard 示例：
    - 垂直起飞到指定高度（保持起飞点 XY 不变）
    - 达到高度后原地悬停
    """

    def __init__(self):
        super().__init__('simple_takeoff_hover')

        # 目标高度（NED，向下为正；-8 表示向上 8 米）
        self.takeoff_height = -8.0
        # 期望的爬升速度（m/s，正数，实际通过位置 setpoint 实现）
        self.climb_rate = 0.8

        # PX4 要求 Offboard 模式前需要连续发送一段时间 setpoint
        self.timer_period = 0.02  # 50 Hz
        self.offboard_warmup_ticks = int(1.0 / self.timer_period)  # 1 秒
        self.offboard_setpoint_counter = 0

        # 当前飞机状态
        self.vehicle_pos = np.array([0.0, 0.0, 0.0])
        self.vehicle_q = np.array([1.0, 0.0, 0.0, 0.0])
        self.nav_state = None
        self.arming_state = None

        # 起飞点（XY）在第一次收到里程计时设置
        self.home_xy = None

        # 当前 setpoint
        self.target_pos = np.array([0.0, 0.0, 0.0])
        self.target_yaw = 0.0

        # 命令节流，避免 spam 指令
        self._last_cmd_sent_ns = 0
        self._cmd_min_interval_ns = int(0.3 * 1e9)

        # QoS
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # 发布者
        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos
        )
        self.trajectory_setpoint_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos
        )
        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos
        )

        # 订阅者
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

        # 定时器（主循环）
        self.timer = self.create_timer(self.timer_period, self.run)

        self.get_logger().info(
            f'简单起飞节点已启动：目标高度 {self.takeoff_height} m (NED，负数=向上)'
        )

    # 回调函数
    def vehicle_odometry_callback(self, msg: VehicleOdometry):
        self.vehicle_pos = np.array(msg.position)
        self.vehicle_q = np.array(msg.q)

        if self.home_xy is None:
            # 第一次收到里程计时，记录起飞点 XY
            self.home_xy = np.array([self.vehicle_pos[0], self.vehicle_pos[1]])
            self.get_logger().info(
                f'记录起飞点 XY: ({self.home_xy[0]:.2f}, {self.home_xy[1]:.2f})'
            )

    def vehicle_status_callback(self, msg: VehicleStatus):
        self.nav_state = msg.nav_state
        self.arming_state = msg.arming_state

    # 主循环
    def run(self):
        # 1) 保持持续发送 Offboard 控制模式
        self.publish_offboard_control_mode()

        # 2) 先连续发送一段时间 setpoint，再切 Offboard + 解锁
        if self.offboard_setpoint_counter < self.offboard_warmup_ticks:
            self.offboard_setpoint_counter += 1
            self.get_logger().info(
                f'Offboard 预热中 ({self.offboard_setpoint_counter}/{self.offboard_warmup_ticks})',
                throttle_duration_sec=1.0,
            )
            # 预热阶段：把 setpoint 固定在当前姿态附近，避免提前给出大高度阶跃
            self.target_pos = np.array(
                [self.vehicle_pos[0], self.vehicle_pos[1], self.vehicle_pos[2]]
            )
            self.publish_trajectory_setpoint()
            return

        # 3) 如果尚未 Offboard + Armed，则周期性发送模式切换和解锁指令，
        #    同时在当前位置附近保持 setpoint，避免“斜着飞去别的地方”
        is_offboard = self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        is_armed = self.arming_state == VehicleStatus.ARMING_STATE_ARMED

        if not (is_offboard and is_armed):
            # 如果已经有 home_xy，就在 home_xy + 当前高度附近悬停；否则贴着当前姿态
            if self.home_xy is not None:
                self.target_pos = np.array(
                    [self.home_xy[0], self.home_xy[1], self.vehicle_pos[2]]
                )
            else:
                self.target_pos = np.array(
                    [self.vehicle_pos[0], self.vehicle_pos[1], self.vehicle_pos[2]]
                )

            now_ns = self.get_clock().now().nanoseconds
            if now_ns - self._last_cmd_sent_ns > self._cmd_min_interval_ns:
                # 切 Offboard 模式：MAV_MODE=1, custom_mode=6
                self.publish_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0
                )
                # 解锁
                self.publish_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0
                )
                self._last_cmd_sent_ns = now_ns
                self.get_logger().info('已发送 Offboard + 解锁 指令', throttle_duration_sec=1.0)
            self.publish_trajectory_setpoint()
            return

        # 4) 已经 Offboard + Armed：以 home_xy 为 XY 目标，按给定爬升速度缓慢拉到目标高度
        if self.home_xy is None:
            # 理论上不会发生，但做个保护：用当前 XY
            xy = np.array([self.vehicle_pos[0], self.vehicle_pos[1]])
        else:
            xy = self.home_xy

        current_z = float(self.vehicle_pos[2])
        # NED：向下为正，因此想“向上”需要 z 变得更负
        next_z = max(current_z - self.climb_rate * self.timer_period, self.takeoff_height)

        self.target_pos = np.array([xy[0], xy[1], next_z])
        self.publish_trajectory_setpoint()

        # 5) 高度误差提示
        alt_err = abs(self.vehicle_pos[2] - self.takeoff_height)
        if alt_err < 0.2:
            self.get_logger().info(
                f'已接近目标高度，当前高度 {self.vehicle_pos[2]:.2f} m (NED)，保持悬停。',
                throttle_duration_sec=1.0,
            )
        else:
            self.get_logger().info(
                f'起飞中，高度误差 {alt_err:.2f} m', throttle_duration_sec=1.0
            )

    # 发布辅助函数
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
        msg.param1 = params.get('param1', 0.0)
        msg.param2 = params.get('param2', 0.0)
        msg.param3 = params.get('param3', 0.0)
        msg.param4 = params.get('param4', 0.0)
        msg.param5 = params.get('param5', 0.0)
        msg.param6 = params.get('param6', 0.0)
        msg.param7 = params.get('param7', 0.0)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = SimpleTakeoffHover()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('程序被中断，正在关闭。')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

