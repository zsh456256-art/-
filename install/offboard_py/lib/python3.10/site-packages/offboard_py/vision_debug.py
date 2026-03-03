import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import cv2
import numpy as np


class VisionDebug(Node):
    """
    纯视觉调试节点：
    - 只订阅相机图像，不控制无人机
    - 复用和 vision_offboard 一样的绿色圆检测逻辑
    - 在终端打印检测到的最大轮廓面积、圆心位置等
    """

    def __init__(self):
        super().__init__('vision_debug')

        # 与 vision_offboard 保持一致的相机话题和阈值
        self.camera_image_topic = '/camera/color/image_raw'
        self.hsv_lower_green = np.array([35, 100, 100])
        self.hsv_upper_green = np.array([85, 255, 255])

        self.bridge = CvBridge()

        self.image_sub = self.create_subscription(
            Image, self.camera_image_topic, self.image_callback, 10
        )

        self._last_found = False

        self.get_logger().info(
            f'视觉调试节点已启动，订阅 {self.camera_image_topic}，开始检测绿色圆。'
        )

    def image_callback(self, msg: Image):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'图像转换失败: {e}')
            return

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower_green, self.hsv_upper_green)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            if self._last_found:
                self.get_logger().info(
                    '绿色圆丢失', throttle_duration_sec=1.0
                )
            self._last_found = False
            return

        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        circularity = 0.0
        if perimeter > 0:
            circularity = 4 * np.pi * (area / (perimeter * perimeter))

        ((x, y), radius) = cv2.minEnclosingCircle(largest_contour)

        # 打印调试信息
        self.get_logger().info(
            f'绿色区域: area={area:.1f}, circularity={circularity:.3f}, '
            f'center=({int(x)}, {int(y)}), radius={radius:.1f}',
            throttle_duration_sec=0.5,
        )

        self._last_found = True


def main(args=None):
    rclpy.init(args=args)
    node = VisionDebug()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('视觉调试节点被中断，正在关闭。')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

