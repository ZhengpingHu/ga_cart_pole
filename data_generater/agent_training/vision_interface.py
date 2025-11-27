import os
# 解决 Windows 下的 OpenMP 冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO
import numpy as np
import math

class CartPoleVisionAdapter:
    def __init__(self, model_path="best.pt", smoothing_alpha=1.0, angle_gain=1.12):
        """
        CartPole 视觉适配器 (最终优化版)
        
        :param model_path: YOLO 模型路径
        :param smoothing_alpha: 1.0 (默认关闭滤波，追求零延迟)
        :param angle_gain: 1.12 (根据网格搜索确定的最佳校准系数)
        """
        # print(f"[Vision] Initializing Adapter... (Gain={angle_gain})")
        self.model = YOLO(model_path)
        
        # 物理常数
        self.screen_width = 600
        self.world_width = 4.8
        self.scale = self.screen_width / self.world_width
        
        # 参数
        self.alpha = smoothing_alpha
        self.gain = angle_gain

        self.reset()

    def reset(self):
        """重置内部状态，必须在 env.reset() 后调用"""
        self.last_x = None
        self.last_theta = None
        self.filtered_x = 0.0
        self.filtered_theta = 0.0
        self.velocity_x = 0.0
        self.velocity_theta = 0.0

    def get_state(self, image_array):
        """
        输入: Gym RGB Image
        输出: [x, x_dot, theta, theta_dot]
        """
        # 1. 推理
        results = self.model(image_array, verbose=False)
        
        raw_x = 0.0
        raw_theta = 0.0
        
        # 2. 提取与校准
        if results[0].keypoints is not None and results[0].keypoints.has_visible:
            kpts = results[0].keypoints.xy[0].cpu().numpy()
            if len(kpts) >= 2:
                cx, cy = kpts[0]; tx, ty = kpts[1]
                
                # 位置 x
                raw_x = (cx - (self.screen_width / 2.0)) / self.scale
                
                # 角度 theta (带 1.12 增益校准)
                dx = tx - cx; dy = ty - cy
                base_angle = math.atan2(dx, -dy)
                raw_theta = base_angle * self.gain

        # 3. 状态更新 (Alpha=1.0 时无延迟)
        if self.last_x is None:
            self.filtered_x = raw_x
            self.filtered_theta = raw_theta
            self.velocity_x = 0.0
            self.velocity_theta = 0.0
        else:
            self.filtered_x = self.alpha * raw_x + (1 - self.alpha) * self.filtered_x
            self.filtered_theta = self.alpha * raw_theta + (1 - self.alpha) * self.filtered_theta
            
            # 计算导数 (速度)
            dt = 0.02
            self.velocity_x = (self.filtered_x - self.last_x) / dt
            self.velocity_theta = (self.filtered_theta - self.last_theta) / dt

        self.last_x = self.filtered_x
        self.last_theta = self.filtered_theta
        
        return np.array([self.filtered_x, self.velocity_x, self.filtered_theta, self.velocity_theta], dtype=np.float32)