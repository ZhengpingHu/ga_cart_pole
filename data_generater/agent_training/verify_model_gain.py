import os
# Windows OpenMP 修复
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import math
import gymnasium as gym
from ultralytics import YOLO

# ================= 配置区域 =================
MODEL_PATH = "./best.pt"
# 这就是我们通过网格搜索找到的最佳校准系数
GAIN = 1.12
# ===========================================

def calculate_corrected_angle(kpts, gain_factor):
    """
    根据关键点计算角度，并应用增益校准。
    """
    if len(kpts) < 2: return 0.0
    
    cx, cy = kpts[0] # 车中心
    tx, ty = kpts[1] # 杆顶
    
    dx = tx - cx
    dy = ty - cy
    
    # 1. 计算原始基础角度 (基于 atan2 处理象限)
    # 图像坐标系 Y 向下，所以垂直是 dy < 0
    base_angle_rad = math.atan2(dx, -dy)
    
    # 2. 应用核心校准系数
    corrected_angle_rad = base_angle_rad * gain_factor
    
    return corrected_angle_rad

def main():
    # 1. 加载资源
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 找不到模型 {MODEL_PATH}")
        return
        
    print(f"[INFO] 加载模型: {MODEL_PATH}")
    print(f"[INFO] 应用增益校准系数: GAIN = {GAIN}")
    model = YOLO(MODEL_PATH)
    
    # render_mode="rgb_array" 是必须的，用于获取图像
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    state_true, _ = env.reset()

    print("\n[INFO] 开始可视化验证... 按 'q' 键退出")

    while True:
        # 随机动作让杆子动起来，产生各种角度
        action = env.action_space.sample()
        state_true, _, terminated, truncated, _ = env.step(action)
        
        # 获取真实物理角度
        true_angle_deg = math.degrees(state_true[2])
        
        # 获取图像
        img_rgb = env.render()
        
        # === YOLO 推理 ===
        results = model(img_rgb, verbose=False)
        
        # === 获取可视化底图 ===
        # plot() 方法会自动把框和点画在图上，返回一个 BGR 图像适合 OpenCV 显示
        annotated_frame = results[0].plot()
        
        # === 计算校准后的视觉角度 ===
        vision_angle_deg = 0.0
        if results[0].keypoints is not None and results[0].keypoints.has_visible:
            kpts = results[0].keypoints.xy[0].cpu().numpy()
            # 调用计算函数，传入 GAIN
            angle_rad = calculate_corrected_angle(kpts, GAIN)
            vision_angle_deg = math.degrees(angle_rad)

        # === 计算误差并显示文本 ===
        error_deg = abs(true_angle_deg - vision_angle_deg)
        
        # 颜色逻辑：误差小于 1.0 度显示绿色，否则显示红色警告
        status_color = (0, 255, 0) if error_deg < 1.0 else (0, 0, 255)
        
        # 在画面上绘制信息
        # 辅助函数简化代码
        def draw_text(text, y_pos, color=(255, 255, 255), scale=0.7):
             cv2.putText(annotated_frame, text, (10, y_pos), 
                         cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

        draw_text(f"GAIN Calibrated: {GAIN}", 30, (200, 200, 200))
        draw_text(f"True Angle:   {true_angle_deg:6.1f} deg", 65, (255, 255, 255))
        # 用黄色突出显示视觉角度
        draw_text(f"Vision Angle: {vision_angle_deg:6.1f} deg", 100, (0, 255, 255))
        # 误差行使用动态颜色
        draw_text(f"Error:        {error_deg:6.1f} deg", 135, status_color)

        # 显示图像
        cv2.imshow("YOLOv11 CartPole - Gain Verification", annotated_frame)

        # 游戏结束重置
        if terminated or truncated:
            state_true, _ = env.reset()

        # 按 'q' 退出
        if cv2.waitKey(20) & 0xFF == ord('q'):
            break

    env.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()