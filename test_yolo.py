from ultralytics import YOLO
import cv2

# 1. 指定模型和图片路径
model_path = "yolov8n.pt"     # 或你自己的 best.pt
img_path   = "test.jpg"      # 待检测的单张图片
save_path  = "output.jpg"     # 可视化结果保存路径

# 2. 加载模型
model = YOLO(model_path)

# 3. 对单张图片做推理
result = model(img_path)[0]   # 只输入一张图，所以取第 0 个结果

# 4. 直接用 YOLO 自带的可视化（画框、标签等）
vis_img = result.plot()       # numpy(BGR)

# 5. 保存结果
cv2.imwrite(save_path, vis_img)

print("结果已保存到：", save_path)
