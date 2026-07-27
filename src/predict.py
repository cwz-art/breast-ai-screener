import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

# -------------------------------------------------
# 配置路径
# -------------------------------------------------
MODEL_PATH = 'best_model.pth'  # 单通道模型
BASE_DIR = r'F:\CWZ\cmmd_dense_tissue_classification_adaptive_v2_with_normal_as_benign'  # 图片根目录
IMAGE_SUB_DIR = 'original_png'  # 只从原图文件夹读取
CLASS_NAMES = ['benign', 'malignant']

# -------------------------------------------------
# 加载模型（单通道）
# -------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

model = models.resnet18(weights=None)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()
print("✅ 模型加载成功！")

# -------------------------------------------------
# 图像预处理（和训练时一致）
# -------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),  # 灰度转3通道
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# -------------------------------------------------
# 预测函数
# -------------------------------------------------
def predict_single_image(file_name):
    """
    从 original_png 文件夹读取一张图片并预测。
    如果图片不在该目录，请修改 file_path 直接指向完整路径。
    """
    file_path = os.path.join(BASE_DIR, IMAGE_SUB_DIR, file_name)
    if not os.path.exists(file_path):
        # 尝试直接按绝对路径找
        if os.path.exists(file_name):
            file_path = file_name
        else:
            raise FileNotFoundError(f"图片不存在: {file_path} 或 {file_name}")

    img = Image.open(file_path).convert('L')  # 确保灰度
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    return CLASS_NAMES[predicted.item()], confidence.item() * 100

# -------------------------------------------------
# 测试预测
# -------------------------------------------------
if __name__ == "__main__":
    # 你可以修改这个文件名，或直接给完整路径
    test_file = '00000_benign_CC_R_5470c740f849.png'  # 验证集里的示例图片

    try:
        pred, conf = predict_single_image(test_file)
        print(f"📁 预测图片: {test_file}")
        print(f"🔮 预测结果: {pred} (置信度: {conf:.2f}%)")
    except FileNotFoundError as e:
        print(e)
        print("💡 请确认文件名正确，并确保该文件在 original_png 文件夹中，或输入完整路径。")