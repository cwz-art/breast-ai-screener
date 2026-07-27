import os
os.environ['SSLKEYLOGFILE'] = os.path.expanduser('~/sslkeylog.log')
import gradio as gr
import onnxruntime as ort
import numpy as np
from PIL import Image
from torchvision import transforms

# ... 前面的 import 保持不变 ...

print("当前工作目录:", os.getcwd())
print("文件存在?", os.path.exists("src/best_model_77.91.onnx"))

session = ort.InferenceSession("../models/best_model_77.91.onnx")
print("✅ ONNX 模型加载成功！")

# ==================== 预处理（和训练时一致） ====================
transform = transforms.Compose([
    transforms.Resize((512, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==================== 预测函数 ====================
def predict(image):
    # 预处理
    img_tensor = transform(image).unsqueeze(0).numpy()  # (1, 3, 512, 256)
    
    # ONNX 推理
    outputs = session.run(['output'], {'input': img_tensor})
    logits = outputs[0]  # (1, 2)
    
    # 计算概率
    exp = np.exp(logits)
    probs = exp / np.sum(exp, axis=1, keepdims=True)
    prob_malignant = float(probs[0][1])  # 恶性概率
    
    # 判断结果
    if prob_malignant >= 0.5:
        label = "🔴 恶性"
        confidence = prob_malignant
    else:
        label = "🟢 良性"
        confidence = 1 - prob_malignant
    
    return f"{label}（置信度: {confidence:.2%}）"

# ==================== 创建 Web 界面 ====================
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="上传乳腺X光图片"),
    outputs=gr.Textbox(label="诊断结果", lines=2),
    title="🩺 乳腺癌智能筛查系统",
    description="上传乳腺X光图片，AI 将自动判断良恶性（准确率 77.91%）",
    examples=[],
    theme="soft"
)

iface.launch(share=True)