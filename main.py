from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import uvicorn
import torch
from torch.onnx.symbolic_opset11 import unsqueeze
from torchvision.transforms import transforms
import torch.nn as nn
from PIL import Image
import streamlit as st


class ChackImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.fc = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16 * 14 *14, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
  def forward(self, x):
    x = self.conv(x)
    x = self.fc(x)
    return x


model = ChackImage()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.load_state_dict(torch.load('model.pth', map_location=device))
model.to(device)
model.eval()


check_image_app = FastAPI()


transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor()

])


st.title('MNIST Classifier')
st.text('Загрузите изображение с цифрой')

file = st.file_uploader('Выберите изображение', type=['svg', 'png', 'jpg', 'jpeg'])

if not file:
    st.warning('Загрузи изображение')
else:
    st.image(file, caption='Загруженное изображение')
    if st.button('Определить изображение'):

        try:
            image_data = file.read()
            img = Image.open(io.BytesIO(image_data))
            img_tensor = transforms(img),unsqueeze(0).to(device)

            with torch.no_grad():
                y_pred = model(img_tensor)
                pred = y_pred.argmax(y_pred, dim=1).item()
            st.success(f'Answer: {pred}')

        except Exception as e:
            st.exception(f'Error: {str(e)}')





