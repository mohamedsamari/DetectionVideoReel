import torch
import cv2
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models , transforms
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18()
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

chekpoint = torch.load("model.pth", map_location=device)
model.load_state_dict(chekpoint["model_state_dict"])
model = model.to(device)
model.eval()
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

def extract_frames(video_path, fps_extract = 1):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % fps == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        frame_count += 1
    cap.release()
    return frames

def predict_video(video_path, mode="balanced"):
    frames = extract_frames(video_path)
    all_probs = []
    for frame in frames:
       image = transform(frame).unsqueeze(0).to(device)
       with torch.no_grad():
           output = model(image)
           probs = F.softmax(output, dim=1)
           fake_prob = probs[0][0].item()
           all_probs.append(fake_prob)

    avg_fake_prob = np.mean(all_probs)       
    if mode == "balanced":
        threshold = 0.5
    else:
        threshold = 0.3

    if avg_fake_prob > threshold:
        result = "fake"
    else:
        result = "real"

    confidence = avg_fake_prob
    return result, confidence

if __name__ == "__main__":
    
    video_path = r"C:\Users\cli\Desktop\Projet\DetectionVideoReel\data\Real Animals\Cats\_lulucats__1024p_20250820_133254.mp4"
    result, score= predict_video(video_path, mode="balanced")

    print("Result:", result)
    print("Confidence:", score)
    