import cv2
import torch
import torch.nn as nn
import numpy as np
from mtcnn import MTCNN
from torchvision import transforms
from PIL import Image
import timm


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# Load MTCNN for face detection

detector = MTCNN()


# Load EfficientNet + Classifier

effnet_model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=0).to(device)
effnet_model.load_state_dict(torch.load("best_effnet_b3.pth", map_location=device))
effnet_model.eval()

embedding_size = effnet_model.num_features

class SmileClassifier(nn.Module):
    def __init__(self, embedding_size=embedding_size, num_classes=2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embedding_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.fc(x)

classifier = SmileClassifier().to(device)
classifier.load_state_dict(torch.load("best_smile_classifier.pth", map_location=device))
classifier.eval()

# Image Preprocess

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# Align Face using Eyes

def align_face(img, keypoints):
    left_eye = keypoints["left_eye"]
    right_eye = keypoints["right_eye"]

    left_eye = (int(left_eye[0]), int(left_eye[1]))
    right_eye = (int(right_eye[0]), int(right_eye[1]))

    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))

    eyes_center = ((left_eye[0] + right_eye[0]) // 2, (left_eye[1] + right_eye[1]) // 2)

    M = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
    aligned = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

    return aligned

# Webcam Loop

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)

    if faces:
        face = faces[0]
        x, y, w, h = face['box']
        keypoints = face['keypoints']

        face_crop = rgb[y:y+h, x:x+w]

        aligned = align_face(face_crop, keypoints)
        face_resized = cv2.resize(aligned, (224,224))
        pil_img = Image.fromarray(face_resized)

        # Preprocess + Inference
        img_tensor = transform(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = effnet_model(img_tensor)
            out = classifier(emb)
            pred = torch.argmax(out, dim=1).item()

        label = ":) Smile" if pred == 0 else ":| Not Smile"
        color = (0,255,0) if pred == 0 else (0,0,255)

        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

    cv2.imshow("Smile Detection (MTCNN + EfficientNet-B3)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
