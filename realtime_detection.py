import cv2
import torch
import torch.nn as nn

from torchvision import transforms, models
from PIL import Image

# DEVICE

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# LOAD MODEL

model = models.resnet50(pretrained=False)

num_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 2)
)

model.load_state_dict(
    torch.load("best_model.pth", map_location=device)
)

model = model.to(device)

model.eval()

# TRANSFORMS

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

classes = ["cracked", "healthy"]

# CAMERA

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    pil_image = Image.fromarray(image)

    input_tensor = transform(pil_image)

    input_tensor = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(input_tensor)

        _, predicted = torch.max(outputs, 1)

        label = classes[predicted.item()]

    # DISPLAY RESULT

    if label == "cracked":

        color = (0, 0, 255)

        cv2.putText(
            frame,
            "CRACK DETECTED",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

        cv2.rectangle(
            frame,
            (50, 50),
            (500, 400),
            color,
            4
        )

    else:

        color = (0, 255, 0)

        cv2.putText(
            frame,
            "HEALTHY",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

    cv2.imshow("Wafer Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()