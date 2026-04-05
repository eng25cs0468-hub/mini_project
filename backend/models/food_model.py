import torch
from torchvision import models, transforms
import torch.nn as nn
from PIL import Image

class FoodModel:
    def __init__(self):
        self.device = torch.device("cpu")

        # LOAD CLASSES
        with open("backend/data/classes.txt") as f:
            self.classes = [line.strip() for line in f.readlines()]

        self.model = models.mobilenet_v2(weights=None)
        self.model.classifier[1] = nn.Linear(self.model.last_channel, len(self.classes))

        self.model.load_state_dict(torch.load("backend/data/food_model.pth", map_location=self.device))
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor()
        ])

    def predict(self, path):
        img = Image.open(path).convert("RGB")
        img = self.transform(img).unsqueeze(0)

        with torch.no_grad():
            out = self.model(img)
            prob = torch.softmax(out, dim=1)
            conf, pred = torch.max(prob,1)

        label = self.classes[pred.item()]

        # SPLIT NAME
        food_name, state = label.rsplit("_", 1)

        if state == "fresh":
            freshness = conf.item()*100
            spoiled = 100 - freshness
        else:
            spoiled = conf.item()*100
            freshness = 100 - spoiled

        return {
            "food": food_name,
            "state": state,
            "confidence": round(conf.item()*100,2),
            "freshness": round(freshness,2),
            "spoiled": round(spoiled,2)
        }