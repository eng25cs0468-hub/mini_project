from fastapi import FastAPI, UploadFile, File, Form
import shutil

from ..models.food_model import FoodModel
from ..services.ocr_service import extract_text
from ..services.allergy_service import check_allergy

app = FastAPI()

model = FoodModel()

@app.post("/analyze")
async def analyze(file: UploadFile = File(...), mode: str = Form(...)):

    path = file.filename

    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # PACKED FOOD
    if mode == "packed":
        text = extract_text(path)

        alert, msg = check_allergy(text, ["milk", "peanut", "gluten"])

        return {
            "type": "packed",
            "ocr_text": text,
            "allergy": msg
        }

    # UNPACKED FOOD
    else:
        result = model.predict(path)

        return {
            "type": "unpacked",
            "result": result
        }