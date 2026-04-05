import pytesseract
from PIL import Image

def extract_text(path):
    img = Image.open(path)
    return pytesseract.image_to_string(img).lower()