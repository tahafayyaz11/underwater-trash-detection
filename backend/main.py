
import tensorflow as tf
import numpy as np
from PIL import Image
from io import BytesIO

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Underwater Trash Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load exported hybrid model
model = tf.saved_model.load("model_saved")

predict_function = model.signatures["serving_default"]

input_key = list(
    predict_function.structured_input_signature[1].keys()
)[0]

THRESHOLD = 0.50

@app.get("/")
def home():
    return {
        "message": "Underwater Trash Detection API is running"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        image_bytes = await file.read()

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image = image.resize((224, 224))

        # Training images were normalized to 0-1.
        image_array = np.array(
            image, dtype=np.float32
        ) / 255.0

        image_array = np.expand_dims(
            image_array, axis=0
        )

        result = predict_function(
            **{
                input_key: tf.convert_to_tensor(
                    image_array
                )
            }
        )

        probability = float(
            next(iter(result.values())).numpy().reshape(-1)[0]
        )

        prediction = (
            "Trash Present"
            if probability >= THRESHOLD
            else "No Trash"
        )

        return {
            "prediction": prediction,
            "trash_probability": round(probability, 4),
            "no_trash_probability": round(1 - probability, 4),
            "threshold": THRESHOLD
        }

    except Exception as e:
        return {"error": str(e)}
