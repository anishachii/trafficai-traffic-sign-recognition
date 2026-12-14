
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from backend.app.inference import TrafficSignPredictor


app = FastAPI(
    title="TrafficAI API",
    description="Traffic Sign Recognition API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

predictor = None

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".ppm"}


@app.on_event("startup")
async def load_model():
    global predictor
    predictor = TrafficSignPredictor()


@app.get("/")
async def root():
    return {
        "message": "Welcome to TrafficAI API"
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model": "TrafficSignCNN",
        "model_loaded": predictor is not None
    }


@app.get("/model/metadata")
async def model_metadata():
    return {
        "model_name": "TrafficSignCNN",
        "framework": "PyTorch",
        "dataset": "GTSRB",
        "num_classes": 43,
        "image_size": 64,
        "device": str(predictor.device) if predictor else None,
        "model_loaded": predictor is not None
    }


async def read_uploaded_image(file: UploadFile):

    filename = file.filename or ""

    extension = (
        "." + filename.rsplit(".", 1)[-1].lower()
        if "." in filename else ""
    )

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Use PNG, JPG, JPEG or PPM."
        )

    try:
        contents = await file.read()

        image = Image.open(BytesIO(contents))
        image.verify()

        image = Image.open(BytesIO(contents)).convert("RGB")

        return image

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file"
        )

    finally:
        await file.close()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready"
        )

    image = await read_uploaded_image(file)

    result = predictor.predict(image)

    return {
        "filename": file.filename,
        **result
    }


@app.post("/predict/visualize")
async def predict_visualize(file: UploadFile = File(...)):

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready"
        )

    image = await read_uploaded_image(file)

    result = predictor.predict_with_visualization(image)

    return {
        "filename": file.filename,
        **result
    }
