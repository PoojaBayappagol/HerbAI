# 🌿 HerbAI – Intelligent Medicinal Plant Identification

## Project Overview

HerbAI is a deep learning-based web application designed to identify medicinal plants from leaf images.

The application uses an Ensemble CNN architecture combining EfficientNet-B0, ResNet50, and MobileNetV3-Large to classify medicinal plant leaves into 99 categories.

Users can upload a leaf image and receive the predicted plant name along with the model confidence score.

## Key Features

- Identification of 99 medicinal plant categories.
- Image upload and preview.
- Deep learning-based image classification.
- Ensemble CNN architecture with feature fusion.
- Prediction history stored in MongoDB Atlas.
- Prediction count tracking in the backend.
- React-based interactive user interface.
- Flask REST API.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React 19, Vite |
| Backend | Python, Flask |
| Deep Learning | PyTorch, Torchvision |
| Model | EnsembleFusionNet |
| Database | MongoDB Atlas |
| HTTP Client | Axios |
| Icons | Lucide React |

## Model Architecture

The model combines three pretrained CNN architectures:

1. EfficientNet-B0 – 1280 features
2. ResNet50 – 2048 features
3. MobileNetV3-Large – 960 features

The extracted features are concatenated into a 4288-dimensional feature vector and passed through a fusion classifier.

**Classifier structure:**

`4288 → 512 → 256 → 99 classes`

## Project Structure

```text
HerbAI/
├── backend/
│   ├── models/
│   ├── routes/
│   ├── services/
│   ├── uploads/
│   ├── utils/
│   ├── app.py
│   ├── config.py
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── index.html
│
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd HerbAI
```

### 2. Backend Setup

```bash
cd backend
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
MONGO_URI=YOUR_MONGODB_ATLAS_URI
SECRET_KEY=YOUR_SECRET_KEY
```

Start the backend:

```bash
python app.py
```

Backend URL: `http://127.0.0.1:5001`

### 3. Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend URL: `http://localhost:5173`

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Backend welcome message |
| GET | `/api/health` | Health check |
| POST | `/api/predict` | Predict medicinal plant |

## Database

MongoDB Atlas stores prediction records, including plant names, confidence values, image filenames, timestamps, and prediction counts.

## Future Scope

- Display medicinal uses and therapeutic information.
- Add more plant categories.
- Improve model performance.
- Add detailed plant information pages.
- Improve deployment scalability.

## Project Status

Development and local testing completed. Public deployment is planned.

## Disclaimer

HerbAI is an educational plant-identification project. Its predictions should not be used as medical advice or as a basis for consuming medicinal plants.
