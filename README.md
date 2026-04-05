# Car Damage Assessment and Cost Estimation

This project is a Flask-based web application that uses a hybrid deep learning model to classify car damage severity and a feature-based regression model to estimate repair cost from brand, model, detected damaged part, and severity.

## Features

- Upload an image or capture one from a live webcam
- Hybrid CNN model using ResNet50 and DenseNet169
- Automatic damaged-part detection when the user leaves the part field blank
- Cost estimation using a deep learning regressor trained on brand, model, damaged part, and severity
- Multi-image upload workflow
- JSON-based Flask API
- Bootstrap frontend with batch result cards and repair-cost inputs
- Evaluation outputs: confusion matrix, classification report, and training curves

## Project Structure

```text
car_damage_system/
|
|-- app.py
|-- utils.py
|-- train_model.py
|-- train_part_model.py
|-- train_cost_model.py
|-- requirements.txt
|
|-- model/
|   |-- damage_model.keras
|   |-- damage_model.h5 (optional export)
|   |-- part_model.keras (optional)
|   |-- part_model_labels.json (optional)
|   |-- cost_model.keras
|
|-- templates/
|   `-- index.html
|
|-- static/
|   `-- style.css
|
|-- dataset/
|   |-- Less/
|   |-- Moderate/
|   |-- Severe/
|   `-- car_parts_dataset.csv
|
|-- parts_dataset/ (optional - for part identification)
|   |-- Door/
|   |-- Hood/
|   |-- Front Bumper/
|   |-- Rear Bumper/
|   |-- Fender/
|   |-- Headlight/
|   |-- Quarter Panel/
|   `-- Tail Light/
|
`-- outputs/
```

## Sample Dataset Structure

Add your training images like this:

```text
dataset/
|-- Less/
|   |-- less_001.jpg
|   |-- less_002.jpg
|   `-- ...
|-- Moderate/
|   |-- moderate_001.jpg
|   |-- moderate_002.jpg
|   `-- ...
`-- Severe/
    |-- severe_001.jpg
    |-- severe_002.jpg
    `-- ...
```

## How to Run

1. Create and activate a virtual environment.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Add training images into the `dataset/` folders.
4. Ensure `dataset/car_parts_dataset.csv` has the required columns (brand, model, part prices, labour cost, market value).

5. Train the repair cost model (deep learning regressor):

```bash
python train_cost_model.py
```

6. Create an `Undamaged/` image folder to support undamaged detection:

```text
dataset/
|-- Undamaged/
|   |-- undamaged_001.jpg
|   `-- ...
```

7. Train the hybrid damage classification model:

```bash
python train_model.py
```

7b. (Optional) Train the damaged-part identification model:

```bash
python train_part_model.py
```

8. Start the Flask app:

```bash
python app.py
```

8. Open `http://127.0.0.1:5000` in your browser.

## Email Delivery Setup

The app can email the generated PDF report when SMTP is configured. Create or update `.env` in the project root with:

```text
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USERNAME=your_email@gmail.com
SMTP_PASSWORD=your_app_password
SMTP_FROM_EMAIL=your_email@gmail.com
```

Notes:

- `app.py` loads `.env` automatically at startup.
- For Gmail, use an App Password instead of your normal account password.
- If these values are left blank, the app keeps working, but email delivery stays disabled.

## API Endpoints

- `GET /` renders the web interface
- `GET /health` returns model loading status
- `POST /predict` accepts multipart image upload
- `POST /predict_camera` accepts a base64 camera image

## UI Preview Description

The interface uses a split-card layout:

- Left panel: project title, model highlights, and usage summary
- Right panel: upload form, webcam controls, status messages, and result view
- Result view: batch cards with image preview, severity badge, confidence score, brand, model, detected damaged part, detection source, and estimated repair cost in INR

## Evaluation Outputs

After training the deep learning model, these files are generated in `outputs/`:

- `training_curves.png`
- `confusion_matrix.png`
- `classification_report.txt`

## Future Enhancements

### 1. Real-time video stream detection using OpenCV webcam loop

You can extend prediction to continuous video frames by reading frames inside an OpenCV loop and calling the same preprocessing and prediction utilities:

```python
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    result = prediction_service.predict_from_bytes(cv2.imencode(".jpg", frame)[1].tobytes())
    cv2.putText(frame, result["severity"], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Live Damage Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
```

### 2. Mobile camera integration via API

The existing `/predict_camera` route already accepts base64 image payloads, so a mobile app or responsive frontend can capture images from a phone camera and send them directly to the same API.

### 3. Insurance report generation (PDF)

A production-ready next step is generating PDF reports containing:

- uploaded image
- severity label
- confidence score
- repair estimate
- timestamp and claim details

This can be implemented with a library such as `reportlab` or `WeasyPrint` and exposed through a `/generate_report` endpoint.

### 4. Better part localization with YOLO

The app now includes a lightweight best-effort damaged-part detector so it can work without manual part input. For production accuracy, replace that heuristic with a trained detector such as YOLO that can localize bumper, hood, fender, door, headlight, and similar regions more reliably.

## Notes

- The Flask app starts even if the models are not trained yet.
- Prediction requests return a clear error message until both models are available.
- The cost model now learns from `dataset/car_parts_dataset.csv`.
- For production-quality pricing, replace the starter CSV rows with real repair invoices or workshop estimates.
