# Indian Traffic Vehicle Detection 🚦

A computer vision-based web application that detects and counts vehicles and pedestrians in traffic images using YOLOv8, OpenCV, and Python.

## Features

- Upload traffic images (JPG, JPEG, PNG).
- Detect cars, motorcycles, buses, trucks, and pedestrians.
- Display bounding boxes and confidence scores.
- Show category-wise object counts.
- Display original and processed images.
- Download the detected output image.
- Responsive and user-friendly interface.

## Technologies Used

- Python
- Flask
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy
- HTML
- CSS
- JavaScript

## Project Structure

```text
Indian-Traffic-Vehicle-Detection/
│
├── backend/
│   ├── app.py
│   └── requirements.txt
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── app.js
│   ├── uploads/
│   └── results/
│
├── .gitignore
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/Sanikapatil1910/Indian-Traffic-Vehicle-Detection.git
```

**2. Navigate to the project folder**

```bash
cd Indian-Traffic-Vehicle-Detection
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the virtual environment**

Windows:

```powershell
.venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r backend/requirements.txt
```

**6. Run the application**

```bash
cd backend
python app.py
```

**7. Open in browser**

```text
http://127.0.0.1:5000
```

*Note: An internet connection is required on the first run to download the YOLOv8 model weights.*

## Detection Classes

- Person
- Car
- Motorcycle
- Bus
- Truck

## How It Works

1. Upload a traffic image.
2. The Flask backend receives the image.
3. YOLOv8 detects supported objects.
4. OpenCV draws bounding boxes and labels.
5. The application displays detection results and object counts.
6. Download the processed image.

## Future Enhancements

- Real-time vehicle detection using video.
- Traffic sign detection.
- Road damage and pothole detection.
- Model training using Indian traffic datasets.
- Improved detection accuracy in crowded traffic conditions.

## Author

**Sanika Patil**

GitHub: [Sanikapatil1910](https://github.com/Sanikapatil1910)
