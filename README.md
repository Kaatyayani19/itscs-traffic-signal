# ITSCS Traffic Signal

An intelligent traffic signal system that uses computer vision (YOLOv8) to detect vehicles from camera footage and help optimize traffic signal control based on real-time traffic density.

## Features

- Vehicle detection using a pre-trained YOLOv8 nano model
- Frame-by-frame detection with `detect_one_frame.py`
- Vehicle counting to estimate traffic density
- Foundation for adaptive signal timing based on traffic load

## Project Structure

```
itscs-traffic-signal/
├── data/              # Sample images and videos
├── docs/              # Project documentation (IVP project files)
├── src/               # Source code
├── .gitignore
├── README.md
├── requirements.txt   # Python dependencies
└── yolov8n.pt         # Pre-trained YOLOv8 nano model weights
```

## Getting Started

### Prerequisites

- Python 3.8 or higher
- pip

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/Kaatyayani19/itscs-traffic-signal.git
   cd itscs-traffic-signal
   ```

2. (Optional) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate      # macOS/Linux
   venv\Scripts\activate         # Windows
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the single-frame vehicle detection script:

```bash
python src/detect_one_frame.py
```

The script loads the YOLOv8 model (`yolov8n.pt`), runs detection on a frame from the `data/` folder, and shows the detected vehicles.

## How It Works

1. A frame is taken from the traffic camera or video.
2. YOLOv8 detects vehicles (cars, buses, trucks, motorcycles) in the frame.
3. The number of detected vehicles is used to estimate traffic density.
4. The density can then be used to decide how long each signal should stay green.

## Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy

## Future Improvements

- Real-time video stream detection
- Lane-wise vehicle counting
- Automatic signal timing based on density
- Emergency vehicle priority

## Author

**Kaatyayani**
GitHub: [@Kaatyayani19](https://github.com/Kaatyayani19)

## License

This project is for educational purposes.
