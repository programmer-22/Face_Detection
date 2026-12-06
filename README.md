Facial Emotion Detection with DeepFace and OpenCV

A Jupyter notebook (tae.ipynb) that detects faces and recognizes emotions from still images and a live webcam feed, using DeepFace for emotion analysis and OpenCV's Haar cascade for face detection.

What it does
Loads and displays images with OpenCV and Matplotlib (including the BGR to RGB conversion needed for correct colors).
Analyzes emotion in an image with DeepFace.analyze(). It returns a list with one dictionary per detected face, containing:
emotion: score for each of angry, disgust, fear, happy, sad, surprise, neutral
dominant_emotion: the highest scoring emotion
region: bounding box and eye positions
face_confidence, age, gender, and race estimates
Draws a bounding box around each face using haarcascade_frontalface_default.xml.
Overlays the dominant emotion as text on the image with cv2.putText().
Runs real-time emotion detection from the webcam. Each frame is analyzed, faces are boxed, and the dominant emotion is shown live. Press q to quit.
Imports Flask at the end, as a starting point for serving this as a web app.
Example results
Image	Dominant emotion	Notes
sources/happy_boy.jpg	happy	happy about 55.8%, fear about 44.1%
sources/image2.png	neutral	neutral about 84.1%, sad about 11.8%
Requirements
Python 3.9 to 3.11
opencv-python
tensorflow
keras
deepface
matplotlib
seaborn
flask
A webcam (for the live detection cell)

Install everything with:

bash
pip install opencv-python tensorflow keras deepface matplotlib seaborn flask
Project structure
.
├── tae.ipynb        # Main notebook
├── sources/         # Input images used by the notebook
│   ├── happy_boy.jpg
│   └── image2.png
└── README.md
How to run
Clone or download this project and install the requirements.
Put your test images in a sources/ folder next to the notebook.
Start Jupyter and open the notebook:
bash
jupyter notebook tae.ipynb
Run the cells in order.
For live detection, run the webcam cell and press q in the video window to stop.
Quick usage
python
import cv2
from deepface import DeepFace

img = cv2.imread("sources/happy_boy.jpg")
result = DeepFace.analyze(img, actions=["emotion"])
print(result[0]["dominant_emotion"])
Notes and known issues
DeepFace.analyze() returns a list, so use result[0]["dominant_emotion"], not result["dominant_emotion"].
The first call downloads model weights, so it is slow (about 37 seconds in the notebook). Later calls are faster.
OpenCV loads images as BGR. Convert with cv2.cvtColor(img, cv2.COLOR_BGR2RGB) before showing them with Matplotlib.
In the webcam loop, enforce_detection=False keeps it from crashing when no face is in the frame.
TensorFlow may print a deprecation warning about sparse_softmax_cross_entropy. It is harmless.
In the second image section, the rectangles and text are drawn on img (the first image) instead of img2. Change img to img2 in those cells if you want annotations on the second image.
Emotion, age, gender, and race outputs are model estimates and can be wrong, so do not treat them as ground truth.
Possible next steps
Wrap the detection logic in a Flask route to serve it as a web app.
Add voice-based emotion detection alongside facial analysis.
Save annotated images and emotion results to disk or a database.
Acknowledgements
DeepFace by Sefik Ilkin Serengil
OpenCV Haar cascade classifiers
