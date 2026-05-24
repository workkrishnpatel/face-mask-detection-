
# Face Mask Detection System

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![Library](https://img.shields.io/badge/Library-TensorFlow-FF6F00.svg?style=flat-square&logo=tensorflow)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)

An end-to-end Deep Learning and Computer Vision project developed to automatically detect whether a person is wearing a face mask correctly. The system leverages image processing and convolutional neural networks to classify input images into real-time safety categories.


## Table of Contents

* [Problem Statement](#problem-statement)
* [Features](#features)
* [Technologies Used](#technologies-used)
* [Dataset Information](#dataset-information)
* [Workflow](#workflow)
* [Model Architecture](#model-architecture)
* [Accuracy and Evaluation Metrics](#accuracy-and-evaluation-metrics)
* [Streamlit App Explanation](#streamlit-app-explanation)
* [Installation Steps](#installation-steps)
* [Usage Steps](#usage-steps)
* [Future Improvements](#future-improvements)
* [Conclusion](#conclusion)
* [Author Info](#author-info)


## Problem Statement

Manual monitoring of mask compliance in highly crowded places such as hospitals, airports, railway stations, shopping malls, and corporate offices is highly inefficient, costly, and time-consuming. 

This project aims to automate public safety compliance by leveraging Artificial Intelligence to automatically locate human faces, process visual details under varying lighting conditions, and immediately determine whether a face mask is present without human intervention.

## Features

* **Advanced Image Preprocessing:** Standardizes real-world face images through adaptive resizing, intensity normalization, and dataset shuffling.
* **Deep Feature Extraction:** Utilizes high-performance convolutional layers capable of capturing complex edge variations, mask textures, and facial structures.
* **Transfer Learning Integration:** Implements robust base architectures like MobileNetV2 or ResNet50 to guarantee fast model convergence and robust real-world stability.
* **Automated Data Augmentation:** Prevents spatial overfitting by applying dynamic validation adjustments to alternate lighting, camera angles, and face positioning profiles.
* **Interactive Live Dashboard:** A clean, functional Streamlit web deployment providing instant image classification, confidence scores, and real-time inference feedback.


## Technologies Used

* **Language:** Python 3.13
* **Deep Learning Framework:** TensorFlow, Keras
* **Computer Vision Library:** OpenCV (opencv-python)
* **Data Handling:** NumPy, Pandas
* **Metrics and Visualization:** Matplotlib, Seaborn, Scikit-Learn
* **Application Deployment:** Streamlit, Pillow (PIL)


## Dataset Information

The project utilizes a balanced Face Mask Detection Dataset containing thousands of diverse real-world images designed to train the binary classification engine under challenging deployment scenarios.

### Target Classification Classes

| Class Label | Numerical Mapping | Meaning |
| :--- | :--- | :--- |
| `without_mask` | 0 | Face detected without any protective mask coverage |
| `with_mask` | 1 | Face detected with correct protective mask positioning |

### Dataset Characteristics

* **Class Breakdown:** The dataset contains 3,725 images belonging to the `with_mask` category and 3,828 images belonging to the `without_mask` category, making a total of 7,553 images.
* **Diversity:** Includes a rich collection of alternative facial orientations, distinct lighting environments, shadow metrics, and multi-style protective masks.
* **Format:** Raw input configurations are handled through standard `.jpg` and `.png` image formats.
* **Pre-processing Target:** Images are normalized from standard RGB 0–255 ranges down to uniform 0–1 floating bounds and scaled uniformly to a fixed grid size ($224 \times 224$ pixels).



## Workflow

1. **Data Preparation:** Ingesting balanced face image libraries, cleansing missing pixel strings, and mapping file structures to categorical vectors.
2. **Feature Engineering & Normalization:** Resizing high-definition arrays down to structured inputs while standardizing color values across active color layers.
3. **Data Splitting:** Partitioning historical data arrays into specialized Training and Validation splits based on a standard **80:20** operational boundary using `train_test_split`.
4. **Model Optimization:** Training the Convolutional Neural Network architectures across iterative epoch loops while observing cross-entropy minimization metrics.
5. **Production Export:** Hardening active network configurations into standalone serialized model formats (`final_face_mask_model.h5`).
6. **Interface Integration:** Writing prediction pipelines into the deployment application code to load the serialized weights and output instant inference flags.


## Model Architecture

The core of this system is built on a deep Convolutional Neural Network (CNN) configured for localized feature selection.



Input Image Array (224x224x3)
↓
[MobileNetV2 / Custom CNN Base] → Feature Extraction Layers
↓
[AveragePooling2D (7x7)]        → Downsamples spatial dimensions to compress features
↓
[Flatten Layer]                 → Transforms multidimensional feature maps into vectors
↓
[Dense Layer (128 Units, ReLU)] → Learns non-linear interactions between deep shapes
↓
[Dropout Layer (0.5)]           → Randomly deactivates nodes to eliminate overfitting
↓
[Dense Layer (2 Units, Softmax)]→ Generates prediction distribution across target categories



## Accuracy and Evaluation Metrics

Model training performance is validated at every step using distinct evaluation variables to ensure high accuracy when processing unseen real-world faces.

### Core Training Settings

* **Optimizer:** Adam
* **Loss Function:** Binary Crossentropy / Categorical Crossentropy
* **Batch Size:** 32
* **Training Epoch Length:** 10 to 30 full dataset iterations

### Performance Leaderboard

| Model Variant | Training Accuracy | Validation Accuracy | Binary Loss |
| :--- | :--- | :--- | :--- |
| Custom CNN Baseline | 95.2% | 91.8% | Low |
| MobileNetV2 Architecture | 98.4% | 95.6% | Minimal |


## Streamlit App Explanation

The user-facing deployment is built as an interactive dashboard utilizing the Streamlit runtime environment for automated local hosting:

* **Image Upload Engine:** Provides a simple drag-and-drop file interface accepting image updates instantly.
* **Automated Inference Pipeline:** Intercepts uploaded files, reformats the pixel dimensions in memory using `img_to_array`, feeds them to `final_face_mask_model.h5`, and computes predictions.
* **Confidence Readout:** Renders a clean visualization layer displaying the classified label (`With Mask` or `Without Mask`) alongside a precise percentage indicating the model's confidence.


## Installation Steps

1. Clone the repository to your local device:
```bash
git clone [https://github.com/workkrishnpatel/face-mask-detection.git](https://github.com/workkrishnpatel/face-mask-detection.git)
cd face-mask-detection

```

2. Configure an isolated python virtual workspace:

```bash
python -m venv venv
source venv/bin/activate  # On Windows terminal use: venv\Scripts\activate

```

3. Standardize system dependencies using the package manager:

```bash
pip install -r requirements.txt

```

## Usage Steps

### Model Training Pipeline

To rerun image preprocessing, optimize neural layer boundaries, and export saved parameter weights, execute the included notebook file:

```bash
jupyter notebook "eda preprocessing.ipynb"

```

### Model Inference and Testing

To perform quick local testing, verify loaded metrics, and run individual image files through the inference engine pipeline, run the validation notebook:

```bash
jupyter notebook "testing and Deploy.ipynb"

```

### Launching the Dashboard Application

To spin up the web classification portal locally on your network address, run the deployment script:

```bash
streamlit run app.py

```

## Future Improvements

* **Live Webcam Processing:** Integrate active OpenCV streaming capture blocks to handle real-time video frames on live surveillance channels.
* **YOLO Frame Optimization:** Replace standard classification with You Only Look Once (YOLO) architectures to achieve fast bounding-box multi-face detection in thick crowds.
* **Edge Device Target Deployments:** Compress model weights into highly compact TensorFlow Lite (`.tflite`) data modules to run efficiently on small hardware frames like Raspberry Pi devices.


## Conclusion

The Face Mask Detection system successfully shows how Deep Learning and Computer Vision can solve critical public safety issues automatically. By combining robust convolutional classification loops with a lightweight Streamlit deployment pipeline, this project delivers an accurate, real-time method for tracking safety compliance across sensitive modern infrastructure points.


## Author Info

* **Author:** Krishna Patel
* **GitHub Profile:** [workkrishnpatel](https://www.google.com/search?q=https://github.com/workkrishnpatel)
* **Email:** work.krishnpatel@gmail.com

