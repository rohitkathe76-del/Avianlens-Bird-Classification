# Avianlens-Bird-Classification
Bird detection and species identification web application
# 🪶 AvianLens: Bird Species Identification

AvianLens is a web app that finds birds in a photo and identifies their species. It combines object detection with image classification, and shows which parts of the image influenced the prediction.

**🔗 Live demo:** https://avianlens-bird-classification-o7cdxwn4utyxrhofybrdte.streamlit.app/

## Features
- **Bird detection:** finds up to five birds in one photo and draws a box around each
- **Species classification:** shows the top 3 matches with confidence scores
- **Uncertainty warning:** shows "Not sure" below 40% confidence
- **Species features:** lists typical colours, patterns and shapes (CUB-200 species only)
- **Visual explanation:** Grad-CAM heatmap for the largest bird
- **Flexible input:** upload an image or use your camera

## How it works
1. The user uploads or captures a photo.
2. A pretrained YOLO26 model locates the birds.
3. Each bird is cropped with a small margin and resized to 224×224.
4. A fine-tuned EfficientNetB0 predicts the species.
5. The app shows the predictions, species features and heatmap.

## Model training
- **Transfer learning:** EfficientNetB0 started with ImageNet weights.
- **Stage 1:** only the new classification layer was trained.
- **Stage 2:** the last 30 layers were fine-tuned at a lower learning rate, with batch normalisation frozen.
- **Augmentation:** random flips, rotation and zoom.
- **Early stopping:** used to limit overfitting.

## Datasets
| Dataset | Content | Licence |
|---|---|---|
| [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) | 200 bird species | See source |
| [Indian Birds](https://www.kaggle.com/datasets/ichhadhari/indian-birds) | 25 Indian species | See source |
| [25 Indian Bird Species](https://www.kaggle.com/datasets/pavangawande/birds25-cleaned) | Indian species | CC BY-NC 4.0 |
| [NABirds subset](https://www.kaggle.com/datasets/jakemccaig/backyard-feeder-birds-nabirds-subset) | North American birds | CC BY 4.0 |

Each added species was limited to 100 images to reduce class imbalance.

## Tech stack
Python · TensorFlow/Keras · Ultralytics YOLO · Streamlit · NumPy · Pillow · Matplotlib

## Project structure
```
├── streamlit_app.py     # web app
├── requirements.txt     # Python packages
├── packages.txt         # system packages
├── class_names.json     # species labels
├── features.json        # species features
└── README.md
```
The trained model is stored in [Releases](../../releases) and downloaded by the app on first start.

## Run locally
```bash
git clone https://github.com/rohitkathe76-del/Avianlens-Bird-Classification.git
cd Avianlens-Bird-Classification
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Limitations
- Recognises only species it was trained on
- Unknown or imaginary birds may be given the closest species name
- Cannot tell whether an image is AI-generated
- Blurry, distant or hidden birds may be missed or misidentified

## Future improvements
- Add more species and images
- Evaluate accuracy for each species
- Add bird habitat information and reference photos
- Keep a history of predictions

## Licence note
Built for learning and portfolio use. The datasets and libraries have their own licences, including AGPL-3.0 for Ultralytics.
