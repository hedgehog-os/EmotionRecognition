# Emotion Recognition from Video Stream

Real-time emotion recognition system using deep learning and computer vision.

The project detects a face from a webcam/video stream and predicts the emotional state of a person using a trained neural network.

## Features

* Real-time emotion recognition from webcam
* Deep learning model trained with PyTorch
* Face detection and preprocessing
* Data augmentation pipeline
* Evaluation metrics and visualization

## Technologies

* Python
* PyTorch
* OpenCV
* NumPy
* matplotlib

## Project Structure

```
EmotionRecognition
│
├── dataset
│   ├── train
│   └── val
│
├── model
│
├── training
│   └── train.py
│
├── inference
   └── app.py
```

## Dataset

The model was trained on a facial emotion dataset containing images of different human emotions.

Typical classes include:

* Angry
* Disgust
* Fear
* Happy
* Sad
* Surprise
* Neutral

## Model

The project uses a convolutional neural network trained using **PyTorch**.

Training pipeline includes:

* image preprocessing
* normalization
* data augmentation
* batch training
* validation

## Training

Example training command:

```
python train.py
```

Training includes:

* dataset loading
* augmentation
* loss calculation
* accuracy tracking
* model checkpoint saving

## Inference

Run real-time emotion recognition from webcam:

```
python app.py
```

The system will:

1. Capture frames from the webcam
2. Detect the face
3. Run emotion classification
4. Display the predicted emotion

## Results

The trained model achieves good performance on the validation dataset and works in real-time on a webcam stream.

Example output:

```
Emotion: Happy
Confidence: 0.87
```

## Future Improvements

Possible improvements:

* larger training dataset
* better face detection
* model optimization for real-time performance
* mobile deployment

## Author

**Egor Mukhamedzianav**

Student at BSUIR
Interested in Machine Learning and Computer Vision
