# 🧠 CNN Image Classification Project

## 📘 Project Overview

This project implements a **Convolutional Neural Network (CNN)** using TensorFlow and Keras to classify images into six distinct categories.  
The main objective is to design, train, and evaluate a deep learning model that can automatically extract relevant features from image data without manual feature engineering.

The pipeline includes:
- Image preprocessing and normalization  
- CNN architecture design and optimization  
- Model evaluation using accuracy and loss metrics  
- Early stopping to prevent overfitting  
- GPU acceleration for faster training
  
**Streamlit Link**: https://kanika-07cs-cnn-task1-28-10-25--app-blrnru.streamlit.app/

**Source**: https://www.kaggle.com/datasets/puneet6060/intel-image-classification/data

## 📊 Dataset Description
- The dataset consists of labeled images organized into six folders (one per class).  
- **Image Size:** All images are resized to **150x150x3** before training.
- **Classes:** Six (6) output categories, one-hot encoded for categorical classification.

## ⚙️ Data Preprocessing Steps

1. **Image Loading & Rescaling** - All pixel values are normalized from the range [0, 255] to [0, 1].

2. **Train-Test Split** - Data is divided into `train_data` and `test_data` using `ImageDataGenerator`.

3. **Batch Processing** - Images are fed into the model in batches to optimize memory and performance.

## Key Insights
* The model successfully learned complex patterns from the dataset using only convolutional and pooling layers.
* Dropout helped reduce overfitting.
* Early stopping ensured that training halted once validation loss stopped improving.

## 🚀 How to Run
1. Install Requirements - pip install -r requirements.txt
2. Run the Streamlit App - streamlit run app.py

## 🧾 Conclusion

This project demonstrates how a **Convolutional Neural Network** can efficiently classify images by learning visual patterns directly from raw pixels.
By applying **normalization, dropout, and early stopping**, the model achieved high accuracy while avoiding overfitting.

