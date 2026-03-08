# Smile Detection Project

This project implements a real-time smile detection system using computer vision and deep learning techniques. It leverages MTCNN for face detection, EfficientNet-B3 for feature extraction, and a custom neural network classifier to determine if a person is smiling or not. The system processes images from a webcam in real-time, aligns faces based on eye positions, and overlays detection results on the video feed.

The project is built using PyTorch and OpenCV, with support for GPU acceleration if available. It was trained on the GENKI-4K dataset, which contains labeled images of smiling and non-smiling faces.

## Features
- **Face Detection and Alignment**: Uses MTCNN to detect faces and aligns them based on eye keypoints for better accuracy.
- **Feature Extraction**: Employs a pre-trained EfficientNet-B3 model fine-tuned for embedding generation.
- **Smile Classification**: A custom MLP classifier on top of embeddings to predict smile/non-smile.
- **Real-Time Inference**: Webcam integration for live smile detection.
- **Data Preprocessing**: Automatic cropping, alignment, and normalization of dataset images.
- **Training with Early Stopping**: Includes data augmentation, validation, and learning rate scheduling.

## Requirements
- Python 3.8+ (tested on 3.12)
- PyTorch 1.10+ (with CUDA support for GPU)
- OpenCV (cv2)
- MTCNN (via `mtcnn` package)
- TIMM (for EfficientNet models)
- NumPy, Pillow (PIL), TQDM, Scikit-learn
- Optional: TensorFlow (for some preprocessing utilities, though PyTorch is primary)

Install dependencies using:
```
pip install torch torchvision torchaudio opencv-python mtcnn timm numpy pillow tqdm scikit-learn
```
Note: For GPU support, install PyTorch with CUDA: Follow instructions at [pytorch.org](https://pytorch.org/get-started/locally/).

## Dataset
The project uses the [GENKI-4K dataset](https://inc.ucsd.edu/mplab/401/index.php), which includes 4,000 face images labeled for smile (positive) and non-smile (negative). 

- Place the dataset in a directory named `genki4k` with subfolders `smile` and `non_smile`.
- Preprocessed (cropped and aligned) data is expected in `genki4k_cropped`.

If you don't have the dataset, download it from the official source and organize it accordingly.

## Project Structure
```
smile-detection-project/
├── genki4k_cropped/          # Preprocessed dataset directory (smile/ and non_smile/ subdirs)
├── best_effnet_b3.pth        # Fine-tuned EfficientNet-B3 model weights
├── best_model.pth            # Alternative or full model weights (if uploaded)
├── best_smile_classifier.pth # Trained classifier weights
├── model.py                  # Script for training the model
├── preprocess.py             # Script for dataset preprocessing (alignment, cropping, embedding generation)
├── webcam.py                 # Script for real-time webcam-based smile detection
└── README.md                 # This file
```

## Getting Started from GitHub
To run inference (e.g., on webcam) after cloning the project from GitHub, follow these steps. This assumes the pre-trained models (`best_effnet_b3.pth`, `best_smile_classifier.pth`, and optionally `best_model.pth`) are included in the repository.

1. **Clone the Repository**:
   ```
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```
   (Replace `your-username` and `your-repo-name` with the actual values. If models are tracked with Git LFS, they will download automatically.)

2. **Install Dependencies**:
   ```
   pip install torch torchvision torchaudio opencv-python mtcnn timm numpy pillow tqdm scikit-learn
   ```
   - For GPU support, ensure PyTorch is installed with CUDA.

3. **Run Inference on Webcam**:
   ```
   python webcam.py
   ```
   - This script opens your default webcam, detects faces using MTCNN, aligns them, extracts features with EfficientNet-B3, and classifies smiles using the loaded models.
   - Output: Live video with bounding boxes and labels (":) Smile" in green or ":| Not Smile" in red).
   - Press 'q' to quit.
   - Ensure the model files are in the project directory. The script automatically uses GPU if available, otherwise CPU.

If you encounter issues like model loading errors, verify file paths and device compatibility. The GENKI-4K dataset is not required for inference.

## Usage

### 1. Preprocess the Dataset
Run the preprocessing script to align, crop, and normalize faces from the raw GENKI-4K dataset. This generates embeddings saved in `genki4k_embeddings.pkl`.

```
python preprocess.py
```

- Input: Raw images in `genki4k/smile/` and `genki4k/non_smile/`.
- Output: Processed data in `genki4k_cropped/` (if needed) and embeddings pickle file.

Note: The script uses MTCNN for detection and OpenCV for alignment. It skips images without detectable faces.

### 2. Train the Model
Train the EfficientNet-B3 feature extractor and classifier using the preprocessed data.

```
python model.py
```

- Loads data from `genki4k_cropped/`.
- Applies data augmentation for training.
- Uses stratified split (80/20) for train/validation.
- Trains for up to 50 epochs with early stopping (patience=3) based on validation accuracy.
- Saves best models: `best_effnet_b3.pth` and `best_smile_classifier.pth`.

Expected output: Training progress with loss and accuracy metrics. Best validation accuracy is printed at the end.

### 3. Run Real-Time Detection
See the "Getting Started from GitHub" section above for details on running `webcam.py` for inference.

## Technical Details
- **Model Architecture**:
  - Feature Extractor: EfficientNet-B3 (pre-trained on ImageNet, fine-tuned last 10 layers).
  - Classifier: Linear layers (embedding_size -> 256 -> 2) with ReLU, Dropout (0.3).
- **Input Size**: 224x224 RGB images (normalized to ImageNet stats).
- **Optimizer**: Adam (lr=1e-4) with ReduceLROnPlateau scheduler.
- **Loss**: Cross-Entropy.
- **Evaluation**: Accuracy on validation set.
- **Inference Device**: Automatically uses GPU if available, falls back to CPU.
- **Face Alignment**: Rotates the face crop to make eyes horizontal, improving robustness to head tilt.

## Limitations
- Performance depends on lighting, face angle, and occlusion.
- Trained on GENKI-4K, which may not generalize perfectly to diverse ethnicities or ages.
- Real-time speed: Optimized for GPU; may be slower on CPU.
- No support for multiple faces (processes the first detected face).

## Future Improvements
- Add support for multi-face detection.
- Add confidence scores to predictions.

## License
This project is open-source under the MIT License. Feel free to use, modify, and distribute.
