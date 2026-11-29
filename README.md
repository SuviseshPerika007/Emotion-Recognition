# Speech Emotion Recognition

A deep-learning application that identifies emotions from speech audio using MFCC features. It compares a Convolutional Neural Network (CNN) with an MLP baseline and provides predictions through a Streamlit web interface.

## Features

- Classifies eight emotions: neutral, calm, happy, sad, angry, fearful, disgust, and surprised
- Compares CNN and MLP models and selects the model with higher test accuracy
- Extracts MFCC audio features using Librosa
- Displays waveform and mel-spectrogram visualizations
- Shows prediction confidence and class probabilities
- Includes prediction history and analytics in the Streamlit interface

## Project Structure

```text
emotion-recognition/
├── app.py
├── train.py
├── predict.py
├── preprocess.py
├── utils.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── assets/
├── dataset/
├── model/
├── notebooks/
└── saved_models/
```

The `dataset/` and `saved_models/` folders are kept in the repository with `.gitkeep` files. Dataset audio and generated model files are not committed.

## Requirements

- Python 3.10 or 3.11 recommended
- pip
- RAVDESS speech audio dataset

## Setup (Windows PowerShell)

1. Clone the repository:

   ```powershell
   git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   cd YOUR-REPOSITORY
   ```

2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Dataset Setup

This project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset.

1. Download the Audio Speech Actors dataset from the [official RAVDESS record on Zenodo](https://zenodo.org/records/1188976).
2. Extract the audio files into the project's `dataset/` folder.
3. Keep the actor folders inside `dataset/`, for example:

   ```text
   dataset/
   ├── Actor_01/
   │   └── *.wav
   ├── Actor_02/
   │   └── *.wav
   └── ...
   ```

The preprocessing script searches recursively for WAV files.

## Train the Models

Run:

```powershell
python train.py
```

The training process extracts MFCC features when no feature cache exists, trains and evaluates the CNN and MLP models, then saves the model files and evaluation metrics in `saved_models/`.

Training time depends on your computer and available hardware.

## Run the Application

After training completes, run:

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

## Predict from a WAV File (Optional)

After training, you can also run a prediction from the terminal:

```powershell
python predict.py path\to\audio.wav
```

Use a WAV audio file as the input.

## Technology Stack

- **Programming:** Python
- **Deep Learning:** TensorFlow / Keras
- **Machine Learning:** Scikit-learn
- **Audio Processing:** Librosa, SoundFile
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Plotly
- **Web Interface:** Streamlit

## Notes

- Download and place the RAVDESS dataset locally before training.
- Run `python train.py` before using prediction features in the application.
- Trained models and generated feature caches are excluded from Git to avoid committing large generated files.
- The project predicts emotion categories from voice recordings; predictions should not be treated as definitive judgments of a person's emotional state.

## Author

**Your Name**  
GitHub: [YOUR-GITHUB-USERNAME](https://github.com/YOUR-GITHUB-USERNAME)  
LinkedIn: Add your LinkedIn profile (optional)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
