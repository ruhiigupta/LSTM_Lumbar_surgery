# Needle Penetration Event Detection using LSTM

> Detecting needle tip penetration events in real-time during robot-assisted lumbar puncture surgery using a Long Short-Term Memory (LSTM) neural network.

## Overview

This project was developed at the **Electrical Engineering Department, IIT Roorkee** under **Prof. Felix Orlando**. The goal is to enhance safety and accuracy in robotic-assisted lumbar puncture procedures by automatically detecting the moment a needle tip penetrates tissue layers — using force signal data collected from experimental needle insertions.

Accurate penetration detection reduces the risk of over-insertion, which is a critical safety concern in spinal procedures.

---

## Problem Statement

In lumbar puncture surgeries, identifying the exact moment the needle penetrates the dura mater is crucial. Manual detection is subjective and error-prone. This project builds a data-driven LSTM model that classifies penetration events from real-time force sensor readings.

---

## Dataset

- **Source**: Experimental needle insertions into **chicken tissue** (as a tissue phantom)
- **Files**: 6 CSV files (`cd1.csv` to `cd6.csv`) containing time-series force readings
- **Columns used**: `Force` (input) and `Prediction` (label — binary penetration event)
- **Train/Test split**: cd4, cd5, cd6 for training → cd1, cd2 for testing

> ⚠️ Raw data files are not included in this repo due to lab data policy. Contact the author for access.

---

## Model Architecture

```
Input: (30 timesteps, 1 feature) — sliding window over Force signal

LSTM(64, activation='relu')
Dropout(0.2)
Dense(1)

Optimizer: Adam
Loss: Mean Squared Error (MSE)
```

- **Sliding window size**: 30 timesteps (`n_past = 30`)
- **Prediction horizon**: 1 step (`n_future = 1`)
- **Epochs**: 5, **Batch size**: 16, **Validation split**: 10%

---

## Results

The model successfully detects penetration events from force signal patterns. Post-prediction thresholding (`> 0.25` after MinMax scaling) converts continuous outputs into binary penetration/no-penetration labels.

The predictions are visualized against the raw force signal to evaluate timing accuracy of event detection.

---

## Repository Structure

```
lstm-needle-penetration/
│
├── notebooks/
│   └── lstm_needle_detection.ipynb   # Main training + evaluation notebook
│
├── data/                             # Placeholder (data not included)
│   └── README.md
│
├── results/                          # Plots and output figures
│
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Clone the repo
```bash
git clone https://github.com/ruhigupta/lstm-needle-penetration.git
cd lstm-needle-penetration
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add data
Place CSV files (`cd1.csv` to `cd6.csv`) in a `data/use/` directory.

### 4. Run the notebook
```bash
jupyter notebook notebooks/lstm_needle_detection.ipynb
```

---

## Dependencies

See `requirements.txt`. Key libraries:
- TensorFlow / Keras
- NumPy, Pandas
- Matplotlib, Seaborn
- Scikit-learn

---

## Author

**Ruhi Gupta**  
B.Tech. Engineering Physics, IIT Roorkee  
📧 ruhi_g@ph.iitr.ac.in  
🔗 [Codeforces: @ruhigupta](https://codeforces.com/profile/ruhigupta)

---

## Acknowledgements

- Prof. Felix Orlando, Electrical Engineering Department, IIT Roorkee
- Experimental data collected as part of robotic surgery research at IIT Roorkee
