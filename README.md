# Smart Grid Anomaly Detection Project

## Project Overview
This project implements a machine learning pipeline to detect electrical anomalies (such as voltage sags, frequency deviations, and line overloads) in a simulated smart grid environment.

## Technologies Used
- **Languages/Frameworks:** Python, PyTorch
- **Data/Math:** NumPy, Pandas
- **Machine Learning:** Scikit-Learn
- **Version Control:** Git

## Project Modules

- `src/simulation.py` - Smart grid data simulation utilities.
- `src/model.py` - Machine learning and deep learning model definitions.
- `data/` - Dataset storage for raw and processed grid data.
- `notebooks/` - Exploratory analysis and experiment notebooks.
- `requirements.txt` - Python package dependencies.

## Key Results
- **Isolation Forest Baseline:** Achieved a **92% F1-score** in identifying injected faults.
- **Deep Learning Component:** Implemented an **LSTM Autoencoder** to detect anomalies through reconstruction error analysis, allowing for temporal pattern recognition in time-series grid data.
