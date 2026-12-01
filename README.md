# 🏃 PCA-Based Compression of Wearable Sensor Data
### Exploring Movement Patterns and Efficiency Through Dimensionality Reduction

<p align="center">
  <strong>SIH26047 | Machine Learning • Principal Component Analysis • Wearable Sensor Analytics</strong>
</p>

---

## 📌 Overview

Wearable devices continuously collect large amounts of motion and physiological data through sensors such as accelerometers, gyroscopes, and heart-rate monitors. While this data provides valuable information about human movement, its high dimensionality introduces challenges in storage, processing, visualization, and interpretation.

This project explores the application of **Principal Component Analysis (PCA)** to compress multi-channel wearable sensor data while retaining as much meaningful information as possible.

Using the **PAMAP2 Physical Activity Monitoring Dataset**, the project extracts statistical and frequency-domain features from wearable sensor measurements, applies PCA for dimensionality reduction, and investigates whether the resulting compressed feature space can distinguish efficient movement from inefficient movement.

The project goes beyond conventional dimensionality reduction by examining an important research question:

> Can wearable motion sensors reveal how efficiently a person performs an activity, rather than simply how intensely they move?

The investigation evaluates multiple definitions of movement efficiency, compares machine learning performance using original and PCA-compressed features, and visualizes the underlying movement patterns through an interactive Streamlit application called **MoveMap**.

### ✨ Key Highlights

- **288-dimensional feature extraction** from multi-channel wearable sensor measurements.
- PCA-based dimensionality reduction with configurable variance retention.
- Approximately **3.5× compression** while preserving 95% of the original variance.
- Reconstruction error analysis using RMSE.
- Analysis of principal component loadings to understand which sensors contribute most to movement patterns.
- Comparison of raw and compressed features using machine learning classifiers.
- Leave-One-Subject-Out (LOSO) evaluation to examine generalization across individuals.
- Investigation of three different movement-efficiency labeling approaches.
- Interactive Streamlit dashboard for exploring compression, movement patterns, and experimental results.

---

## 🎯 Problem Statement

Wearable sensor systems generate high-dimensional time-series data across multiple body locations and sensor types.

Processing every individual measurement can be computationally expensive and makes it difficult to identify the most important movement characteristics.

Furthermore, identifying movement efficiency is more complicated than identifying movement intensity.

For example, two individuals may perform the same physical activity at different effort levels. A person producing more movement output does not necessarily perform that movement more efficiently.

The project addresses two interconnected problems:

1. **Data Compression:** Can PCA reduce the dimensionality of wearable sensor features without significantly sacrificing useful information?

2. **Movement Efficiency Analysis:** Can the compressed sensor representation distinguish efficient and inefficient movement patterns, independently of overall movement intensity?

---

## 🎯 Project Objectives

1. Process multi-channel wearable sensor data obtained from the PAMAP2 dataset.
2. Extract meaningful statistical and frequency-domain features from time-series measurements.
3. Reduce feature dimensionality using Principal Component Analysis.
4. Measure the trade-off between compression ratio, retained variance, and reconstruction error.
5. Interpret principal components to identify the sensor measurements that contribute most to movement variation.
6. Investigate whether PCA-compressed features preserve the predictive performance of the original feature set.
7. Develop multiple efficiency-labeling strategies using movement output and heart-rate information.
8. Evaluate whether movement efficiency can be identified independently of movement intensity.
9. Build an interactive visualization application to make the results accessible and interpretable.

---

## 📊 Dataset

### PAMAP2 Physical Activity Monitoring Dataset

The project uses the **PAMAP2 Physical Activity Monitoring Dataset**, introduced by Reiss and Stricker (2012).

Dataset source:

[UCI Machine Learning Repository – PAMAP2 Physical Activity Monitoring](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)

PAMAP2 contains physical activity measurements collected from participants wearing multiple inertial measurement units (IMUs) and a heart-rate monitor.

### Sensor Configuration

The dataset includes three wearable IMU locations:

| Sensor Location | Description |
|---|---|
| Hand | Captures movement of the hand and arm |
| Chest | Captures upper-body and torso movement |
| Ankle | Captures lower-body and leg movement |

Each IMU provides multiple measurement channels, including:

- Three-axis accelerometer measurements.
- Three-axis gyroscope measurements.
- Magnetometer measurements.
- Additional orientation and sensor measurements where available.

Heart-rate measurements are also used to support the investigation of movement effort and physiological cost.

### Activities

The dataset contains a variety of physical activities, including:

- Walking
- Running
- Cycling
- Nordic walking
- Ascending stairs
- Descending stairs
- Rope jumping
- Sitting
- Standing
- Lying
- Vacuum cleaning
- Ironing

These activities provide a range of movement patterns, from relatively stationary postures to high-intensity physical activities.

### Dataset Preparation

The dataset is not included directly in this repository because of its size.

Download the dataset from the UCI repository and extract the protocol files into:

```text
data/
└── raw/
    ├── subject101.dat
    ├── subject102.dat
    ├── subject103.dat
    └── ...
```

The data-loading pipeline processes the available protocol files, performs cleaning and prepares the measurements for feature extraction.

---

## ⚙️ Methodology and Workflow

The project follows a multi-stage machine learning pipeline.

```text
        PAMAP2 Dataset
               |
               v
      Data Loading & Cleaning
               |
               v
       Time-Series Processing
               |
               v
        Feature Extraction
       288 Features / Window
               |
               v
       Feature Standardization
               |
               v
      Principal Component Analysis
               |
               v
       Dimensionality Reduction
               |
          +----+----+
          |         |
          v         v
     Compression  Efficiency
      Analysis     Analysis
          |         |
          v         v
     Reconstruction  Machine Learning
       Evaluation     Evaluation
          |         |
          +----+----+
               |
               v
       Visualization & Results
               |
               v
          MoveMap App
```

### 1. Data Loading and Preprocessing

The first stage loads the PAMAP2 protocol files and prepares the wearable sensor measurements.

The preprocessing stage focuses on:

- Reading individual subject recordings.
- Handling missing or invalid measurements.
- Cleaning the sensor data.
- Preparing sensor channels for consistent feature extraction.
- Retaining subject and activity information for later analysis.

Subject and activity metadata are preserved because they are important for both efficiency labeling and model evaluation.

### 2. Time-Series Windowing

Continuous sensor measurements are divided into fixed-length overlapping windows.

The project uses:

| Parameter | Value |
|---|---|
| Window duration | 5.12 seconds |
| Window overlap | 50% |
| Window shift | 2.56 seconds |

Windowing allows the system to represent movement as a sequence of smaller, analyzable segments.

Instead of treating every sensor reading independently, the system extracts a collection of features describing the movement occurring within each window.

### 3. Feature Extraction

For every window, statistical and frequency-domain characteristics are extracted from the sensor channels.

The project uses eight feature types:

| Feature | Purpose |
|---|---|
| Mean | Average sensor measurement |
| Standard Deviation | Measures variation in movement |
| Minimum | Lowest observed measurement |
| Maximum | Highest observed measurement |
| Energy | Represents signal magnitude and intensity |
| Interquartile Range (IQR) | Measures the spread of measurements |
| Dominant Frequency | Identifies the strongest frequency component |
| Spectral Entropy | Describes the distribution of signal energy across frequencies |

The resulting feature representation consists of:

**36 sensor channels × 8 features = 288 features per window.**

These 288-dimensional feature vectors form the input to the dimensionality reduction pipeline.

### 4. Principal Component Analysis (PCA)

Principal Component Analysis is the primary dimensionality reduction technique used in this project.

PCA transforms correlated input features into a smaller set of uncorrelated variables known as principal components.

Each principal component represents a direction of maximum remaining variance in the feature space.

The main steps are:

1. Standardize the extracted features.
2. Calculate the covariance structure of the standardized data.
3. Identify eigenvectors and eigenvalues.
4. Rank components according to explained variance.
5. Select the number of components required to retain a desired percentage of variance.
6. Transform the original feature vectors into the reduced-dimensional representation.

The transformation can be expressed as:

\[
Z = XW
\]

Where:

- \(X\) represents the standardized feature matrix.
- \(W\) represents the selected principal component directions.
- \(Z\) represents the compressed feature representation.

The number of retained components can be adjusted depending on the desired information retention.

### 5. Compression and Reconstruction Evaluation

Dimensionality reduction introduces a trade-off between storage efficiency and information loss.

To evaluate this trade-off, the project examines:

- Explained variance ratio.
- Cumulative explained variance.
- Number of retained principal components.
- Compression ratio.
- Percentage of dimensionality reduction.
- Reconstruction Root Mean Square Error (RMSE).

The reconstruction process approximates the original standardized data using only the retained principal components.

\[
\hat{X} = Z_k W_k^T
\]

The reconstruction error is measured using:

\[
RMSE =
\sqrt{
\frac{1}{N D}
\sum_{i=1}^{N}
\sum_{j=1}^{D}
(X_{ij}-\hat{X}_{ij})^2
}
\]

Where:

- \(N\) is the number of observations.
- \(D\) is the original number of features.
- \(X\) represents the original standardized features.
- \(\hat{X}\) represents the reconstructed features.

A lower RMSE indicates that the compressed representation retains more information from the original feature space.

---

## 🧠 Movement Efficiency Analysis

An important aspect of this project is investigating whether movement efficiency can be distinguished using wearable sensor information.

Movement efficiency is not directly provided as a ground-truth label in the PAMAP2 dataset.

Therefore, the project investigates different proxy-labeling strategies using movement output and heart-rate cost.

### Efficiency Label V1 – Activity-Level Comparison

The first approach compares movement output against the median output for a given activity across participants.

Windows producing above-median output are classified as efficient, while those below the median are classified as inefficient.

This provides an initial baseline but does not account for individual differences between participants.

### Efficiency Label V2 – Subject and Activity Comparison

The second approach introduces subject-specific comparisons.

Instead of comparing every participant against a shared activity-level reference, it compares movement output relative to the individual's activity-specific performance.

Heart-rate cost is also incorporated into the efficiency analysis.

However, this approach still has an important limitation: the resulting efficiency labels are strongly associated with movement intensity.

The investigation found approximately 76% agreement between this labeling approach and a movement-intensity-based comparison.

This suggests that the label captures a substantial amount of movement intensity rather than purely measuring physiological efficiency.

### Efficiency Label V3 – Intensity-Independent Efficiency

The third approach attempts to address the intensity-related bias.

It investigates heart-rate cost relative to the expected physiological cost for a given level of movement output.

The objective is to distinguish between:

- Producing more movement output.
- Producing movement output at a lower-than-expected physiological cost.

This provides a stricter test of whether wearable motion features can identify efficiency independently of overall effort.

The results show that this is considerably more challenging than conventional movement classification.

---

## 🤖 Machine Learning and Evaluation

The project evaluates whether dimensionality reduction preserves useful information for downstream machine learning tasks.

### Evaluation Techniques

**K-Means Clustering**

K-Means is used to investigate whether movement patterns form distinguishable clusters in the feature space.

Clustering is performed within activity groups to reduce the influence of obvious differences between unrelated activities.

The Adjusted Rand Index (ARI) is used to assess clustering agreement with the efficiency labels.

**Classification Models**

The project compares classification performance using original and PCA-compressed features.

The evaluation includes logistic regression and other configured classification experiments.

The following metrics are considered:

- Accuracy
- F1-score
- Clustering Adjusted Rand Index

**Leave-One-Subject-Out (LOSO) Validation**

A particularly important part of the evaluation is Leave-One-Subject-Out cross-validation.

Instead of randomly dividing individual windows into training and testing sets, LOSO validation holds out an entire participant.

This means the model is trained on the available participants and evaluated on a participant it has not previously encountered.

This evaluation strategy helps investigate whether the learned movement representations generalize across different individuals rather than simply memorizing participant-specific patterns.

---

## 📈 Experimental Results

The experiments reveal two important findings: PCA provides effective dimensionality reduction, but identifying movement efficiency independently of intensity remains difficult.

### 1. PCA Compression Performance

The project starts with 288 extracted features per window.

| Metric | Result |
|---|---:|
| Original feature dimensions | 288 |
| Components at 95% variance | 82 |
| Compression ratio | Approximately 3.5× |
| Reconstruction RMSE | 0.222 |
| Components at 99% variance | 145 |
| Compression ratio at 99% variance | Approximately 2.0× |
| Reconstruction RMSE at 99% variance | 0.099 |

At 95% variance retention, the feature space is reduced from 288 dimensions to 82 dimensions.

This represents a substantial reduction in dimensionality while preserving most of the variance in the original feature representation.

Increasing the retained variance to 99% requires more components but results in a lower reconstruction error.

### 2. Principal Component Interpretation

The first principal component (PC1) explains approximately **35.5% of the total variance**.

Analysis of the component loadings indicates that PC1 is strongly associated with overall movement intensity.

In particular, accelerometer variability and energy measurements from the ankle and chest contribute substantially to this component.

This demonstrates that PCA does not simply compress the data: it also provides an opportunity to investigate the underlying characteristics of human movement.

### 3. Classification Performance

The experiments compare machine learning models trained using:

- Original 288-dimensional feature representations.
- PCA-compressed feature representations.

Using Leave-One-Subject-Out evaluation, PCA-compressed features generally perform within approximately two F1-score points of the corresponding raw-feature models.

This indicates that the dimensionality reduction process retains much of the information useful for the evaluated classification tasks.

### 4. Efficiency Detection Performance

The results become more interesting when examining the different efficiency-labeling approaches.

| Experiment | Observation |
|---|---|
| V1 – Activity-level label | Initial efficiency proxy |
| V2 – Subject-specific label | Approximately 76% agreement with movement-intensity comparison |
| V3 – Intensity-independent label | Approximately 52–54% classification accuracy |
| V3 clustering | Adjusted Rand Index close to 0 |

The V3 results indicate that the available IMU-derived features do not provide a strong, reliably detectable efficiency signal under the selected intensity-independent proxy.

This is an important research finding.

The project demonstrates that retaining 95% of the variance in sensor data does not automatically mean retaining information about every specific concept of interest.

In particular, the principal sources of variation in wearable movement data may describe movement intensity rather than physiological efficiency.

---

## 🖥️ MoveMap – Interactive Visualization Application

The project includes an interactive Streamlit application called **MoveMap**.

MoveMap allows users to explore the PCA pipeline, investigate the compressed feature space, and understand the experimental results through interactive visualizations.

### Application Features

**1. Start Here**

Provides an overview of the dataset, number of windows, feature dimensions, compression ratio, and reconstruction error.

**2. Compression Lab**

Allows users to experiment with different variance-retention targets and component counts.

Visualizations include:

- Cumulative explained variance.
- PCA scree plot.
- Compression ratio.
- Storage reduction.
- Reconstruction RMSE.

Users can also download the compressed dataset as a CSV file.

**3. Movement Map**

Provides an interactive scatter plot of movement windows in PCA space.

Users can explore movement patterns by changing:

- Principal components used for the X and Y axes.
- Activity.
- Participant.
- Efficiency label.
- Movement output.
- Heart-rate cost.

**4. What Drives the PCs**

Explores the principal component loadings to identify which sensor locations, sensor types, and extracted statistics contribute most to each component.

**5. Efficiency Label Lab**

Compares the different efficiency-labeling strategies and investigates their relationship with movement output and heart-rate cost.

**6. Window Inspector**

Allows users to examine an individual movement window, compare original and reconstructed features, and inspect its location within the PCA space.

**7. Results and Verdict**

Displays saved classification metrics and allows users to explore the performance of original and compressed feature representations.

### Launching MoveMap

After installing the dependencies and generating the required processed data, run:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📁 Project Structure

The repository is organized into separate modules for data processing, feature extraction, PCA, evaluation, visualization, and experimentation.

```text
PCA-compression-of-wearable-sensor-data/
│
├── app.py
│
├── main.py
│
├── requirements.txt
│
├── README.md
│
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── pca_compress.py
│   ├── evaluate.py
│   ├── diagnostics.py
│   ├── experiments*.py
│   └── ...
│
├── outputs/
│   ├── classifier_metrics.csv
│   ├── classifier_metrics_v2.csv
│   ├── classifier_metrics_v3.csv
│   └── ...
│
└── data/
    ├── raw/
    └── processed/
```

### Main Components

| File / Directory | Responsibility |
|---|---|
| `app.py` | Interactive Streamlit application |
| `main.py` | Project entry-point file |
| `requirements.txt` | Python dependencies |
| `src/data_loader.py` | Loads and preprocesses PAMAP2 data |
| `src/features.py` | Performs windowing and feature extraction |
| `src/pca_compress.py` | Generates efficiency labels and performs PCA |
| `src/evaluate.py` | Evaluates clustering and classification |
| `src/diagnostics.py` | Investigates label quality and possible confounding factors |
| `src/experiments*.py` | Additional experiments and ablation studies |
| `outputs/` | Stores generated evaluation results and visualizations |
| `data/raw/` | Contains downloaded raw dataset files |
| `data/processed/` | Contains generated feature matrices and metadata |

*Note: The wildcard entries represent additional experiment and output files rather than an exhaustive file listing.*

---

## 🚀 Installation and Execution

### Prerequisites

- Python 3.9 or newer recommended.
- pip package manager.
- Git.
- PAMAP2 dataset downloaded from the UCI repository.

### Step 1: Clone the Repository

```bash
git clone https://github.com/VikramankSingh/PCA-compression-of-wearable-sensor-data.git
```

Navigate into the project:

```bash
cd PCA-compression-of-wearable-sensor-data
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the Dataset

Download PAMAP2 from:

https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring

Extract the protocol files into:

```text
data/raw/
```

### Step 5: Run the Processing Pipeline

Execute the scripts from the project root directory:

```bash
python src/data_loader.py
python src/features.py
python src/pca_compress.py
python src/diagnostics.py
python src/experiments3.py
```

The pipeline generates processed feature data and metadata required by the visualization application.

Additional evaluation scripts can be executed as required:

```bash
python src/evaluate.py
```

### Step 6: Launch the Interactive Application

```bash
streamlit run app.py
```

MoveMap will launch in your default browser.

---

## ⚠️ Limitations

Although the project demonstrates effective dimensionality reduction and provides useful insights into wearable sensor data, several limitations should be considered.

**1. Limited Number of Participants**

The experiments use the available PAMAP2 participants, with nine subjects represented in the current analysis. This limits the extent to which the findings can be generalized to a wider population.

**2. Efficiency Is a Proxy, Not Ground Truth**

The dataset does not directly provide objectively measured movement-efficiency labels.

The project constructs efficiency proxies using movement output and heart-rate cost. Therefore, the classification results should not be interpreted as definitive measurements of physiological efficiency.

**3. Heart-Rate Response Delay**

Heart rate does not respond instantaneously to changes in physical activity. Physiological response delays can introduce inaccuracies when associating heart-rate measurements with short movement windows.

**4. Movement Intensity Confounding**

Some efficiency-labeling strategies remain strongly associated with movement intensity.

Consequently, a model may appear to identify efficient movement when it is primarily identifying differences in how intensely participants move.

**5. PCA Prioritizes Variance**

PCA is an unsupervised dimensionality reduction technique. It preserves directions of high variance rather than specifically preserving information relevant to a target classification task.

A feature that contributes little to total variance may still contain useful information for a particular prediction objective.

---

## 🔮 Future Improvements

Potential extensions of this work include:

- Increasing the number and diversity of participants.
- Incorporating additional wearable datasets for external validation.
- Investigating more reliable physiological efficiency measurements.
- Exploring time-series dimensionality reduction methods.
- Comparing PCA with nonlinear techniques such as Autoencoders.
- Investigating supervised dimensionality reduction methods.
- Improving heart-rate alignment and physiological response modeling.
- Exploring subject-independent feature normalization strategies.
- Evaluating additional classification and clustering algorithms.
- Investigating whether sensor fusion can improve efficiency estimation.
- Extending MoveMap with additional model comparisons and diagnostic visualizations.

---

## 📚 References

1. Reiss, A., & Stricker, D. (2012). *Introducing a New Benchmarked Dataset for Activity Monitoring*. 16th IEEE International Symposium on Wearable Computers (ISWC).

2. [PAMAP2 Physical Activity Monitoring Dataset – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)

3. Jolliffe, I. T., & Cadima, J. (2016). *Principal Component Analysis: A Review and Recent Developments*. Philosophical Transactions of the Royal Society A.

4. [Scikit-learn Documentation – Principal Component Analysis](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)

5. [Scikit-learn Documentation – Model Evaluation](https://scikit-learn.org/stable/model_evaluation.html)

---

## 👨‍💻 Author and Project Information

**Project:** PCA-Based Compression of Wearable Sensor Data for Movement-Efficiency Visualization

**Project Identifier:** SIH26047

**GitHub Repository:** [PCA-compression-of-wearable-sensor-data](https://github.com/VikramankSingh/PCA-compression-of-wearable-sensor-data)

**Author:** [VikramankSingh](https://github.com/VikramankSingh)

**Technologies Used:**

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Altair
- Principal Component Analysis
- K-Means Clustering
- Logistic Regression

---

## 📜 Acknowledgements

The project uses the publicly available PAMAP2 dataset provided by the original researchers.

Development involved AI-assisted coding and research support.

---

<p align="center">
  <strong>Reducing Dimensions. Understanding Movement. Exploring Efficiency.</strong>
  <br>
  <sub>Built to investigate what wearable sensor data can reveal — and where its limitations begin.</sub>
</p>