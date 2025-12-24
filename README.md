# IoT Security Monitoring: Anomaly Detection with Enhanced Machine Learning Techniques

![Python](https://img.shields.io/badge/python-v3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.28%2B-red)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-Completed-brightgreen)

## Overview
This project implements a **IoT Security Monitoring System** that detects anomalies in IoT network traffic using a **Random Forest** machine learning model. The solution is designed to assist administrators in identifying potential threats such as DDoS attacks, unauthorized access, and configuration errors in real-time.

---

## 🚀 Features
### 1. Dual Monitoring Modes
* **📊 Batch Analysis**: Upload full CSV datasets to generate a comprehensive forensic report.
* **📡 Real-Time Simulation**: Simulate live network traffic patterns to observe system behavior and anomaly detection instantly.

### 2. Advanced Visualizations
* **Interactive Bar Charts**: Frequency analysis of detected threats.
* **Donut Charts**: Modern distribution analysis with a streamlined, 2-column legend layout.
* **Live Metrics**: Real-time counters for Total Packets, Normal Traffic, and Detected Threats.

### 3. Actionable Intelligence
* **Automated Recommendations**: Maps specific anomaly types (e.g., MQTT violations) to concrete mitigation steps (e.g., "Inspect MQTT configurations").
* **Severity Grading**: Categorizes threats based on potential impact.

### 4. User-Friendly Interface
* Built with **Streamlit** for a responsive, dark-mode compatible dashboard.
* One-click CSV export for forensic logs.

---

## 🏗 System Architecture
The pipeline consists of three main stages:
1.  **Data Ingestion & Preprocessing**:
    * Automatic handling of missing values.
    * One-hot encoding for categorical features (`proto`, `service`).
    * Feature alignment to ensure compatibility with the pre-trained model.
2.  **Detection Engine**:
    * **Algorithm**: Random Forest Classifier.
    * **Input**: Preprocessed network packet features.
    * **Output**: Classification of traffic as "Normal" or specific "Anomaly Type".
3.  **Visualization Layer**:
    * Dynamic dashboards using `Streamlit` and `Matplotlib`.

---

## 📦 Requirements
* **Python**: Version 3.8+
* **Key Libraries**:
    * `streamlit`
    * `pandas`
    * `numpy`
    * `scikit-learn` (joblib)
    * `matplotlib`

## 🔧 Installation & Usage
1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run the application:**
    ```bash
    streamlit run realtime_iot_monitoring.py
    ```
3.  **Operation:**
    * Choose between **Batch Analysis** or **Real-Time Simulation** in the sidebar.