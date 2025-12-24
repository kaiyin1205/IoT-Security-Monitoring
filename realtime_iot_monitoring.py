import pandas as pd
import numpy as np
import joblib
import streamlit as st
import time
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
st.set_page_config(page_title="IoT Security Monitor", layout="wide")

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    try:
        model = joblib.load('random_forest_model.pkl')
        return model
    except FileNotFoundError:
        return None

rf_model = load_model()

# --- PRECAUTIONS DICTIONARY ---
precautions = {
    1: "Check for unauthorized access to the network.",
    2: "Monitor device configurations and logs for unusual activity.",
    3: "Inspect and secure MQTT configurations.",
    4: "Ensure encryption protocols are up-to-date.",
    5: "Update firmware on all IoT devices.",
    6: "Implement stronger authentication mechanisms.",
    7: "Analyze traffic patterns for potential Distributed Denial of Service (DDoS) attacks.",
    8: "Restrict access to sensitive devices or systems.",
    9: "Perform a full network scan for vulnerabilities.",
    10: "Isolate the affected devices from the network temporarily."
}

# --- MAIN APP ---
st.title("🛡️ IoT Security Monitoring System")

if rf_model is None:
    st.error("Model file 'random_forest_model.pkl' not found! Please train and save the model.")
    st.stop()

# --- SIDEBAR & FILE UPLOAD ---
st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload IoT Traffic Data (CSV)", type="csv")

# --- CORE LOGIC ---
if uploaded_file is not None:
    # 1. Load & Preprocess Data
    try:
        df_raw = pd.read_csv(uploaded_file)
        
        # Preprocessing 
        df = df_raw.copy()
        df = df.drop(columns=['Unnamed: 0'], errors='ignore')
        
        # One-hot encoding
        categorical_columns = ['proto', 'service']
        existing_cat_cols = [col for col in categorical_columns if col in df.columns]
        df = pd.get_dummies(df, columns=existing_cat_cols, drop_first=True)

        # Align columns with model
        if hasattr(rf_model, 'feature_names_in_'):
            model_features = rf_model.feature_names_in_
            missing_features = set(model_features) - set(df.columns)
            for col in missing_features:
                df[col] = 0
            df = df[model_features] # Reorder columns
        
        st.sidebar.success("Data Preprocessing Complete!")
        
        # 2. Select Mode
        mode = st.radio(
            "Select Monitoring Mode:",
            ("📊 Batch Analysis (Full Report)", "📡 Real-Time Simulation"),
            horizontal=True
        )
        
        st.divider()

        # --- MODE 1: BATCH ANALYSIS (Cũ) ---
        if mode == "📊 Batch Analysis (Full Report)":
            st.subheader("Comprehensive Security Report")
            
            if st.button("Run Full Analysis"):
                with st.spinner("Analyzing all packets..."):
                    predictions = rf_model.predict(df)
                    
                    # Metrics
                    total = len(predictions)
                    anomalies = np.sum(predictions != 0)
                    normal = total - anomalies
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Packets", total)
                    col2.metric("Normal Traffic", normal)
                    col3.metric("Anomalies Detected", int(anomalies), delta_color="inverse")
                    
                    # Charts & Details
                    if anomalies > 0:
                        st.subheader("Anomaly Distribution")
                        
                        # Prepare data for charts
                        unique, counts = np.unique(predictions[predictions != 0], return_counts=True)
                        anomaly_labels = [f"Type {x}" for x in unique]
                        
                        chart_col1, chart_col2 = st.columns([1, 1])
                        
                        # Bar Chart
                        with chart_col1:
                            st.caption("Frequency (Count)")
                            st.bar_chart(pd.DataFrame({'Count': counts}, index=anomaly_labels))
            
                            
                        # --- Pie Chart (Matplotlib) ---
                        # --- Pie Chart (Matplotlib) ---
                        with chart_col2:
                            st.caption("Distribution (%)")
                            # 1. Rút gọn độ dài block:
                            # Sử dụng figsize hình chữ nhật ngang (ví dụ: 4.5 x 2.2 inch) thay vì hình vuông (3x3).
                            # Điều này giúp biểu đồ dẹt hơn và không chiếm nhiều chiều cao trang.
                            fig, ax = plt.subplots(figsize=(4.5, 2.2))

                            # Tạo palette màu để đảm bảo sự đồng bộ và dễ nhìn
                            colors = plt.get_cmap('tab10')(np.linspace(0, 1, len(counts)))

                            wedges, texts, autotexts = ax.pie(
                                counts,
                                autopct='%1.1f%%',
                                startangle=90,
                                colors=colors, # Sử dụng màu đã tạo
                                # Tăng cỡ chữ bên trong pie lên (ví dụ: 7) và làm đậm màu trắng cho dễ đọc trên nền màu
                                textprops=dict(color="black", fontsize=4),
                                pctdistance=0.85, # Đặt vị trí số %
                            )

                            ax.axis('equal')

                            # 2. Chỉnh sửa ghi chú (Legend): Đẹp, đồng bộ, 2 cột
                            ax.legend(
                                wedges,
                                anomaly_labels,
                                title="Anomaly Types",
                                title_fontsize=7,   # Cỡ chữ tiêu đề legend
                                loc="center left",  # Điểm neo bên trái giữa của legend box
                                # bbox_to_anchor=(x, y): Đặt legend ngay sát bên phải biểu đồ tròn.
                                # Điều chỉnh x=1.0 sẽ đẩy nó ra sát mép phải của khung hình.
                                bbox_to_anchor=(0.98, 0.5),
                                ncol=2,             # --- QUAN TRỌNG: Sắp xếp thành 2 cột ---
                                fontsize=7,         # Cỡ chữ nội dung phù hợp (không quá bé như 4)
                                frameon=False,      # Bỏ khung viền để nhìn hiện đại và thoáng hơn
                                columnspacing=0.8,  # Khoảng cách giữa 2 cột
                                handletextpad=0.4   # Khoảng cách giữa màu và chữ
                            )

                            # Tự động căn chỉnh lề để không bị cắt nội dung
                            plt.tight_layout()

                            st.pyplot(fig)
                            plt.close(fig) # Giải phóng bộ nhớ sau khi vẽ
                            
                        # Detailed Table... (Phần code bên dưới giữ nguyên)
                        st.subheader("Types of Anomalies Detected and Recommended Precautions")

                        detail_df = pd.DataFrame({
                            'Anomaly Type': anomaly_labels,
                            'Count': counts,
                            'Recommended Action': [precautions.get(x, "Contact Admin") for x in unique]
                        })
                        st.table(detail_df)
                        
                        # Download CSV
                        result_df = pd.DataFrame({'Index': df_raw.index, 'Prediction': predictions})
                        csv = result_df[result_df['Prediction'] != 0].to_csv(index=False).encode('utf-8')
                        st.download_button("Download Anomaly Report", csv, "anomalies.csv", "text/csv")
                    else:
                        st.success("No anomalies detected in the uploaded file.")

        # --- MODE 2: REAL-TIME SIMULATION  ---
        elif mode == "📡 Real-Time Simulation":
            st.subheader("Live Traffic Monitoring Simulation")
            
            # Settings cho Simulation
            col_set1, col_set2 = st.columns(2)
            with col_set1:
                num_packets = st.slider("Number of packets to simulate:", min_value=10, max_value=1000, value=50)
            with col_set2:
                speed = st.slider("Simulation Speed (seconds per packet):", 0.01, 1.0, 0.1)
            
            start_btn = st.button("▶️ Start Simulation")
            
            if start_btn:
                # --- (RANDOM SAMPLING) ---
                if len(df) < num_packets:
                    st.warning(f"File only has {len(df)} rows. Simulating all rows.")
                    sample_df = df
                else:
                    sample_df = df.sample(n=num_packets, random_state=None) # random_state=None 
                
                data_array = sample_df.to_numpy()
                original_indices = sample_df.index 
                
                # UI Layout
                m_col1, m_col2, m_col3 = st.columns(3)
                with m_col1: metric_total = st.empty()
                with m_col2: metric_anomaly = st.empty()
                with m_col3: metric_status = st.empty()
                
                log_placeholder = st.empty()
                progress_bar = st.progress(0)
                
                # Variables
                count_total = 0
                count_anomaly = 0
                logs = []
                
                # Simulation Loop
                for i in range(len(data_array)):
                    row = data_array[i].reshape(1, -1)
                    pred = rf_model.predict(row)[0]
                    idx_in_file = original_indices[i]
                    
                    count_total += 1
                    
                    # Status Logic
                    if pred == 0:
                        status_msg = "Normal"
                        status_color = "green"
                    else:
                        status_msg = f"⚠️ ANOMALY (Type {pred})"
                        status_color = "red"
                        count_anomaly += 1
                        
                        action = precautions.get(pred, "Check System")
                        timestamp = time.strftime("%H:%M:%S")
                        logs.append(f"[{timestamp}] Packet ID #{idx_in_file}: Found Type {pred} -> {action}")
                    
                    # Update Metrics
                    metric_total.metric("Scanned", count_total)
                    metric_anomaly.metric("Threats", count_anomaly, delta_color="inverse")
                    metric_status.markdown(f":{status_color}[**{status_msg}**]")
                    
                    # Update Log (Show last 5)
                    if logs:
                        log_placeholder.code("\n".join(logs[-5:]), language="yaml")
                    else:
                        log_placeholder.info("Waiting for traffic...")
                    
                    # Delay & Progress
                    time.sleep(speed)
                    progress_bar.progress((i + 1) / len(data_array))
                
                st.success("Simulation Finished!")
                if count_anomaly > 0:
                    st.error(f"Session Result: {count_anomaly} threats detected out of {count_total} packets scanned.")

    except Exception as e:
        st.error(f"Error processing file: {e}")
else:
    st.info("Please upload a CSV file from the sidebar to begin.")

# Footer
st.write("---")
st.caption("Final Project: IoT Security Monitoring System")