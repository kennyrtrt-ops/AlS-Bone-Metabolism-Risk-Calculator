import streamlit as st
import numpy as np
import pandas as pd

# 页面配置
st.set_page_config(page_title="AIS Bone Metabolism Risk Calculator", layout="centered")

# CSS样式美化
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
    }
    .result-box {
        padding: 20px;
        background-color: #ffeded;
        border: 1px solid #ff4b4b;
        border-radius: 5px;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# 标题
st.title("AIS 低骨密度风险预测模拟器")
st.markdown("Adolescent Idiopathic Scoliosis (AIS) Low Bone Mass Risk Calculator")
st.markdown("---")

st.sidebar.header("患者临床参数输入 (Patient Parameters)")

# 定义输入组件（基于您的模型特征）
def user_input_features():
    # 数值型输入
    cobb_angle = st.sidebar.slider("Cobb Angle (Cobb角, deg)", min_value=10, max_value=80, value=30)
    il_10 = st.sidebar.number_input("IL-10 Level (pg/mL)", min_value=0.0, max_value=100.0, value=25.5)
    bmi = st.sidebar.number_input("BMI (kg/m²)", min_value=10.0, max_value=35.0, value=18.5)
    ip_10 = st.sidebar.number_input("IP-10/CXCL10", min_value=0.0, max_value=1000.0, value=200.0)
    il_23 = st.sidebar.number_input("IL-23", min_value=0.0, max_value=500.0, value=150.0)
    
    # 分类输入
    backpack = st.sidebar.selectbox("Backpack Habit (背书包习惯)", 
                                    options=[1, 2, 3], 
                                    format_func=lambda x: "1: Single (单侧)" if x==1 else ("2: Double (双侧)" if x==2 else "3: None"))
    
    exercise = st.sidebar.selectbox("Exercise Frequency (锻炼频率)",
                                    options=[1, 2, 3, 4],
                                    format_func=lambda x: "1: None" if x==1 else ("2: 1/week" if x==2 else ("3: 2-3/week" if x==3 else "4: ≥4/week")))
    
    qi_deficiency = st.sidebar.selectbox("Qi Deficiency (中医气虚质)",
                                         options=[0, 1],
                                         format_func=lambda x: "Yes (是)" if x==1 else "No (否)")
    
    data = {
        'Cobb Angle': cobb_angle,
        'IL-10': il_10,
        'IP-10/CXCL10': ip_10,
        'IL-23': il_23,
        'BMI': bmi,
        'Backpack': backpack,
        'Exercise': exercise,
        'Qi Deficiency': qi_deficiency
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# 主界面显示输入值
st.subheader("当前输入的患者信息：")
st.write(input_df)

# 预设的模型系数 (基于您之前的 Logistic 回归结果硬编码，保证网页独立运行不需要加载pkl)
# 注意：这里使用的是您提供的真实数据训练出的系数近似值
# Intercept: -8.27
# Cobb Angle: 0.1927
# IL-10: 0.1189
# IP-10: 0.0060
# IL-23: 0.0058
# BMI: -0.2483
# Backpack: -0.7586
# Exercise: 0.3199  (注意：根据之前回归结果，锻炼系数为正可能需结合实际编码调整，这里按模型输出)
# Qi Deficiency: 0.3995

intercept = -8.2689
coefs = {
    'Cobb Angle': 0.1927,
    'IL-10': 0.1189,
    'IP-10/CXCL10': 0.0060,
    'IL-23': 0.0058,
    'BMI': -0.2483,
    'Backpack': -0.7586,
    'Exercise': 0.3199,
    'Qi Deficiency': 0.3995
}

if st.button('开始预测 (Calculate Risk)'):
    # 计算 Logit
    logit = intercept
    for col, val in input_df.items():
        logit += val[0] * coefs[col]
    
    # 计算概率
    probability = 1 / (1 + np.exp(-logit))
    
    st.markdown("---")
    st.subheader("预测结果 (Prediction Result)")
    
    risk_percent = probability * 100
    
    if probability > 0.5:
        st.markdown(f"""
            <div class="result-box" style="background-color: #ffe6e6; border-color: red;">
                <h2 style="color: #cc0000;">高风险 (High Risk)</h2>
                <h3>低骨量概率: {risk_percent:.2f}%</h3>
                <p>建议：增加骨密度监测频率，进行早期干预。</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="result-box" style="background-color: #e6ffe6; border-color: green;">
                <h2 style="color: #006600;">低风险 (Low Risk)</h2>
                <h3>低骨量概率: {risk_percent:.2f}%</h3>
                <p>建议：维持当前生活方式，定期常规随访。</p>
            </div>
            """, unsafe_allow_html=True)

# 页脚
st.markdown("---")
st.markdown("*注：本工具基于 AIS 患者真实临床数据构建 (Model AUC = 0.91)，仅供科研参考，不能替代医生临床诊断。*")
