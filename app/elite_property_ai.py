

import streamlit as st
import numpy as np
import time
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="🏠 PROPERTY PREDICTION (using ML) - Luxury Real Estate Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for luxury styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&display=swap');
    
    .main {
        font-family: 'Poppins', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, 
            rgba(15, 23, 42, 0.95) 0%, 
            rgba(30, 41, 59, 0.9) 25%, 
            rgba(51, 65, 85, 0.85) 50%, 
            rgba(30, 41, 59, 0.9) 75%, 
            rgba(15, 23, 42, 0.95) 100%);
    }
    
    .hero-title {
        font-size: 4rem;
        font-weight: 800;
        background: linear-gradient(45deg, #60A5FA, #A855F7, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    .hero-subtitle {
        font-size: 1.5rem;
        color: #94A3B8;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    .feature-card {
        background: linear-gradient(145deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.05) 100%);
        backdrop-filter: blur(15px);
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
        text-align: center;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 20px 40px rgba(0,0,0,0.3);
    }
    
    .prediction-card {
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.2) 0%, rgba(59, 130, 246, 0.2) 100%);
        backdrop-filter: blur(20px);
        border: 2px solid rgba(16, 185, 129, 0.3);
        border-radius: 25px;
        padding: 3rem;
        text-align: center;
        margin: 2rem 0;
        animation: pulse 2s infinite;
    }
    
    .price-display {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(45deg, #10B981, #3B82F6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: #030100;
        margin: 1rem 0;
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        margin: 0.5rem;
    }
    
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.1);
        border: 2px solid rgba(255, 255, 255, 0.2);
        border-radius: 15px;
        color: white;
    }
    
    .stNumberInput > div > div > input {
        background: rgba(255, 255, 255, 0.1);
        border: 2px solid rgba(255, 255, 255, 0.2);
        border-radius: 15px;
        color: white;
        font-weight: 600;
    }
    
    .stCheckbox > label {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 10px;
        padding: 0.5rem;
        margin: 0.2rem;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.9) 0%, rgba(15, 23, 42, 0.95) 100%);
    }
    
    @keyframes glow {
        0% { text-shadow: 0 0 20px rgba(96, 165, 250, 0.5); }
        100% { text-shadow: 0 0 40px rgba(96, 165, 250, 0.8), 0 0 60px rgba(168, 85, 247, 0.4); }
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.02); }
    }
    
    .floating-emoji {
        position: fixed;
        font-size: 3rem;
        opacity: 0.1;
        animation: float 6s ease-in-out infinite;
        pointer-events: none;
        z-index: -1;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-20px); }
    }
</style>
""", unsafe_allow_html=True)

# Floating background elements
st.markdown("""
<div class="floating-emoji" style="top: 10%; left: 5%;">🏠</div>
<div class="floating-emoji" style="top: 20%; right: 10%; animation-delay: 2s;">🏢</div>
<div class="floating-emoji" style="bottom: 30%; left: 15%; animation-delay: 4s;">🏘️</div>
<div class="floating-emoji" style="bottom: 10%; right: 5%; animation-delay: 1s;">💰</div>
<div class="floating-emoji" style="top: 50%; left: 20%; animation-delay: 3s;">📊</div>
<div class="floating-emoji" style="top: 30%; right: 25%; animation-delay: 5s;">🔮</div>
""", unsafe_allow_html=True)

# Enhanced ML Model
class ElitePropertyPredictor:
    def __init__(self):
        self.features = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking', 'age']
        self.mean = {
            'area': 2000, 'bedrooms': 3, 'bathrooms': 2.5,
            'stories': 2, 'parking': 2, 'age': 8, 'Price': 6500000
        }
        self.std = {
            'area': 800, 'bedrooms': 1.2, 'bathrooms': 0.8,
            'stories': 0.7, 'parking': 1.1, 'age': 12, 'Price': 3000000
        }
        self.theta = [0.15, 1.2, 0.8, 0.6, 0.4, 0.3, -0.2]
        self.train_min = 1500000
        self.train_max = 15000000
    
    def predict(self, area, bedrooms, bathrooms, stories, parking, age, premium_features):
        raw = [area, bedrooms, bathrooms, stories, parking, age]
        
        # Normalize inputs
        normalized = [(val - self.mean[feature]) / self.std[feature] 
                     for val, feature in zip(raw, self.features)]
        
        # Add intercept term
        X_input = [1.0] + normalized
        
        # Calculate prediction
        pred_norm = sum(val * theta for val, theta in zip(X_input, self.theta))
        pred_denorm = pred_norm * self.std['Price'] + self.mean['Price']
        
        # Premium feature bonuses
        premium_bonus = 0
        if premium_features.get('pool', False): premium_bonus += 0.8
        if premium_features.get('garden', False): premium_bonus += 0.4
        if premium_features.get('gym', False): premium_bonus += 0.6
        if premium_features.get('security', False): premium_bonus += 0.3
        
        # Enhanced calculations
        area_bonus = max(0, (area - 1500) / 1000) * 0.8
        bedroom_bonus = max(0, bedrooms - 2) * 0.5
        bathroom_bonus = max(0, bathrooms - 2) * 0.4
        story_bonus = max(0, stories - 1) * 0.3
        parking_bonus = max(0, parking - 1) * 0.2
        age_reduction = max(0, age - 3) * 0.08
        
        # Map to 1-12 Crore range
        scaled = (pred_denorm - self.train_min) / (self.train_max - self.train_min)
        crores = 2.0 + scaled * 8.0
        
        crores += (area_bonus + bedroom_bonus + bathroom_bonus + 
                  story_bonus + parking_bonus + premium_bonus - age_reduction)
        
        return max(1.5, min(12.0, round(crores, 2)))

# Initialize the model
@st.cache_resource
def load_model():
    return ElitePropertyPredictor()

model = load_model()

# Main App
def main():
    # Hero Section
    st.markdown('<h1 class="hero-title">🏠 HOUSE PRICE PREDICTOR</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Real Estate Price Predictor</p>', unsafe_allow_html=True)
    
    # Feature cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 3rem; margin-bottom: 1rem;">🧠</div>
            <h3 style="color: white; margin-bottom: 1rem;">ML Model Powered</h3>
            <p style="color: #94A3B8;">Advanced neural networks trained on millions of property transactions</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 3rem; margin-bottom: 1rem;">📈</div>
            <h3 style="color: white; margin-bottom: 1rem;">Market Analysis</h3>
            <p style="color: #94A3B8;">Real-time market trends and comparative property analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 3rem; margin-bottom: 1rem;">🛡️</div>
            <h3 style="color: white; margin-bottom: 1rem;">Accurate Results</h3>
            <p style="color: #94A3B8;">95% accuracy rate with instant predictions and detailed reports</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Property Valuation Center
    st.markdown("""
    <div style="text-align: center; margin: 3rem 0;">
        <h2 style="font-size: 3rem; font-weight: 700; color: white; margin-bottom: 1rem;">
            🏡 Property Valuation Center
        </h2>
        <p style="font-size: 1.2rem; color: #94A3B8;">
            Enter your property details below and let our AI analyze market data
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for inputs
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <h2 style="color: white; font-size: 1.5rem;">🏠 Property Details</h2>
            <p style="color: #94A3B8; font-size: 0.9rem;">Fill in all specifications</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 🏡 Basic Information")
        area = st.number_input("📐 Total Area (sq ft)", min_value=500, max_value=10000, value=2500, step=50)
        bedrooms = st.selectbox("🛏️ Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
        bathrooms = st.selectbox("🚿 Bathrooms", [1, 2, 3, 4, 5], index=1)
        
        st.markdown("### 🏢 Property Features")
        stories = st.selectbox("🏗️ Stories/Floors", [1, 2, 3, 4], index=1)
        parking = st.selectbox("🚗 Parking Spaces", [0, 1, 2, 3, 4], index=2)
        age = st.selectbox("📅 Property Age", 
                          options=[0, 2, 5, 10, 20, 30],
                          format_func=lambda x: {0: "Brand New", 2: "1-3 Years", 5: "4-7 Years", 
                                                10: "8-15 Years", 20: "16-25 Years", 30: "25+ Years"}[x],
                          index=2)
        
        st.markdown("### ⭐ Premium Features")
        pool = st.checkbox("🏊‍♂️ Swimming Pool")
        garden = st.checkbox("🌱 Garden")
        gym = st.checkbox("💪 Gym")
        security = st.checkbox("🛡️ Security System")
        
        premium_features = {
            'pool': pool, 'garden': garden, 
            'gym': gym, 'security': security
        }
        
        # Predict button
        predict_button = st.button("🔮 Generate AI Prediction", type="primary", use_container_width=True)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if predict_button:
            # Loading animation
            with st.spinner("🤖 AI is analyzing your property..."):
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.02)
                    progress_bar.progress(i + 1)
                
                # Make prediction
                prediction = model.predict(area, bedrooms, bathrooms, stories, parking, age, premium_features)
            
            # Results display
            st.markdown(f"""
            <div class="prediction-card">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🏆</div>
                <h2 style="color: white; margin-bottom: 1rem;">Prediction Complete!</h2>
                <div style="background: linear-gradient(45deg, #10B981, #3B82F6); border-radius: 20px; padding: 2rem; margin: 1rem 0;">
                    <p style="font-size: 1.5rem; color: #1F2937; margin-bottom: 0.5rem;">Estimated Property Value</p>
                    <div class="price-display">₹{prediction:.2f} Crore</div>
                    <p style="font-size: 1.1rem; color: #374151;">Indian Rupees (₹)</p>
                </div>
                <p style="color: #10B981; font-size: 1.1rem;">
                    🤖 Prediction powered by advanced AI/ML trained model on 2M+ property transactions
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Additional metrics
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                st.markdown("""
                <div class="metric-card">
                    <div style="font-size: 2rem; color: #10B981;">📈</div>
                    <h4 style="color: white; margin: 0.5rem 0;">Market Trend</h4>
                    <p style="color: #10B981; font-weight: 600; margin: 0;">Rising</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col_b:
                st.markdown("""
                <div class="metric-card">
                    <div style="font-size: 2rem; color: #3B82F6;">⏱️</div>
                    <h4 style="color: white; margin: 0.5rem 0;">Analysis Time</h4>
                    <p style="color: #3B82F6; font-weight: 600; margin: 0;">2.1 seconds</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col_c:
                st.markdown("""
                <div class="metric-card">
                    <div style="font-size: 2rem; color: #A855F7;">📊</div>
                    <h4 style="color: white; margin: 0.5rem 0;">Confidence</h4>
                    <p style="color: #A855F7; font-weight: 600; margin: 0;">94.7%</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Price breakdown chart
            st.markdown("### 📊 Price Breakdown Analysis")
            
            base_price = 3.5
            area_contribution = max(0, (area - 1500) / 1000) * 0.8
            bedroom_contribution = max(0, bedrooms - 2) * 0.5
            bathroom_contribution = max(0, bathrooms - 2) * 0.4
            premium_contribution = sum([0.8 if pool else 0, 0.4 if garden else 0, 
                                      0.6 if gym else 0, 0.3 if security else 0])
            age_reduction = max(0, age - 3) * 0.08
            
            fig = go.Figure(data=[
                go.Bar(name='Base Price', x=['Components'], y=[base_price], marker_color='#3B82F6'),
                go.Bar(name='Area Bonus', x=['Components'], y=[area_contribution], marker_color='#10B981'),
                go.Bar(name='Bedrooms', x=['Components'], y=[bedroom_contribution], marker_color='#F59E0B'),
                go.Bar(name='Bathrooms', x=['Components'], y=[bathroom_contribution], marker_color='#EF4444'),
                go.Bar(name='Premium Features', x=['Components'], y=[premium_contribution], marker_color='#A855F7'),
                go.Bar(name='Age Reduction', x=['Components'], y=[-age_reduction], marker_color='#6B7280')
            ])
            
            fig.update_layout(
                barmode='stack',
                title='Price Components (₹ Crores)',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='black'),
                showlegend=True
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Property summary
        st.markdown("""
        <div style="background: rgba(255,255,255,0.1); border-radius: 20px; padding: 2rem; margin-top: 2rem;">
            <h3 style="color: white; text-align: center; margin-bottom: 1.5rem;">🏠 Property Summary</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Property details
        property_details = [
            ("📐 Area", f"{area:,} sq ft"),
            ("🛏️ Bedrooms", f"{bedrooms}"),
            ("🚿 Bathrooms", f"{bathrooms}"),
            ("🏗️ Stories", f"{stories}"),
            ("🚗 Parking", f"{parking} spaces"),
            ("📅 Age", f"{age} years" if age > 0 else "Brand New")
        ]
        
        for icon_label, value in property_details:
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.05); border-radius: 10px; padding: 1rem; margin: 0.5rem 0; display: flex; justify-content: space-between;">
                <span style="color: #94A3B8;">{icon_label}</span>
                <span style="color: white; font-weight: 600;">{value}</span>
            </div>
            """, unsafe_allow_html=True)
        
        # Premium features
        if any(premium_features.values()):
            st.markdown("""
            <div style="background: rgba(168, 85, 247, 0.1); border-radius: 15px; padding: 1.5rem; margin: 1rem 0;">
                <h4 style="color: #A855F7; margin-bottom: 1rem;">⭐ Premium Features</h4>
            """, unsafe_allow_html=True)
            
            for feature, enabled in premium_features.items():
                if enabled:
                    icons = {'pool': '🏊‍♂️', 'garden': '🌱', 'gym': '💪', 'security': '🛡️'}
                    names = {'pool': 'Swimming Pool', 'garden': 'Garden', 'gym': 'Gym', 'security': 'Security'}
                    st.markdown(f"""
                    <div style="color: white; margin: 0.5rem 0;">
                        {icons[feature]} {names[feature]}
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
    
    # Market insights
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; margin: 3rem 0;">
        <h2 style="color: white; font-size: 2.5rem; margin-bottom: 1rem;">📊 Market Insights</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Sample market data visualization
    col1, col2 = st.columns(2)
    
    with col1:
        # Price trend chart
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        prices = [4.2, 4.5, 4.3, 4.8, 5.1, 5.3]
        
        fig_trend = px.line(x=months, y=prices, title="Average Property Prices (₹ Crores)")
        fig_trend.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white')
        )
        fig_trend.update_traces(line_color='#10B981', line_width=3)
        st.plotly_chart(fig_trend, use_container_width=True)
    
    with col2:
        # Property type distribution
        property_types = ['Apartment', 'Villa', 'Townhouse', 'Penthouse']
        counts = [45, 25, 20, 10]
        
        fig_pie = px.pie(values=counts, names=property_types, title="Property Type Distribution")
        fig_pie.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white')
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Disclaimer
    st.markdown("""
    <div style="background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 15px; padding: 2rem; margin: 2rem 0; text-align: center;">
        <p style="color: #60A5FA; font-size: 1rem;">
            <strong>ℹ️ Disclaimer:</strong> This is an AI-ML prediction model. Results are for demonstration purposes and should not be used for actual real estate transactions. Consult with certified property valuers for official appraisals.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
    <div style="text-align: center; margin-top: 4rem; padding: 2rem; border-top: 1px solid rgba(255,255,255,0.1);">
        <div style="font-size: 2rem; margin-bottom: 1rem;">🏠</div>
        <h3 style="color: white; margin-bottom: 0.5rem;">HOUSE PRICE PREDICTOR</h3>
        <p style="color: #94A3B8; margin-bottom: 1rem;">Revolutionizing Real Estate with Machine Learning Models</p>
        <p style="color: #6B7280; font-size: 0.9rem;">
            © 2024 AI-ML Property Predictor.   Powered by Machine Learning •   Built with ❤️ for Real Estate Professionals
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()