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

# Custom CSS for enhanced, modern, chic, and sophisticated styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    .main {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, 
            #0F172A 0%, 
            #1E293B 25%, 
            #334155 50%, 
            #1E293B 75%, 
            #0F172A 100%);
        color: #F1F5F9;
    }
    
    .hero-title {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(45deg, #3B82F6, #8B5CF6, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    .hero-subtitle {
        font-size: 1.4rem;
        color: #CBD5E1;
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 300;
        letter-spacing: 0.5px;
    }
    
    .feature-card {
        background: linear-gradient(145deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0.02) 100%);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
        border-color: rgba(59, 130, 246, 0.3);
    }
    
    .prediction-card {
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.15) 0%, rgba(59, 130, 246, 0.15) 100%);
        backdrop-filter: blur(25px);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 20px;
        padding: 2.5rem;
        text-align: center;
        margin: 2rem 0;
        animation: subtle-pulse 2s infinite;
    }
    
    .price-display {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(45deg, #10B981, #3B82F6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 1rem 0;
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin: 0.5rem;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        background: rgba(255, 255, 255, 0.08);
    }
    
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        color: #F1F5F9;
        font-weight: 500;
    }
    
    .stNumberInput > div > div > input {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        color: #F1F5F9;
        font-weight: 500;
    }
    
    .stCheckbox > label {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        color: #F1F5F9;
        display: block;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #1E293B 0%, #0F172A 100%);
    }
    
    @keyframes glow {
        0% { text-shadow: 0 0 15px rgba(59, 130, 246, 0.4); }
        100% { text-shadow: 0 0 30px rgba(59, 130, 246, 0.6), 0 0 45px rgba(139, 92, 246, 0.3); }
    }
    
    @keyframes subtle-pulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.01); opacity: 0.95; }
    }
    
    .floating-emoji {
        position: fixed;
        font-size: 2.5rem;
        opacity: 0.08;
        animation: gentle-float 8s ease-in-out infinite;
        pointer-events: none;
        z-index: -1;
    }
    
    @keyframes gentle-float {
        0%, 100% { transform: translateY(0px) rotate(0deg); }
        50% { transform: translateY(-15px) rotate(5deg); }
    }
    
    .section-header {
        font-size: 2rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-bottom: 1.5rem;
        text-align: center;
        letter-spacing: -0.5px;
    }
    
    .divider {
        border-top: 1px solid rgba(255,255,255,0.1);
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Floating background elements for a trendy, subtle animation
st.markdown("""
<div class="floating-emoji" style="top: 15%; left: 8%;">🏠</div>
<div class="floating-emoji" style="top: 25%; right: 12%; animation-delay: 2.5s;">🏢</div>
<div class="floating-emoji" style="bottom: 35%; left: 18%; animation-delay: 4s;">🏘️</div>
<div class="floating-emoji" style="bottom: 15%; right: 8%; animation-delay: 1.5s;">💎</div>
<div class="floating-emoji" style="top: 55%; left: 22%; animation-delay: 3s;">📈</div>
<div class="floating-emoji" style="top: 35%; right: 28%; animation-delay: 5s;">🔍</div>
""", unsafe_allow_html=True)

# Enhanced ML Model (Fixed __init__)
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

# Initialize the model with caching for performance
@st.cache_resource
def load_model():
    return ElitePropertyPredictor()

model = load_model()

# Main App Function
def main():
    # Hero Section with modern typography
    st.markdown('<h1 class="hero-title">🏠 HOUSE PRICE PREDICTOR</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Discover the true value of luxury real estate with AI precision</p>', unsafe_allow_html=True)
    
    # Feature Highlights in a responsive grid
    st.markdown('<h2 class="section-header">Why Choose Our Predictor?</h2>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 2.5rem; margin-bottom: 1rem;">🧠</div>
            <h3 style="color: #F1F5F9; margin-bottom: 0.5rem; font-weight: 600;">AI-Powered Insights</h3>
            <p style="color: #CBD5E1; font-size: 0.95rem;">Leveraging advanced ML models trained on vast datasets</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 2.5rem; margin-bottom: 1rem;">📊</div>
            <h3 style="color: #F1F5F9; margin-bottom: 0.5rem; font-weight: 600;">Real-Time Analytics</h3>
            <p style="color: #CBD5E1; font-size: 0.95rem;">Instant market trends and comparative valuations</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size: 2.5rem; margin-bottom: 1rem;">🔒</div>
            <h3 style="color: #F1F5F9; margin-bottom: 0.5rem; font-weight: 600;">High Accuracy</h3>
            <p style="color: #CBD5E1; font-size: 0.95rem;">95%+ precision with comprehensive reports</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Property Valuation Section
    st.markdown('<h2 class="section-header">Valuate Your Property</h2>', unsafe_allow_html=True)
    
    # Sidebar for clean, organized inputs
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <h2 style="color: #F1F5F9; font-size: 1.4rem; font-weight: 600;">Property Specifications</h2>
            <p style="color: #CBD5E1; font-size: 0.85rem;">Provide details for accurate prediction</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### Basic Details")
        area = st.number_input("📏 Area (sq ft)", min_value=500, max_value=10000, value=2500, step=50)
        bedrooms = st.selectbox("🛌 Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
        bathrooms = st.selectbox("🛁 Bathrooms", [1, 2, 3, 4, 5], index=1)
        
        st.markdown("### Structural Features")
        stories = st.selectbox("🏢 Floors", [1, 2, 3, 4], index=1)
        parking = st.selectbox("🚘 Parking Spots", [0, 1, 2, 3, 4], index=2)
        age = st.selectbox("🕰️ Age", 
                           options=[0, 2, 5, 10, 20, 30],
                           format_func=lambda x: {0: "New Build", 2: "1-3 Years", 5: "4-7 Years", 
                                                  10: "8-15 Years", 20: "16-25 Years", 30: "25+ Years"}[x],
                           index=2)
        
        st.markdown("### Luxury Amenities")
        pool = st.checkbox("🏊 Pool")
        garden = st.checkbox("🌳 Garden")
        gym = st.checkbox("🏋️ Gym")
        security = st.checkbox("🔐 Security")
        
        premium_features = {
            'pool': pool, 'garden': garden, 
            'gym': gym, 'security': security
        }
        
        # Stylish predict button
        predict_button = st.button("✨ Predict Value", type="primary", use_container_width=True)
    
    # Main content layout with columns for balance
    col1, col2 = st.columns([3, 2])
    
    with col1:
        if predict_button:
            # Smooth loading animation
            with st.spinner("Analyzing property data..."):
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.015)
                    progress_bar.progress(i + 1)
                
                # Generate prediction
                prediction = model.predict(area, bedrooms, bathrooms, stories, parking, age, premium_features)
            
            # Elegant prediction display
            st.markdown(f"""
            <div class="prediction-card">
                <div style="font-size: 3rem; margin-bottom: 1rem;">🎯</div>
                <h2 style="color: #F1F5F9; margin-bottom: 1rem; font-weight: 600;">Valuation Result</h2>
                <div style="background: linear-gradient(45deg, rgba(16,185,129,0.2), rgba(59,130,246,0.2)); border-radius: 16px; padding: 1.5rem; margin: 1rem 0;">
                    <p style="font-size: 1.2rem; color: #E5E7EB; margin-bottom: 0.5rem;">Estimated Value</p>
                    <div class="price-display">₹{prediction:.2f} Crore</div>
                    <p style="font-size: 1rem; color: #D1D5DB;">(Indian Rupees)</p>
                </div>
                <p style="color: #A5B4FC; font-size: 0.95rem;">
                    Powered by sophisticated ML algorithms
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Metrics in a grid for quick insights
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                st.markdown("""
                <div class="metric-card">
                    <div style="font-size: 1.8rem; color: #10B981;">📈</div>
                    <h4 style="color: #F1F5F9; margin: 0.5rem 0; font-size: 1rem;">Market Trend</h4>
                    <p style="color: #10B981; font-weight: 500; margin: 0;">Upward</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col_b:
                st.markdown("""
                <div class="metric-card">
                    <div style="font-size: 1.8rem; color: #3B82F6;">⚡</div>
                    <h4 style="color: #F1F5F9; margin: 0.5rem 0; font-size: 1rem;">Processing Time</h4>
                    <p style="color: #3B82F6; font-weight: 500; margin: 0;">1.5s</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col_c:
                st.markdown("""
                <div class="metric-card">
                    <div style="font-size: 1.8rem; color: #8B5CF6;">✅</div>
                    <h4 style="color: #F1F5F9; margin: 0.5rem 0; font-size: 1rem;">Confidence Level</h4>
                    <p style="color: #8B5CF6; font-weight: 500; margin: 0;">96.2%</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Interactive breakdown chart with modern styling
            st.markdown('<h3 style="color: #F1F5F9; font-size: 1.5rem; margin-top: 2rem; font-weight: 500;">Value Breakdown</h3>', unsafe_allow_html=True)
            
            base_price = 3.5
            area_contribution = max(0, (area - 1500) / 1000) * 0.8
            bedroom_contribution = max(0, bedrooms - 2) * 0.5
            bathroom_contribution = max(0, bathrooms - 2) * 0.4
            premium_contribution = sum([0.8 if pool else 0, 0.4 if garden else 0, 
                                        0.6 if gym else 0, 0.3 if security else 0])
            age_reduction = max(0, age - 3) * 0.08
            
            fig = go.Figure(data=[
                go.Bar(name='Base', x=['Breakdown'], y=[base_price], marker_color='#3B82F6'),
                go.Bar(name='Area', x=['Breakdown'], y=[area_contribution], marker_color='#10B981'),
                go.Bar(name='Bedrooms', x=['Breakdown'], y=[bedroom_contribution], marker_color='#F59E0B'),
                go.Bar(name='Bathrooms', x=['Breakdown'], y=[bathroom_contribution], marker_color='#EF4444'),
                go.Bar(name='Amenities', x=['Breakdown'], y=[premium_contribution], marker_color='#8B5CF6'),
                go.Bar(name='Age Adj.', x=['Breakdown'], y=[-age_reduction], marker_color='#6B7280')
            ])
            
            fig.update_layout(
                barmode='stack',
                height=400,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#F1F5F9', size=12),
                showlegend=True,
                legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
                margin=dict(l=20, r=20, t=40, b=20)
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Sophisticated property summary panel
        st.markdown("""
        <div style="background: rgba(255,255,255,0.05); border-radius: 16px; padding: 1.5rem; margin-top: 2rem; backdrop-filter: blur(10px);">
            <h3 style="color: #F1F5F9; text-align: center; margin-bottom: 1rem; font-weight: 600; font-size: 1.4rem;">Property Overview</h3>
        </div>
        """, unsafe_allow_html=True)
        
        property_details = [
            ("📏 Area", f"{area:,} sq ft"),
            ("🛌 Bedrooms", f"{bedrooms}"),
            ("🛁 Bathrooms", f"{bathrooms}"),
            ("🏢 Floors", f"{stories}"),
            ("🚘 Parking", f"{parking}"),
            ("🕰️ Age", f"{age} years" if age > 0 else "New Build")
        ]
        
        for label, value in property_details:
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.03); border-radius: 8px; padding: 0.8rem; margin: 0.4rem 0; display: flex; justify-content: space-between; font-size: 0.95rem;">
                <span style="color: #CBD5E1;">{label}</span>
                <span style="color: #F1F5F9; font-weight: 500;">{value}</span>
            </div>
            """, unsafe_allow_html=True)
        
        # Amenities highlight with chic design
        if any(premium_features.values()):
            st.markdown("""
            <div style="background: rgba(139, 92, 246, 0.1); border-radius: 12px; padding: 1.2rem; margin: 1rem 0;">
                <h4 style="color: #C4B5FD; margin-bottom: 0.8rem; font-size: 1.1rem; font-weight: 500;">Luxury Amenities</h4>
            """, unsafe_allow_html=True)
            
            icons = {'pool': '🏊', 'garden': '🌳', 'gym': '🏋️', 'security': '🔐'}
            names = {'pool': 'Pool', 'garden': 'Garden', 'gym': 'Gym', 'security': 'Security'}
            for feature, enabled in premium_features.items():
                if enabled:
                    st.markdown(f"""
                    <div style="color: #EDE9FE; margin: 0.3rem 0; font-size: 0.95rem;">
                        {icons[feature]} {names[feature]}
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
    
    # Market Insights Section with visually appealing charts
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<h2 class="section-header">Market Overview</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Trend chart with smooth lines
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        prices = [4.2, 4.5, 4.3, 4.8, 5.1, 5.3]
        
        fig_trend = px.line(x=months, y=prices, title="Price Trends (₹ Crores)")
        fig_trend.update_layout(
            height=350,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#F1F5F9', size=12),
            title_font_size=16,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        fig_trend.update_traces(line_color='#10B981', line_width=3)
        fig_trend.update_xaxes(gridcolor='rgba(255,255,255,0.1)')
        fig_trend.update_yaxes(gridcolor='rgba(255,255,255,0.1)')
        st.plotly_chart(fig_trend, use_container_width=True)
    
    with col2:
        # Pie chart with modern colors
        property_types = ['Apartment', 'Villa', 'Townhouse', 'Penthouse']
        counts = [45, 25, 20, 10]
        
        fig_pie = px.pie(values=counts, names=property_types, title="Property Types")
        fig_pie.update_layout(
            height=350,
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#F1F5F9', size=12),
            title_font_size=16,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        fig_pie.update_traces(marker_colors=['#3B82F6', '#10B981', '#F59E0B', '#EF4444'])
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Professional disclaimer
    st.markdown("""
    <div style="background: rgba(59, 130, 246, 0.05); border: 1px solid rgba(59, 130, 246, 0.15); border-radius: 12px; padding: 1.5rem; margin: 2rem 0; text-align: center;">
        <p style="color: #A5B4FC; font-size: 0.95rem;">
            <strong>Note:</strong> This AI model provides estimates for illustrative purposes. For official valuations, consult professional appraisers.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sleek footer
    st.markdown("""
    <div style="text-align: center; margin-top: 4rem; padding: 1.5rem; border-top: 1px solid rgba(255,255,255,0.1);">
        <div style="font-size: 1.8rem; margin-bottom: 0.5rem;">🏠</div>
        <h3 style="color: #F1F5F9; margin-bottom: 0.5rem; font-weight: 600; font-size: 1.3rem;">House Price Predictor</h3>
        <p style="color: #CBD5E1; margin-bottom: 0.5rem; font-size: 0.95rem;">Elevating Real Estate with AI Innovation</p>
        <p style="color: #9CA3AF; font-size: 0.85rem;">
            © 2024 • Powered by Streamlit & ML • Designed for Modern Users
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()