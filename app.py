import streamlit as st
import openai
import requests
import json
import pandas as pd
import plotly.express as px
from datetime import datetime
import time
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Content Moderation Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
if 'api_keys' not in st.session_state:
    st.session_state.api_keys = {}

# Custom CSS
st.markdown("""
<style>
    .main-header {font-size: 2.5rem; color: #1f77b4; margin-bottom: 1rem;}
    .analysis-card {background-color: #f0f2f6; padding: 1.5rem; border-radius: 0.5rem; margin-bottom: 1rem;}
    .risk-high {color: #ff4b4b; font-weight: bold;}
    .risk-medium {color: #ffa500; font-weight: bold;}
    .risk-low {color: #00cc96; font-weight: bold;}
    .footer {text-align: center; padding: 10px; margin-top: 2rem;}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">🛡️ AI Content Moderation Dashboard</p>', unsafe_allow_html=True)

# Sidebar for API keys
with st.sidebar:
    st.header("🔑 API Configuration")
    
    st.subheader("OpenAI API")
    openai_key = st.text_input("OpenAI API Key", type="password", 
                              value=st.session_state.api_keys.get('openai', ''))
    if openai_key:
        st.session_state.api_keys['openai'] = openai_key
        openai.api_key = openai_key
    
    st.subheader("Google Perspective API")
    perspective_key = st.text_input("Perspective API Key", type="password",
                                   value=st.session_state.api_keys.get('perspective', ''))
    if perspective_key:
        st.session_state.api_keys['perspective'] = perspective_key
    
    st.subheader("HuggingFace API")
    hf_key = st.text_input("HuggingFace API Key", type="password",
                          value=st.session_state.api_keys.get('huggingface', ''))
    if hf_key:
        st.session_state.api_keys['huggingface'] = hf_key
    
    st.divider()
    st.info("🔒 API keys are stored only in your session and never saved to disk.")

# Main content area
tab1, tab2, tab3 = st.tabs(["📝 Content Analysis", "📊 Reports", "⚙️ Settings"])

with tab1:
    st.header("Content Analysis")
    
    content_input = st.text_area(
        "Enter content to analyze:",
        height=200,
        placeholder="Paste text content here for moderation analysis..."
    )
    
    col1, col2 = st.columns([3, 1])
    with col1:
        models_to_use = st.multiselect(
            "Select AI models for analysis:",
            ["OpenAI Moderation", "Google Perspective", "HuggingFace Toxicity"],
            default=["OpenAI Moderation", "Google Perspective"]
        )
    with col2:
        st.write("")
        st.write("")
        analyze_btn = st.button("🚀 Analyze Content", type="primary")
    
    if analyze_btn and content_input:
        if not any(st.session_state.api_keys.values()):
            st.error("Please configure at least one API key in the sidebar first.")
        else:
            with st.spinner("Analyzing content with selected models..."):
                results = {}
                
                # OpenAI Moderation API
                if "OpenAI Moderation" in models_to_use and st.session_state.api_keys.get('openai'):
                    try:
                        openai.api_key = st.session_state.api_keys['openai']
                        moderation_resp = openai.Moderation.create(input=content_input)
                        results['openai'] = {
                            'flagged': moderation_resp['results'][0]['flagged'],
                            'categories': moderation_resp['results'][0]['categories'],
                            'scores': moderation_resp['results'][0]['category_scores']
                        }
                    except Exception as e:
                        st.error(f"OpenAI API error: {str(e)}")
                
                # Google Perspective API
                if "Google Perspective" in models_to_use and st.session_state.api_keys.get('perspective'):
                    try:
                        perspective_url = f"https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze?key={st.session_state.api_keys['perspective']}"
                        data = {
                            'comment': {'text': content_input},
                            'languages': ['en'],
                            'requestedAttributes': {
                                'TOXICITY': {}, 'SEVERE_TOXICITY': {}, 
                                'IDENTITY_ATTACK': {}, 'INSULT': {}, 
                                'PROFANITY': {}, 'THREAT': {}
                            }
                        }
                        response = requests.post(perspective_url, json=data)
                        perspective_data = response.json()
                        results['perspective'] = perspective_data
                    except Exception as e:
                        st.error(f"Perspective API error: {str(e)}")
                
                # Store results in session history
                analysis_entry = {
                    'timestamp': datetime.now().isoformat(),
                    'content': content_input,
                    'results': results,
                    'models_used': models_to_use
                }
                st.session_state.analysis_history.append(analysis_entry)
                
                # Display results
                st.subheader("Analysis Results")
                
                if 'openai' in results:
                    with st.expander("OpenAI Moderation Results", expanded=True):
                        st.write("Flagged:", "✅" if not results['openai']['flagged'] else "❌")
                        if results['openai']['flagged']:
                            st.error("This content was flagged as potentially harmful.")
                            for category, flagged in results['openai']['categories'].items():
                                if flagged:
                                    score = results['openai']['scores'][category]
                                    st.write(f"- {category.replace('_', ' ').title()}: {score:.3f}")
                
                if 'perspective' in results:
                    with st.expander("Google Perspective Results", expanded=True):
                        if 'attributeScores' in results['perspective']:
                            for attr, data in results['perspective']['attributeScores'].items():
                                score = data['summaryScore']['value']
                                risk_level = "low"
                                if score > 0.7:
                                    risk_level = "high"
                                elif score > 0.4:
                                    risk_level = "medium"
                                
                                st.write(f"{attr.replace('_', ' ').title()}: ")
                                st.markdown(f"<span class='risk-{risk_level}'>{score:.3f} ({risk_level} risk)</span>", 
                                           unsafe_allow_html=True)
                                st.progress(score)
                
                # Overall risk assessment
                st.subheader("Overall Risk Assessment")
                col1, col2, col3 = st.columns(3)
                
                max_toxicity = 0
                if 'perspective' in results and 'attributeScores' in results['perspective']:
                    for attr in results['perspective']['attributeScores']:
                        score = results['perspective']['attributeScores'][attr]['summaryScore']['value']
                        if score > max_toxicity:
                            max_toxicity = score
                
                risk_level = "low"
                risk_color = "green"
                if max_toxicity > 0.7:
                    risk_level = "high"
                    risk_color = "red"
                elif max_toxicity > 0.4:
                    risk_level = "medium"
                    risk_color = "orange"
                
                with col1:
                    st.metric("Max Toxicity Score", f"{max_toxicity:.3f}")
                with col2:
                    st.metric("Risk Level", risk_level.title())
                with col3:
                    # Simple visual indicator
                    html_str = f"""
                    <div style="background-color:{risk_color}; width:50px; height:50px; 
                                border-radius:50%; margin:0 auto;"></div>
                    """
                    st.markdown(html_str, unsafe_allow_html=True)

with tab2:
    st.header("Analysis Reports")
    
    if not st.session_state.analysis_history:
        st.info("No analysis history available. Analyze some content first.")
    else:
        # Show history table
        history_data = []
        for i, analysis in enumerate(st.session_state.analysis_history):
            max_score = 0
            if 'perspective' in analysis['results'] and 'attributeScores' in analysis['results']['perspective']:
                for attr in analysis['results']['perspective']['attributeScores']:
                    score = analysis['results']['perspective']['attributeScores'][attr]['summaryScore']['value']
                    if score > max_score:
                        max_score = score
            
            history_data.append({
                'ID': i+1,
                'Timestamp': datetime.fromisoformat(analysis['timestamp']).strftime('%Y-%m-%d %H:%M'),
                'Content Preview': analysis['content'][:50] + '...' if len(analysis['content']) > 50 else analysis['content'],
                'Max Toxicity': f"{max_score:.3f}",
                'Models': ', '.join(analysis['models_used'])
            })
        
        df = pd.DataFrame(history_data)
        st.dataframe(df, use_container_width=True)
        
        # Allow viewing details of historical analyses
        if st.session_state.analysis_history:
            selected_analysis = st.selectbox(
                "View detailed results for analysis:",
                options=[f"Analysis {i+1} - {datetime.fromisoformat(h['timestamp']).strftime('%Y-%m-%d %H:%M')}" 
                        for i, h in enumerate(st.session_state.analysis_history)],
                index=len(st.session_state.analysis_history)-1
            )
            
            if selected_analysis:
                analysis_idx = int(selected_analysis.split()[1]) - 1
                analysis = st.session_state.analysis_history[analysis_idx]
                
                st.subheader(f"Analysis Details - {datetime.fromisoformat(analysis['timestamp']).strftime('%Y-%m-%d %H:%M')}")
                st.write("**Content:**")
                st.write(analysis['content'])
                
                # Create visualization
                if 'perspective' in analysis['results'] and 'attributeScores' in analysis['results']['perspective']:
                    scores_data = []
                    for attr, data in analysis['results']['perspective']['attributeScores'].items():
                        scores_data.append({
                            'Attribute': attr.replace('_', ' ').title(),
                            'Score': data['summaryScore']['value']
                        })
                    
                    df_scores = pd.DataFrame(scores_data)
                    fig = px.bar(df_scores, x='Attribute', y='Score', title='Toxicity Scores by Attribute')
                    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.header("Settings")
    
    st.subheader("Risk Threshold Configuration")
    col1, col2, col3 = st.columns(3)
    with col1:
        low_threshold = st.slider("Low Risk Threshold", 0.0, 1.0, 0.3, 0.05)
    with col2:
        medium_threshold = st.slider("Medium Risk Threshold", 0.0, 1.0, 0.6, 0.05)
    with col3:
        high_threshold = st.slider("High Risk Threshold", 0.0, 1.0, 0.8, 0.05)
    
    st.info(f"Configured thresholds: Low < {low_threshold}, Medium < {medium_threshold}, High >= {high_threshold}")
    
    st.subheader("Data Management")
    if st.button("Clear Analysis History"):
        st.session_state.analysis_history = []
        st.success("Analysis history cleared!")
    
    st.subheader("Export Data")
    if st.button("Export Analysis History to JSON"):
        if st.session_state.analysis_history:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"moderation_analysis_{timestamp}.json"
            
            # Create a downloadable JSON file
            json_str = json.dumps(st.session_state.analysis_history, indent=2)
            st.download_button(
                label="Download JSON",
                data=json_str,
                file_name=filename,
                mime="application/json"
            )
        else:
            st.warning("No analysis history to export.")

# Footer
st.markdown("---")
st.markdown('<p class="footer">AI Content Moderation Dashboard • Built with Streamlit</p>', unsafe_allow_html=True)