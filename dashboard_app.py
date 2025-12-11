"""
IT Helpdesk Chatbot Analytics Dashboard - Shiny for Python
A comprehensive analytics dashboard for IT helpdesk chatbot conversation analysis
"""

from shiny import App, render, ui, reactive
from htmltools import HTML, css
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from datetime import datetime, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from collections import Counter
import io
import base64
from scipy import stats
from sklearn.linear_model import LinearRegression
import warnings

warnings.filterwarnings('ignore')

# Set modern plotting styles
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = '#f8f9fa'

# Custom CSS for modern, attractive dashboard
custom_css = """
<style>
    /* Modern gradient background */
    body {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* Navbar styling */
    .navbar {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%) !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        border-bottom: 3px solid #667eea;
    }
    
    .navbar-brand {
        font-weight: bold;
        font-size: 1.5rem !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    /* Card styling with glassmorphism effect */
    .card {
        background: rgba(255, 255, 255, 0.95) !important;
        backdrop-filter: blur(10px);
        border-radius: 15px !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37) !important;
        margin-bottom: 20px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        overflow: auto !important;
        min-height: 700px !important;
        max-height: 900px !important;
    }
    
    .card-body {
        padding: 20px;
        overflow: auto !important;
        min-height: 650px !important;
        display: flex !important;
        flex-direction: column !important;
    }
    
    /* Plot containers to fill card space with full view */
    .shiny-plot-output {
        width: 100% !important;
        height: auto !important;
        min-height: 650px !important;
        max-height: 850px !important;
        overflow: auto !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    
    .shiny-plot-output img {
        width: 100% !important;
        height: auto !important;
        max-width: 100% !important;
        display: block;
        object-fit: contain;
    }
    
    /* Enable smooth scrollbars for cards */
    .card, .card-body, .shiny-plot-output, .plot-container {
        overflow: auto !important;
        scrollbar-width: thin;
    }
    
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.5) !important;
    }
    
    .card-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        font-weight: bold !important;
        border-radius: 15px 15px 0 0 !important;
        padding: 15px 20px !important;
        font-size: 1.1rem !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.2);
    }
    
    /* Value box styling */
    .value-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border-radius: 12px !important;
        padding: 20px !important;
        color: white !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
        transition: all 0.3s ease;
    }
    
    .value-box:hover {
        transform: scale(1.05);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6) !important;
    }
    
    .value-box .value-box-value {
        font-size: 2rem !important;
        font-weight: bold !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .value-box .value-box-title {
        font-size: 1rem !important;
        opacity: 0.9;
    }
    
    /* Sidebar styling */
    .sidebar {
        background: rgba(255, 255, 255, 0.95) !important;
        backdrop-filter: blur(10px);
        border-radius: 15px !important;
        padding: 20px !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1) !important;
    }
    
    /* Input styling */
    .form-select, .form-control {
        border-radius: 8px !important;
        border: 2px solid #667eea !important;
        padding: 10px !important;
        transition: all 0.3s ease;
    }
    
    .form-select:focus, .form-control:focus {
        border-color: #764ba2 !important;
        box-shadow: 0 0 0 0.2rem rgba(102, 126, 234, 0.25) !important;
    }
    
    /* Button styling */
    .btn {
        border-radius: 8px !important;
        padding: 10px 20px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease;
    }
    
    .btn-primary {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border: none !important;
    }
    
    .btn-primary:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4) !important;
    }
    
    /* Plot container styling */
    .plot-container {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .card {
        animation: fadeIn 0.5s ease-out;
    }
    
    /* Scrollbar styling - modern and visible */
    ::-webkit-scrollbar {
        width: 12px;
        height: 12px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.3);
        border-radius: 6px;
        margin: 4px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 6px;
        border: 2px solid rgba(255, 255, 255, 0.3);
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        box-shadow: 0 2px 8px rgba(102, 126, 234, 0.4);
    }
    
    /* Scrollbar for card elements */
    .card::-webkit-scrollbar, 
    .card-body::-webkit-scrollbar, 
    .shiny-plot-output::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    .card::-webkit-scrollbar-thumb, 
    .card-body::-webkit-scrollbar-thumb, 
    .shiny-plot-output::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 5px;
    }
    
    /* Markdown content styling */
    .markdown h3 {
        color: #667eea;
        font-weight: bold;
        margin-bottom: 15px;
    }
    
    /* Nav pills styling */
    .nav-pills .nav-link {
        border-radius: 8px !important;
        margin: 0 5px;
        transition: all 0.3s ease;
    }
    
    .nav-pills .nav-link.active {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    .nav-pills .nav-link:hover {
        background: rgba(102, 126, 234, 0.1);
    }
</style>
"""

# Load and process data
def load_data():
    """Load and process chatbot logs data"""
    try:
        df = pd.read_csv('chatbot_logs.csv')
        return process_data(df)
    except FileNotFoundError:
        return create_sample_data()

def process_data(df):
    """Process the dataframe with all required features"""
    # Copy dataframe
    processed_df = df.copy()
    
    # Clean text columns
    for col in ['User_Message', 'Bot_Response']:
        if col in processed_df.columns:
            processed_df[col] = processed_df[col].fillna('No message available')
            processed_df[col] = processed_df[col].astype(str)
    
    # Process timestamps
    processed_df['Timestamp'] = pd.to_datetime(processed_df['Timestamp'], errors='coerce')
    processed_df['Date'] = processed_df['Timestamp'].dt.date
    processed_df['Hour'] = processed_df['Timestamp'].dt.hour
    processed_df['Day_of_Week'] = processed_df['Timestamp'].dt.day_name()
    processed_df['Month'] = processed_df['Timestamp'].dt.month_name()
    
    # Calculate text metrics
    processed_df['Message_Length'] = processed_df['User_Message'].str.len()
    processed_df['Word_Count'] = processed_df['User_Message'].str.split().str.len()
    processed_df['Response_Length'] = processed_df['Bot_Response'].str.len()
    
    # Sentiment analysis
    analyzer = SentimentIntensityAnalyzer()
    sentiment_scores = processed_df['User_Message'].apply(
        lambda x: analyzer.polarity_scores(str(x)[:500]) if pd.notna(x) else {'compound': 0, 'pos': 0, 'neu': 1, 'neg': 0}
    )
    
    processed_df['Sentiment_Compound'] = sentiment_scores.apply(lambda x: x['compound'])
    processed_df['Sentiment_Positive'] = sentiment_scores.apply(lambda x: x['pos'])
    processed_df['Sentiment_Negative'] = sentiment_scores.apply(lambda x: x['neg'])
    processed_df['Sentiment_Neutral'] = sentiment_scores.apply(lambda x: x['neu'])
    
    def get_sentiment_label(score):
        if score >= 0.05:
            return 'Positive'
        elif score <= -0.05:
            return 'Negative'
        return 'Neutral'
    
    processed_df['Sentiment_Label'] = processed_df['Sentiment_Compound'].apply(get_sentiment_label)
    
    # Issue categorization
    issue_categories = {
        'Login/Authentication': ['login', 'password', 'account', 'locked', 'access', 'sign'],
        'Hardware': ['computer', 'laptop', 'mouse', 'keyboard', 'monitor', 'printer', 'scanner'],
        'Network/Connectivity': ['wifi', 'network', 'internet', 'connection', 'vpn', 'server'],
        'Software': ['software', 'application', 'program', 'install', 'update', 'app'],
        'Email': ['email', 'outlook', 'mail', 'inbox', 'send', 'receive'],
        'Performance': ['slow', 'freeze', 'crash', 'hang', 'performance', 'speed'],
        'Audio/Video': ['sound', 'audio', 'video', 'call', 'microphone', 'speaker'],
        'File Management': ['file', 'folder', 'save', 'delete', 'backup', 'recover'],
        'Printing': ['print', 'printer', 'scan', 'copy', 'paper', 'toner']
    }
    
    def categorize_issue(message):
        message_lower = str(message).lower()
        for category, keywords in issue_categories.items():
            if any(keyword in message_lower for keyword in keywords):
                return category
        return 'Other'
    
    processed_df['Issue_Category'] = processed_df['User_Message'].apply(categorize_issue)
    
    return processed_df

def create_sample_data():
    """Create sample data if file not found"""
    sample_data = pd.DataFrame({
        'Chat_ID': range(1, 101),
        'Timestamp': pd.date_range(start='2024-01-01 09:00:00', periods=100, freq='H'),
        'User_Message': ['Sample helpdesk query'] * 100,
        'Bot_Response': ['Sample bot response'] * 100
    })
    return process_data(sample_data)

# Load data once at startup
df_full = load_data()

# Define UI with custom styling
app_ui = ui.page_navbar(
    ui.head_content(
        HTML(custom_css)
    ),
    ui.nav_panel(
        "📊 Overview",
        ui.layout_sidebar(
            ui.sidebar(
                ui.input_select(
                    "sentiment_filter",
                    "Filter by Sentiment:",
                    choices=["All"] + sorted(df_full['Sentiment_Label'].unique().tolist()),
                    selected="All"
                ),
                ui.input_select(
                    "category_filter",
                    "Filter by Category:",
                    choices=["All"] + sorted(df_full['Issue_Category'].unique().tolist()),
                    selected="All"
                ),
                ui.input_date_range(
                    "date_range",
                    "Date Range:",
                    start=df_full['Date'].min(),
                    end=df_full['Date'].max()
                ),
                width=300
            ),
            ui.card(
                ui.card_header("🎯 Key Performance Metrics"),
                ui.layout_columns(
                    ui.value_box("Total Conversations", ui.output_text("total_messages"), showcase=ui.span("📨")),
                    ui.value_box("Positive Sentiment", ui.output_text("positive_pct"), showcase=ui.span("😊")),
                    ui.value_box("Avg Message Length", ui.output_text("avg_msg_length"), showcase=ui.span("📝")),
                    ui.value_box("Top Issue Category", ui.output_text("top_category"), showcase=ui.span("🏷️")),
                    col_widths=[3, 3, 3, 3]
                )
            ),
            ui.card(
                ui.card_header("📈 Message Volume Trends"),
                ui.output_plot("volume_trend_plot")
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header("😊 Sentiment Distribution"),
                    ui.output_plot("sentiment_pie_plot")
                ),
                ui.card(
                    ui.card_header("🏷️ Issue Categories"),
                    ui.output_plot("category_bar_plot")
                ),
                col_widths=[6, 6]
            ),
            ui.card(
                ui.card_header("📊 Advanced Analytics"),
                ui.layout_columns(
                    ui.output_plot("message_length_box"),
                    ui.output_plot("hourly_heatmap"),
                    col_widths=[6, 6]
                )
            )
        )
    ),
    
    ui.nav_panel(
        "😊 Sentiment Analysis",
        ui.card(
            ui.card_header("🎭 Advanced Sentiment Analysis"),
            ui.markdown("""
            ### 📊 Comprehensive Sentiment Analytics
            Deep dive into user satisfaction patterns, emotional trends, and sentiment correlations.
            """),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Sentiment Score Distribution"),
                    ui.output_plot("sentiment_histogram")
                ),
                ui.card(
                    ui.card_header("Sentiment Over Time"),
                    ui.output_plot("sentiment_timeline")
                ),
                col_widths=[6, 6]
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Category vs Sentiment"),
                    ui.output_plot("category_sentiment_heatmap")
                ),
                ui.card(
                    ui.card_header("Sentiment Gauge"),
                    ui.output_plot("sentiment_gauge")
                ),
                col_widths=[6, 6]
            ),
            ui.card(
                ui.card_header("Sentiment Distribution by Category"),
                ui.output_plot("sentiment_violin_by_category")
            )
        ),
        ui.card(
            ui.card_header("📈 Sentiment Insights"),
            ui.output_ui("sentiment_insights")
        )
    ),
    
    ui.nav_panel(
        "🏷️ Issue Categories",
        ui.card(
            ui.card_header("📑 Issue Category Analysis"),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Category Distribution"),
                    ui.output_plot("category_treemap")
                ),
                ui.card(
                    ui.card_header("Category Trends"),
                    ui.output_plot("category_timeline")
                ),
                col_widths=[6, 6]
            ),
            ui.card(
                ui.card_header("Category Performance Metrics"),
                ui.output_plot("category_performance")
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Category Radar Comparison"),
                    ui.output_plot("category_radar")
                ),
                ui.card(
                    ui.card_header("Response Time Analysis"),
                    ui.output_plot("response_time_violin")
                ),
                col_widths=[6, 6]
            )
        )
    ),
    
    ui.nav_panel(
        "🔬 Advanced Analytics",
        ui.card(
            ui.card_header("🧠 Machine Learning Insights"),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Correlation Matrix"),
                    ui.output_plot("correlation_matrix")
                ),
                ui.card(
                    ui.card_header("Predictive Trends"),
                    ui.output_plot("predictive_forecast")
                ),
                col_widths=[6, 6]
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Response Efficiency"),
                    ui.output_plot("efficiency_analysis")
                ),
                ui.card(
                    ui.card_header("Complexity Analysis"),
                    ui.output_plot("complexity_plot")
                ),
                col_widths=[6, 6]
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Message Complexity Bubble Chart"),
                    ui.output_plot("complexity_bubble")
                ),
                ui.card(
                    ui.card_header("Engagement Score Distribution"),
                    ui.output_plot("engagement_distribution")
                ),
                col_widths=[6, 6]
            )
        )
    ),
    
    ui.nav_panel(
        "☁️ Word Clouds",
        ui.card(
            ui.card_header("💭 Text Analytics & Word Clouds"),
            ui.layout_columns(
                ui.card(
                    ui.card_header("User Messages Word Cloud"),
                    ui.output_plot("wordcloud_user")
                ),
                ui.card(
                    ui.card_header("Bot Responses Word Cloud"),
                    ui.output_plot("wordcloud_bot")
                ),
                col_widths=[6, 6]
            ),
            ui.card(
                ui.card_header("Top Keywords Analysis"),
                ui.output_plot("keywords_plot")
            )
        )
    ),
    
    ui.nav_panel(
        "🔥 Heatmaps",
        ui.card(
            ui.card_header("🗺️ Temporal & Pattern Heatmaps"),
            ui.card(
                ui.card_header("Day/Hour Activity Heatmap"),
                ui.output_plot("day_hour_heatmap")
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Weekly Patterns"),
                    ui.output_plot("weekly_pattern")
                ),
                ui.card(
                    ui.card_header("Hourly Distribution"),
                    ui.output_plot("hourly_distribution")
                ),
                col_widths=[6, 6]
            )
        )
    ),
    
    ui.nav_panel(
        "💡 Insights",
        ui.card(
            ui.card_header("🎯 AI-Powered Insights & Recommendations"),
            ui.output_ui("key_insights"),
            ui.output_ui("recommendations"),
            ui.card(
                ui.card_header("📊 Statistical Summary"),
                ui.output_ui("statistical_summary")
            )
        )
    ),
    
    title="🤖 IT Helpdesk Chatbot Analytics Dashboard",
    id="main_navbar",
    fillable=True
)

# Define server logic
def server(input, output, session):
    
    @reactive.calc
    def filtered_data():
        """Reactive filtered dataset based on user inputs"""
        df = df_full.copy()
        
        # Filter by sentiment
        if input.sentiment_filter() != "All":
            df = df[df['Sentiment_Label'] == input.sentiment_filter()]
        
        # Filter by category
        if input.category_filter() != "All":
            df = df[df['Issue_Category'] == input.category_filter()]
        
        # Filter by date range
        if input.date_range() is not None:
            start_date, end_date = input.date_range()
            df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
        
        return df
    
    # Overview Tab Outputs
    @output
    @render.text
    def total_messages():
        return f"{len(filtered_data()):,}"
    
    @output
    @render.text
    def positive_pct():
        df = filtered_data()
        if len(df) > 0:
            pct = (df['Sentiment_Label'] == 'Positive').mean() * 100
            return f"{pct:.1f}%"
        return "0%"
    
    @output
    @render.text
    def avg_msg_length():
        df = filtered_data()
        if len(df) > 0:
            return f"{df['Message_Length'].mean():.0f} chars"
        return "0 chars"
    
    @output
    @render.text
    def top_category():
        df = filtered_data()
        if len(df) > 0:
            return df['Issue_Category'].value_counts().index[0]
        return "N/A"
    
    @output
    @render.plot
    def volume_trend_plot():
        df = filtered_data()
        if len(df) == 0:
            return plt.figure()
        
        daily_counts = df.groupby('Date').size().reset_index(name='Count')
        
        fig, ax = plt.subplots(figsize=(18, 8), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        # Modern gradient line with area fill
        ax.plot(daily_counts['Date'], daily_counts['Count'], 
                marker='o', linewidth=4, markersize=10, 
                color='#667eea', markerfacecolor='#764ba2', 
                markeredgewidth=3, markeredgecolor='white')
        ax.fill_between(daily_counts['Date'], daily_counts['Count'], 
                        alpha=0.3, color='#667eea')
        
        ax.set_title('Daily Message Volume Trend', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_xlabel('Date', fontsize=20, color='#4a5568', fontweight='600')
        ax.set_ylabel('Number of Messages', fontsize=20, color='#4a5568', fontweight='600')
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def sentiment_pie_plot():
        df = filtered_data()
        if len(df) == 0:
            return plt.figure()
        
        sentiment_counts = df['Sentiment_Label'].value_counts()
        colors = {'Positive': '#10b981', 'Neutral': '#f59e0b', 'Negative': '#ef4444'}
        
        fig, ax = plt.subplots(figsize=(12, 12), facecolor='white')
        wedges, texts, autotexts = ax.pie(
            sentiment_counts.values,
            labels=sentiment_counts.index,
            autopct='%1.1f%%',
            colors=[colors.get(label, '#667eea') for label in sentiment_counts.index],
            startangle=90,
            explode=[0.05] * len(sentiment_counts),
            shadow=True,
            textprops={'fontsize': 20, 'fontweight': 'bold'}
        )
        
        for text in texts:
            text.set_color('#2d3748')
            text.set_fontsize(22)
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(18)
        
        ax.set_title('Sentiment Distribution', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=20)
        return fig
    
    @output
    @render.plot
    def category_bar_plot():
        df = filtered_data()
        if len(df) == 0:
            return plt.figure()
        
        category_counts = df['Issue_Category'].value_counts().head(10)
        
        fig, ax = plt.subplots(figsize=(12, 12), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        # Create gradient colors
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(category_counts)))
        bars = ax.barh(category_counts.index, category_counts.values, color=colors, 
                      edgecolor='white', linewidth=2)
        
        ax.set_title('Top Issue Categories', fontsize=20, fontweight='bold', 
                    color='#2d3748', pad=20)
        ax.set_xlabel('Count', fontsize=14, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=12)
        ax.grid(True, alpha=0.2, axis='x', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        
        # Add value labels with background
        for i, (idx, val) in enumerate(category_counts.items()):
            ax.text(val + max(category_counts) * 0.01, i, f' {val}', 
                   va='center', color='#2d3748', fontweight='bold', fontsize=12)
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def message_length_box():
        df = filtered_data()
        if len(df) == 0:
            return plt.figure()
        
        fig, ax = plt.subplots(figsize=(12, 9), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        data_to_plot = []
        labels = []
        for sentiment in ['Positive', 'Neutral', 'Negative']:
            if sentiment in df['Sentiment_Label'].values:
                data = df[df['Sentiment_Label'] == sentiment]['Message_Length']
                if len(data) > 0:
                    data_to_plot.append(data)
                    labels.append(sentiment)
        
        if data_to_plot:
            bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True,
                           boxprops=dict(linewidth=3),
                           whiskerprops=dict(linewidth=3, color='#4a5568'),
                           capprops=dict(linewidth=3, color='#4a5568'),
                           medianprops=dict(linewidth=4, color='white'))
            colors = {'Positive': '#10b981', 'Neutral': '#f59e0b', 'Negative': '#ef4444'}
            for patch, label in zip(bp['boxes'], labels):
                patch.set_facecolor(colors.get(label, '#667eea'))
                patch.set_alpha(0.7)
        
        ax.set_title('Message Length by Sentiment', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_ylabel('Message Length (chars)', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.grid(True, alpha=0.2, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def hourly_heatmap():
        df = filtered_data()
        if len(df) == 0 or 'Hour' not in df.columns or 'Day_of_Week' not in df.columns:
            return plt.figure()
        
        pivot_data = df.groupby(['Day_of_Week', 'Hour']).size().reset_index(name='Count')
        pivot_table = pivot_data.pivot(index='Day_of_Week', columns='Hour', values='Count').fillna(0)
        
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        pivot_table = pivot_table.reindex([day for day in day_order if day in pivot_table.index])
        
        fig, ax = plt.subplots(figsize=(12, 9), facecolor='white')
        sns.heatmap(pivot_table, cmap='RdYlGn_r', annot=False, fmt='g', 
                   cbar_kws={'label': 'Messages'}, ax=ax, linewidths=0.5, linecolor='white')
        ax.set_title('Activity Heatmap (Day/Hour)', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_xlabel('Hour of Day', fontsize=18, color='#4a5568', fontweight='600')
        ax.set_ylabel('Day of Week', fontsize=18, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=14)
        plt.tight_layout()
        return fig
    
    # Sentiment Analysis Tab
    @output
    @render.plot
    def sentiment_histogram():
        df = filtered_data()
        if len(df) == 0:
            return plt.figure()
        
        fig, ax = plt.subplots(figsize=(14, 8), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        n, bins, patches = ax.hist(df['Sentiment_Compound'], bins=30, 
                                   edgecolor='white', linewidth=1.5, alpha=0.8)
        
        # Color gradient based on sentiment
        for i, patch in enumerate(patches):
            bin_center = (bins[i] + bins[i+1]) / 2
            if bin_center < -0.05:
                patch.set_facecolor('#ef4444')
            elif bin_center > 0.05:
                patch.set_facecolor('#10b981')
            else:
                patch.set_facecolor('#f59e0b')
        
        ax.set_title('Sentiment Score Distribution', fontsize=20, fontweight='bold', 
                    color='#2d3748', pad=20)
        ax.set_xlabel('Sentiment Compound Score', fontsize=12, color='#4a5568', fontweight='600')
        ax.set_ylabel('Frequency', fontsize=12, color='#4a5568', fontweight='600')
        ax.axvline(0, color='#6366f1', linestyle='--', linewidth=2.5, label='Neutral', alpha=0.7)
        ax.tick_params(colors='#4a5568', labelsize=10)
        ax.legend(fontsize=11, framealpha=0.9)
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def sentiment_timeline():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        daily_sentiment = df.groupby('Date')['Sentiment_Compound'].mean().reset_index()
        
        fig, ax = plt.subplots(figsize=(14, 8), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        ax.plot(daily_sentiment['Date'], daily_sentiment['Sentiment_Compound'], 
                marker='o', linewidth=3, markersize=8, color='#667eea',
                markerfacecolor='#764ba2', markeredgewidth=2, markeredgecolor='white')
        ax.fill_between(daily_sentiment['Date'], daily_sentiment['Sentiment_Compound'], 0,
                       alpha=0.2, color='#667eea')
        ax.axhline(0, color='#ef4444', linestyle='--', linewidth=2, alpha=0.6, label='Neutral')
        
        ax.set_title('Sentiment Trend Over Time', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_xlabel('Date', fontsize=20, color='#4a5568', fontweight='600')
        ax.set_ylabel('Avg Sentiment Score', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.legend(fontsize=16, framealpha=0.9)
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def category_sentiment_heatmap():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(8, 6), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        category_sentiment = pd.crosstab(df['Issue_Category'], df['Sentiment_Label'], normalize='index') * 100
        
        fig, ax = plt.subplots(figsize=(14, 11), facecolor='white')
        sns.heatmap(category_sentiment, annot=True, fmt='.1f', cmap='RdYlGn', 
                    cbar_kws={'label': 'Percentage (%)'}, ax=ax, linewidths=0.5, linecolor='white',
                    annot_kws={'fontsize': 16})
        ax.set_title('Category vs Sentiment Heatmap', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=20)
        ax.set_xlabel('Sentiment', fontsize=12, color='#4a5568', fontweight='600')
        ax.set_ylabel('Issue Category', fontsize=12, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=10)
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def sentiment_gauge():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        avg_sentiment = df['Sentiment_Compound'].mean()
        
        fig, ax = plt.subplots(figsize=(14, 8), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        # Create a simple gauge representation
        colors = ['#ef4444', '#f59e0b', '#10b981']
        ranges = [(-1, -0.3), (-0.3, 0.3), (0.3, 1)]
        labels = ['Negative', 'Neutral', 'Positive']
        
        for i, (start, end) in enumerate(ranges):
            ax.barh(0, end - start, left=start, height=0.5, color=colors[i], alpha=0.7,
                   edgecolor='white', linewidth=2)
        
        # Add needle
        ax.plot([avg_sentiment, avg_sentiment], [-0.3, 0.3], color='#2d3748', linewidth=4)
        ax.plot(avg_sentiment, 0, 'o', color='#667eea', markersize=20, 
               markeredgewidth=3, markeredgecolor='white')
        
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_title(f'Overall Satisfaction Score: {avg_sentiment:.3f}', 
                    fontsize=28, fontweight='bold', color='#2d3748', pad=25)
        ax.set_yticks([])
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.tick_params(colors='#4a5568', labelsize=18)
        ax.grid(True, alpha=0.2, axis='x', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.tight_layout()
        return fig
    
    @output
    @render.ui
    def sentiment_insights():
        df = filtered_data()
        if len(df) == 0:
            return ui.p("No data available")
        
        sentiment_dist = df['Sentiment_Label'].value_counts(normalize=True) * 100
        pos_pct = sentiment_dist.get('Positive', 0)
        neg_pct = sentiment_dist.get('Negative', 0)
        neu_pct = sentiment_dist.get('Neutral', 0)
        
        return ui.div(
            ui.h4("📊 Key Sentiment Findings"),
            ui.tags.ul(
                ui.tags.li(f"✅ Positive sentiment: {pos_pct:.1f}% of conversations"),
                ui.tags.li(f"😐 Neutral sentiment: {neu_pct:.1f}% of conversations"),
                ui.tags.li(f"⚠️ Negative sentiment: {neg_pct:.1f}% of conversations"),
                ui.tags.li(f"📈 Average sentiment score: {df['Sentiment_Compound'].mean():.3f}"),
                ui.tags.li(f"🎯 Sentiment standard deviation: {df['Sentiment_Compound'].std():.3f}")
            ),
            style="color: white; padding: 20px; background-color: #1e1e1e; border-radius: 10px; margin: 10px;"
        )
    
    # Issue Categories Tab
    @output
    @render.plot
    def category_treemap():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        category_counts = df['Issue_Category'].value_counts()
        
        fig, ax = plt.subplots(figsize=(16, 10), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(category_counts)))
        bars = ax.bar(range(len(category_counts)), category_counts.values, color=colors,
                     edgecolor='white', linewidth=2)
        ax.set_xticks(range(len(category_counts)))
        ax.set_xticklabels(category_counts.index, rotation=45, ha='right')
        ax.set_title('Issue Category Distribution', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_ylabel('Count', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.grid(True, alpha=0.2, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        
        for i, val in enumerate(category_counts.values):
            ax.text(i, val + max(category_counts) * 0.02, str(val), 
                   ha='center', va='bottom', color='#2d3748', fontweight='bold', fontsize=16)
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def category_timeline():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        category_time = df.groupby(['Date', 'Issue_Category']).size().reset_index(name='count')
        
        fig, ax = plt.subplots(figsize=(16, 10), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        colors = plt.cm.Set3(np.linspace(0, 1, 5))
        for i, category in enumerate(df['Issue_Category'].unique()[:5]):  # Top 5 categories
            cat_data = category_time[category_time['Issue_Category'] == category]
            if len(cat_data) > 0:
                ax.plot(cat_data['Date'], cat_data['count'], marker='o', label=category, 
                       linewidth=3, markersize=8, color=colors[i], markeredgewidth=2, 
                       markeredgecolor='white')
        
        ax.set_title('Category Trends Over Time', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_xlabel('Date', fontsize=20, color='#4a5568', fontweight='600')
        ax.set_ylabel('Count', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.legend(loc='best', fontsize=16, framealpha=0.9)
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def category_performance():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(16, 6), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        category_stats = df.groupby('Issue_Category').agg({
            'Sentiment_Compound': 'mean',
            'Message_Length': 'mean',
            'Response_Length': 'mean'
        }).round(2)
        
        fig, axes = plt.subplots(1, 3, figsize=(22, 9), facecolor='white')
        
        # Sentiment by category
        colors1 = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(category_stats)))
        axes[0].barh(category_stats.index, category_stats['Sentiment_Compound'], 
                    color=colors1, edgecolor='white', linewidth=2)
        axes[0].set_facecolor('#f8f9fa')
        axes[0].set_title('Avg Sentiment by Category', fontweight='bold', 
                         color='#2d3748', fontsize=24, pad=20)
        axes[0].set_xlabel('Sentiment Score', color='#4a5568', fontweight='600', fontsize=18)
        axes[0].tick_params(colors='#4a5568', labelsize=14)
        axes[0].grid(True, alpha=0.2, axis='x', linestyle='--')
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)
        
        # Message length by category
        colors2 = plt.cm.Blues(np.linspace(0.4, 0.9, len(category_stats)))
        axes[1].barh(category_stats.index, category_stats['Message_Length'], 
                    color=colors2, edgecolor='white', linewidth=2)
        axes[1].set_facecolor('#f8f9fa')
        axes[1].set_title('Avg Message Length by Category', fontweight='bold', 
                         color='#2d3748', fontsize=24, pad=20)
        axes[1].set_xlabel('Characters', color='#4a5568', fontweight='600', fontsize=18)
        axes[1].tick_params(colors='#4a5568', labelsize=14)
        axes[1].grid(True, alpha=0.2, axis='x', linestyle='--')
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)
        
        # Response length by category
        colors3 = plt.cm.Greens(np.linspace(0.4, 0.9, len(category_stats)))
        axes[2].barh(category_stats.index, category_stats['Response_Length'], 
                    color=colors3, edgecolor='white', linewidth=2)
        axes[2].set_facecolor('#f8f9fa')
        axes[2].set_title('Avg Response Length by Category', fontweight='bold', 
                         color='#2d3748', fontsize=24, pad=20)
        axes[2].set_xlabel('Characters', color='#4a5568', fontweight='600', fontsize=18)
        axes[2].tick_params(colors='#4a5568', labelsize=14)
        axes[2].grid(True, alpha=0.2, axis='x', linestyle='--')
        axes[2].spines['top'].set_visible(False)
        axes[2].spines['right'].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    # Advanced Analytics Tab
    @output
    @render.plot
    def correlation_matrix():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        numeric_cols = ['Sentiment_Compound', 'Message_Length', 'Word_Count', 
                       'Response_Length', 'Sentiment_Positive', 'Sentiment_Negative']
        corr_data = df[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(14, 11), facecolor='white')
        sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, linecolor='white',
                   cbar_kws={'label': 'Correlation'}, ax=ax, annot_kws={'fontsize': 16})
        ax.set_title('Feature Correlation Matrix', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.tick_params(colors='#4a5568', labelsize=16)
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def predictive_forecast():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(12, 7), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        daily_trend = df.groupby('Date').size().reset_index(name='Messages')
        daily_trend['Date_Num'] = range(len(daily_trend))
        
        if len(daily_trend) > 3:
            X = daily_trend['Date_Num'].values.reshape(-1, 1)
            y = daily_trend['Messages'].values
            
            lr = LinearRegression()
            lr.fit(X, y)
            trend_line = lr.predict(X)
            
            # Forecast next 7 days
            future_X = np.arange(len(daily_trend), len(daily_trend) + 7).reshape(-1, 1)
            future_trend = lr.predict(future_X)
            
            fig, ax = plt.subplots(figsize=(16, 9), facecolor='white')
            ax.set_facecolor('#f8f9fa')
            
            ax.plot(daily_trend['Date'], daily_trend['Messages'], 'o-', label='Actual', 
                   linewidth=3, markersize=8, color='#667eea', markeredgewidth=2, 
                   markeredgecolor='white')
            ax.plot(daily_trend['Date'], trend_line, '--', label='Trend', 
                   linewidth=3, color='#ef4444', alpha=0.7)
            
            # Plot forecast
            future_dates = pd.date_range(start=daily_trend['Date'].max() + pd.Timedelta(days=1), periods=7)
            ax.plot(future_dates, future_trend, 's-', label='7-Day Forecast', 
                   linewidth=3, markersize=8, color='#10b981', markeredgewidth=2,
                   markeredgecolor='white', alpha=0.8)
            
            ax.set_title('Message Volume Forecast', fontsize=28, fontweight='bold', 
                        color='#2d3748', pad=25)
            ax.set_xlabel('Date', fontsize=20, color='#4a5568', fontweight='600')
            ax.set_ylabel('Messages', fontsize=20, color='#4a5568', fontweight='600')
            ax.tick_params(colors='#4a5568', labelsize=16)
            ax.legend(fontsize=18, framealpha=0.9)
            ax.grid(True, alpha=0.2, linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#cbd5e0')
            ax.spines['bottom'].set_color('#cbd5e0')
            plt.xticks(rotation=45)
            plt.tight_layout()
            return fig
        
        fig, ax = plt.subplots(figsize=(12, 7), facecolor='white')
        ax.text(0.5, 0.5, 'Insufficient data for forecasting', ha='center', va='center', fontsize=14)
        ax.axis('off')
        return fig
    
    @output
    @render.plot
    def efficiency_analysis():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        df_copy = df.copy()
        df_copy['Efficiency_Ratio'] = df_copy['Response_Length'] / df_copy['Message_Length'].replace(0, 1)
        df_copy['Efficiency_Category'] = pd.cut(df_copy['Efficiency_Ratio'], 
                                           bins=[0, 0.8, 1.5, float('inf')],
                                           labels=['Concise', 'Balanced', 'Detailed'])
        
        efficiency_counts = df_copy['Efficiency_Category'].value_counts()
        colors = {'Concise': '#10b981', 'Balanced': '#f59e0b', 'Detailed': '#ef4444'}
        
        fig, ax = plt.subplots(figsize=(14, 11), facecolor='white')
        wedges, texts, autotexts = ax.pie(
            efficiency_counts.values,
            labels=efficiency_counts.index,
            autopct='%1.1f%%',
            colors=[colors.get(label, '#667eea') for label in efficiency_counts.index],
            startangle=90,
            explode=[0.05] * len(efficiency_counts),
            shadow=True,
            textprops={'fontsize': 20, 'fontweight': 'bold'}
        )
        
        for text in texts:
            text.set_color('#2d3748')
            text.set_fontsize(22)
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(18)
        
        ax.set_title('Response Efficiency Distribution', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=20)
        return fig
    
    @output
    @render.plot
    def category_radar():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 7), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        # Get top 5 categories
        top_categories = df['Issue_Category'].value_counts().head(5).index.tolist()
        
        # Calculate metrics for each category
        metrics = ['Volume', 'Sentiment', 'Msg Length', 'Response Len', 'Complexity']
        
        category_data = []
        for category in top_categories:
            cat_df = df[df['Issue_Category'] == category]
            volume_score = len(cat_df) / len(df) * 100
            sentiment_score = (cat_df['Sentiment_Compound'].mean() + 1) * 50  # Normalize to 0-100
            msg_score = min(cat_df['Message_Length'].mean() / 5, 100)  # Cap at 100
            response_score = min(cat_df['Response_Length'].mean() / 5, 100)
            complexity_score = cat_df['Word_Count'].mean() * 5
            
            category_data.append([volume_score, sentiment_score, msg_score, response_score, complexity_score])
        
        # Create radar chart
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(14, 12), subplot_kw=dict(projection='polar'), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(top_categories)))
        
        for idx, (category, data) in enumerate(zip(top_categories, category_data)):
            data = data + data[:1]
            ax.plot(angles, data, 'o-', linewidth=3, label=category, color=colors[idx], markersize=8)
            ax.fill(angles, data, alpha=0.15, color=colors[idx])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=14, color='#4a5568', fontweight='600')
        ax.set_ylim(0, 100)
        ax.set_title('Multi-Dimensional Category Comparison', fontsize=26, fontweight='bold',
                    color='#2d3748', pad=30)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=13, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.tick_params(colors='#4a5568', labelsize=12)
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def response_time_violin():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 7), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        # Get top 6 categories
        top_cats = df['Issue_Category'].value_counts().head(6).index.tolist()
        filtered_df = df[df['Issue_Category'].isin(top_cats)]
        
        fig, ax = plt.subplots(figsize=(16, 10), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        # Create violin plot for response length by category
        parts = ax.violinplot(
            [filtered_df[filtered_df['Issue_Category'] == cat]['Response_Length'].values 
             for cat in top_cats],
            positions=range(len(top_cats)),
            showmeans=True,
            showmedians=True,
            widths=0.7
        )
        
        # Color the violin plots
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_cats)))
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)
            pc.set_edgecolor('white')
            pc.set_linewidth(2)
        
        # Style the other elements
        for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians', 'cmeans'):
            if partname in parts:
                vp = parts[partname]
                vp.set_edgecolor('#2d3748')
                vp.set_linewidth(2)
        
        ax.set_xticks(range(len(top_cats)))
        ax.set_xticklabels(top_cats, rotation=45, ha='right', fontsize=14, color='#4a5568')
        ax.set_title('Response Length Distribution by Category', fontsize=26, fontweight='bold',
                    color='#2d3748', pad=25)
        ax.set_ylabel('Response Length (characters)', fontsize=18, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=14)
        ax.grid(True, alpha=0.2, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def complexity_bubble():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 7), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        # Create bubble chart: x=message_length, y=response_length, size=word_count, color=sentiment
        fig, ax = plt.subplots(figsize=(16, 11), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        # Sample data if too many points
        plot_df = df.sample(min(500, len(df))).copy()
        
        # Create color map based on sentiment
        sentiment_colors = plot_df['Sentiment_Compound'].apply(
            lambda x: '#10b981' if x > 0.05 else '#ef4444' if x < -0.05 else '#f59e0b'
        )
        
        scatter = ax.scatter(
            plot_df['Message_Length'],
            plot_df['Response_Length'],
            s=plot_df['Word_Count'] * 20,  # Size based on word count
            c=sentiment_colors,
            alpha=0.6,
            edgecolors='white',
            linewidth=2
        )
        
        ax.set_title('Message Complexity Bubble Chart', fontsize=28, fontweight='bold',
                    color='#2d3748', pad=25)
        ax.set_xlabel('User Message Length (characters)', fontsize=20, color='#4a5568', fontweight='600')
        ax.set_ylabel('Bot Response Length (characters)', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#10b981', label='Positive', alpha=0.6),
            Patch(facecolor='#f59e0b', label='Neutral', alpha=0.6),
            Patch(facecolor='#ef4444', label='Negative', alpha=0.6)
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=16, framealpha=0.9,
                 title='Sentiment', title_fontsize=18)
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def engagement_distribution():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 7), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        # Calculate engagement score (combination of message length and sentiment)
        df_copy = df.copy()
        df_copy['Engagement_Score'] = (
            (df_copy['Word_Count'] / df_copy['Word_Count'].max()) * 50 +
            (df_copy['Sentiment_Compound'] + 1) * 25
        )
        
        fig, ax = plt.subplots(figsize=(16, 10), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        # Create histogram with KDE overlay
        n, bins, patches = ax.hist(df_copy['Engagement_Score'], bins=40, 
                                   alpha=0.7, color='#667eea', edgecolor='white', linewidth=1.5)
        
        # Color gradient
        for i, patch in enumerate(patches):
            normalized_height = n[i] / max(n)
            patch.set_facecolor(plt.cm.viridis(normalized_height))
        
        # Add KDE line
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(df_copy['Engagement_Score'].dropna())
        x_range = np.linspace(df_copy['Engagement_Score'].min(), 
                            df_copy['Engagement_Score'].max(), 200)
        kde_values = kde(x_range)
        ax2 = ax.twinx()
        ax2.plot(x_range, kde_values, color='#ef4444', linewidth=4, label='Density')
        ax2.set_ylabel('Density', fontsize=18, color='#ef4444', fontweight='600')
        ax2.tick_params(axis='y', labelcolor='#ef4444', labelsize=14)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_color('#ef4444')
        
        ax.set_title('User Engagement Score Distribution', fontsize=28, fontweight='bold',
                    color='#2d3748', pad=25)
        ax.set_xlabel('Engagement Score', fontsize=20, color='#4a5568', fontweight='600')
        ax.set_ylabel('Frequency', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.grid(True, alpha=0.2, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def sentiment_violin_by_category():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 7), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        # Get top 6 categories
        top_cats = df['Issue_Category'].value_counts().head(6).index.tolist()
        filtered_df = df[df['Issue_Category'].isin(top_cats)]
        
        fig, ax = plt.subplots(figsize=(18, 10), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        # Create violin plot for sentiment by category
        parts = ax.violinplot(
            [filtered_df[filtered_df['Issue_Category'] == cat]['Sentiment_Compound'].values 
             for cat in top_cats],
            positions=range(len(top_cats)),
            showmeans=True,
            showmedians=True,
            widths=0.8
        )
        
        # Color based on average sentiment
        for i, cat in enumerate(top_cats):
            avg_sentiment = filtered_df[filtered_df['Issue_Category'] == cat]['Sentiment_Compound'].mean()
            if avg_sentiment > 0.05:
                color = '#10b981'
            elif avg_sentiment < -0.05:
                color = '#ef4444'
            else:
                color = '#f59e0b'
            
            pc = parts['bodies'][i]
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
            pc.set_edgecolor('white')
            pc.set_linewidth(2)
        
        # Style other elements
        for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians', 'cmeans'):
            if partname in parts:
                vp = parts[partname]
                vp.set_edgecolor('#2d3748')
                vp.set_linewidth(2)
        
        ax.axhline(0, color='#6366f1', linestyle='--', linewidth=2, alpha=0.7, label='Neutral')
        ax.set_xticks(range(len(top_cats)))
        ax.set_xticklabels(top_cats, rotation=45, ha='right', fontsize=16, color='#4a5568', fontweight='600')
        ax.set_title('Sentiment Score Distribution Across Categories', fontsize=28, fontweight='bold',
                    color='#2d3748', pad=25)
        ax.set_ylabel('Sentiment Score', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.legend(fontsize=16, framealpha=0.9)
        ax.grid(True, alpha=0.2, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def complexity_plot():
        df = filtered_data()
        if len(df) == 0:
            fig, ax = plt.subplots(figsize=(10, 7), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        df_copy = df.copy()
        df_copy['Complexity'] = pd.cut(df_copy['Word_Count'], bins=3, labels=['Simple', 'Medium', 'Complex'])
        
        complexity_sentiment = pd.crosstab(df_copy['Complexity'], df_copy['Sentiment_Label'], normalize='index') * 100
        
        fig, ax = plt.subplots(figsize=(14, 9), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        complexity_sentiment.plot(kind='bar', stacked=True, ax=ax, 
                                 color=['#10b981', '#f59e0b', '#ef4444'],
                                 edgecolor='white', linewidth=2)
        ax.set_title('Issue Complexity vs Sentiment', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_xlabel('Query Complexity', fontsize=20, color='#4a5568', fontweight='600')
        ax.set_ylabel('Percentage (%)', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.legend(title='Sentiment', fontsize=16, title_fontsize=18, framealpha=0.9)
        ax.grid(True, alpha=0.2, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.xticks(rotation=0)
        plt.tight_layout()
        return fig
    
    # Word Clouds Tab
    # Word Clouds Tab
    @output
    @render.plot
    def wordcloud_user():
        df = filtered_data()
        if len(df) == 0:
            return plt.figure()
        
        text = ' '.join(df['User_Message'].astype(str))
        
        # Modern gradient colormap
        wordcloud = WordCloud(width=1600, height=800, background_color='white', 
                            colormap='cool', contour_width=2, contour_color='#667eea',
                            max_words=100, relative_scaling=0.5).generate(text)
        
        fig, ax = plt.subplots(figsize=(18, 9), facecolor='white')
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title('User Messages Word Cloud', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def wordcloud_bot():
        df = filtered_data()
        if len(df) == 0:
            return plt.figure()
        
        text = ' '.join(df['Bot_Response'].astype(str))
        
        # Different modern colormap for bot responses
        wordcloud = WordCloud(width=1600, height=800, background_color='white',
                            colormap='viridis', contour_width=2, contour_color='#764ba2',
                            max_words=100, relative_scaling=0.5).generate(text)
        
        fig, ax = plt.subplots(figsize=(18, 9), facecolor='white')
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title('Bot Responses Word Cloud', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def keywords_plot():
        df = filtered_data()
        if len(df) == 0:
            return plt.figure()
        
        # Extract top keywords
        all_words = ' '.join(df['User_Message'].astype(str)).lower().split()
        word_counts = Counter(all_words)
        
        # Remove common stopwords
        stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                    'of', 'with', 'by', 'from', 'is', 'was', 'are', 'were', 'be', 'been',
                    'my', 'i', 'me', 'it', 'this', 'that', 'can', 'cannot'}
        
        filtered_words = {word: count for word, count in word_counts.items() 
                         if word not in stopwords and len(word) > 3}
        
        top_keywords = sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)[:15]
        
        fig, ax = plt.subplots(figsize=(16, 9), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        words, counts = zip(*top_keywords) if top_keywords else ([], [])
        
        # Create gradient colors
        colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(words)))
        bars = ax.barh(words, counts, color=colors, edgecolor='white', linewidth=2)
        
        ax.set_title('Top 15 Keywords in User Messages', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_xlabel('Frequency', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.grid(True, alpha=0.2, axis='x', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        
        for i, val in enumerate(counts):
            ax.text(val + max(counts) * 0.01, i, f' {val}', 
                   va='center', color='#2d3748', fontweight='bold', fontsize=16)
        
        plt.tight_layout()
        return fig
    
    # Heatmaps Tab
    @output
    @render.plot
    def day_hour_heatmap():
        df = filtered_data()
        if len(df) == 0 or 'Hour' not in df.columns or 'Day_of_Week' not in df.columns:
            fig, ax = plt.subplots(figsize=(14, 8), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        pivot_data = df.groupby(['Day_of_Week', 'Hour']).size().reset_index(name='Count')
        pivot_table = pivot_data.pivot(index='Day_of_Week', columns='Hour', values='Count').fillna(0)
        
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        pivot_table = pivot_table.reindex([day for day in day_order if day in pivot_table.index])
        
        fig, ax = plt.subplots(figsize=(18, 10), facecolor='white')
        sns.heatmap(pivot_table, cmap='YlGnBu', annot=True, fmt='g', 
                   cbar_kws={'label': 'Message Count'}, ax=ax, linewidths=0.5, linecolor='white',
                   annot_kws={'fontsize': 14})
        ax.set_title('Activity Heatmap: Day of Week vs Hour of Day', 
                    fontsize=28, fontweight='bold', color='#2d3748', pad=25)
        ax.set_xlabel('Hour of Day', fontsize=20, color='#4a5568', fontweight='600')
        ax.set_ylabel('Day of Week', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def weekly_pattern():
        df = filtered_data()
        if len(df) == 0 or 'Day_of_Week' not in df.columns:
            fig, ax = plt.subplots(figsize=(12, 7), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_counts = df['Day_of_Week'].value_counts().reindex(day_order, fill_value=0)
        
        fig, ax = plt.subplots(figsize=(16, 9), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(day_counts)))
        bars = ax.bar(day_counts.index, day_counts.values, color=colors, 
                     edgecolor='white', linewidth=2)
        ax.set_title('Weekly Message Distribution', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_xlabel('Day of Week', fontsize=20, color='#4a5568', fontweight='600')
        ax.set_ylabel('Number of Messages', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.grid(True, alpha=0.2, axis='y', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        plt.xticks(rotation=45)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(day_counts) * 0.02,
                   f'{int(height)}', ha='center', va='bottom', color='#2d3748', 
                   fontweight='bold', fontsize=16)
        
        plt.tight_layout()
        return fig
    
    @output
    @render.plot
    def hourly_distribution():
        df = filtered_data()
        if len(df) == 0 or 'Hour' not in df.columns:
            fig, ax = plt.subplots(figsize=(12, 7), facecolor='white')
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=14)
            ax.axis('off')
            return fig
        
        hourly_counts = df['Hour'].value_counts().sort_index()
        
        fig, ax = plt.subplots(figsize=(16, 9), facecolor='white')
        ax.set_facecolor('#f8f9fa')
        
        ax.plot(hourly_counts.index, hourly_counts.values, marker='o', 
               linewidth=3, markersize=10, color='#667eea', markerfacecolor='#764ba2',
               markeredgewidth=2, markeredgecolor='white')
        ax.fill_between(hourly_counts.index, hourly_counts.values, alpha=0.3, color='#667eea')
        ax.set_title('24-Hour Activity Distribution', fontsize=28, fontweight='bold', 
                    color='#2d3748', pad=25)
        ax.set_xlabel('Hour of Day', fontsize=20, color='#4a5568', fontweight='600')
        ax.set_ylabel('Number of Messages', fontsize=20, color='#4a5568', fontweight='600')
        ax.tick_params(colors='#4a5568', labelsize=16)
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cbd5e0')
        ax.spines['bottom'].set_color('#cbd5e0')
        ax.set_xticks(range(0, 24, 2))
        plt.tight_layout()
        return fig
    
    # Insights Tab
    @output
    @render.ui
    def key_insights():
        df = filtered_data()
        if len(df) == 0:
            return ui.p("No data available")
        
        insights = []
        
        # Sentiment insights
        sentiment_dist = df['Sentiment_Label'].value_counts(normalize=True) * 100
        pos_pct = sentiment_dist.get('Positive', 0)
        if pos_pct > 60:
            insights.append(f"✅ Excellent satisfaction: {pos_pct:.1f}% positive feedback")
        elif pos_pct > 40:
            insights.append(f"📊 Moderate satisfaction: {pos_pct:.1f}% positive feedback")
        else:
            insights.append(f"⚠️ Low satisfaction: {pos_pct:.1f}% positive feedback - needs attention")
        
        # Category insights
        top_category = df['Issue_Category'].value_counts().index[0]
        category_pct = (df['Issue_Category'].value_counts().iloc[0] / len(df)) * 100
        insights.append(f"🔍 Most common issue: {top_category} ({category_pct:.1f}% of all tickets)")
        
        # Response insights
        avg_response = df['Response_Length'].mean()
        if avg_response > 200:
            insights.append(f"📝 Detailed responses: Average {avg_response:.0f} characters")
        else:
            insights.append(f"⚡ Concise responses: Average {avg_response:.0f} characters")
        
        # Time insights
        if 'Hour' in df.columns:
            peak_hour = df['Hour'].value_counts().index[0]
            insights.append(f"🕐 Peak activity: {peak_hour}:00 - consider staffing optimization")
        
        return ui.div(
            ui.h4("📋 Key Findings"),
            ui.tags.ul(*[ui.tags.li(insight) for insight in insights]),
            style="color: white; padding: 20px; background-color: #1e1e1e; border-radius: 10px; margin: 10px;"
        )
    
    @output
    @render.ui
    def recommendations():
        df = filtered_data()
        if len(df) == 0:
            return ui.p("No data available")
        
        recs = []
        
        # Based on sentiment
        negative_pct = df['Sentiment_Label'].value_counts(normalize=True).get('Negative', 0) * 100
        if negative_pct > 30:
            recs.append("🚨 Priority: Address root causes of negative feedback through staff training")
        elif negative_pct > 15:
            recs.append("📈 Improve: Focus on resolution quality to reduce negative sentiment")
        
        # Based on categories
        category_counts = df['Issue_Category'].value_counts()
        top_cat_pct = (category_counts.iloc[0] / len(df)) * 100
        if top_cat_pct > 40:
            recs.append(f"🎯 Optimize: Create specialized team for {category_counts.index[0]} issues")
        
        # General recommendations
        recs.extend([
            "📊 Monitor: Set up real-time sentiment tracking dashboard",
            "🤖 Automate: Implement chatbot for common queries to reduce workload",
            "📈 Analyze: Weekly review of trends for proactive issue management",
            "🎓 Train: Regular staff training based on performance metrics"
        ])
        
        return ui.div(
            ui.h4("💡 Recommendations"),
            ui.tags.ul(*[ui.tags.li(rec) for rec in recs[:6]]),
            style="color: white; padding: 20px; background-color: #1e1e1e; border-radius: 10px; margin: 10px;"
        )
    
    @output
    @render.ui
    def statistical_summary():
        df = filtered_data()
        if len(df) == 0:
            return ui.p("No data available")
        
        stats = {
            "Total Conversations": f"{len(df):,}",
            "Unique Categories": f"{len(df['Issue_Category'].unique())}",
            "Avg Message Length": f"{df['Message_Length'].mean():.0f} chars",
            "Satisfaction Score": f"{df['Sentiment_Compound'].mean():.3f}",
            "Resolution Efficiency": f"{(df['Sentiment_Label'] == 'Positive').mean() * 100:.1f}%"
        }
        
        stat_items = []
        for key, value in stats.items():
            stat_items.append(ui.div(
                ui.h5(key),
                ui.h3(value),
                style="background-color: #2c2c2c; padding: 15px; border-radius: 8px; margin: 10px; text-align: center;"
            ))
        
        return ui.div(
            ui.layout_columns(*stat_items, col_widths=[2, 2, 2, 3, 3]),
            style="color: white;"
        )

# Create the Shiny app
app = App(app_ui, server)

if __name__ == "__main__":
    app.run()
