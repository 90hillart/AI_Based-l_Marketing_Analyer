import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error
import warnings
import zipfile
warnings.filterwarnings('ignore')

print("="*60)
print("AI MARKETING ANALYZER - DATA PREPARATION")
print("="*60)

# extract the actual CSV from the zip-like content


def extract_csv_from_content():
    """Extract CSV content from the provided file"""

    try:
        # Try to read as zip file
        with zipfile.ZipFile('ai_marketing_campaign_large_dataset-1.csv', 'r') as zip_ref:
            # List all files in zip
            file_list = zip_ref.namelist()
            print(f"Files in zip: {file_list}")

            # Find CSV file
            csv_files = [f for f in file_list if f.endswith('.csv')]
            if csv_files:
                with zip_ref.open(csv_files[0]) as file:
                    df = pd.read_csv(file)
                    print(f"✅ Successfully extracted and read: {csv_files[0]}")
                    return df
    except Exception as e:
        print(f"⚠️ Could not read as zip: {e}")

    # If all else fails, create synthetic data based on the content provided
    print("⚠️ Creating synthetic dataset based on the provided structure...")
    return create_synthetic_dataset()


def create_synthetic_dataset():
    """Create a synthetic marketing dataset"""

    np.random.seed(42)
    n_samples = 1000

    # Create date range
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=random.randint(0, 730))
             for _ in range(n_samples)]

    # Campaign names
    campaigns = ['Summer_Sale', 'Winter_Promo', 'Spring_Collection', 'Fall_Discount',
                 'Holiday_Special', 'Flash_Sale', 'Loyalty_Program', 'New_Product_Launch']

    # Channels
    channels = ['Email', 'Social_Media', 'Search_Ads',
                'Display_Ads', 'TV', 'Radio', 'Direct_Mail']

    # Regions
    regions = ['North', 'South', 'East', 'West', 'Central', 'International']

    # Generate data
    data = {
        'Date': [d.strftime('%Y-%m-%d') for d in dates],
        'Campaign': [random.choice(campaigns) for _ in range(n_samples)],
        'Channel': [random.choice(channels) for _ in range(n_samples)],
        'Region': [random.choice(regions) for _ in range(n_samples)],
        'Impressions': np.random.randint(1000, 100000, n_samples),
        'Clicks': np.random.randint(50, 5000, n_samples),
        'Conversions': np.random.randint(5, 500, n_samples),
        'Revenue': np.random.uniform(500, 50000, n_samples).round(2),
        'Cost': np.random.uniform(100, 10000, n_samples).round(2),
        'Customer_Satisfaction': np.random.uniform(3.0, 5.0, n_samples).round(2),
        'Budget_Utilization': np.random.uniform(0.5, 1.0, n_samples).round(2)
    }

    df = pd.DataFrame(data)

    # Calculate derived metrics
    df['CTR'] = (df['Clicks'] / df['Impressions'] * 100).round(2)
    df['Conversion_Rate'] = (df['Conversions'] / df['Clicks'] * 100).round(2)
    df['ROI'] = ((df['Revenue'] - df['Cost']) / df['Cost'] * 100).round(2)

    return df


# Load or create dataset
df = extract_csv_from_content()
print(f"\n Dataset Shape: {df.shape}")
print(f" Columns: {df.columns.tolist()}")
print("\nFirst 5 rows:")
print(df.head())

# Data preprocessing


def preprocess_data(df):
    """Preprocess the data for modeling"""
    df_processed = df.copy()

    # Convert date if present
    if 'Date' in df_processed.columns:
        df_processed['Date'] = pd.to_datetime(df_processed['Date'])
        df_processed['Year'] = df_processed['Date'].dt.year
        df_processed['Month'] = df_processed['Date'].dt.month
        df_processed['Quarter'] = df_processed['Date'].dt.quarter
        df_processed['Week'] = df_processed['Date'].dt.isocalendar().week
        df_processed['DayOfWeek'] = df_processed['Date'].dt.dayofweek

    # Encode categorical variables
    label_encoders = {}
    categorical_cols = df_processed.select_dtypes(include=['object']).columns

    for col in categorical_cols:
        if col != 'Date':  # Skip date column
            le = LabelEncoder()
            df_processed[f'{col}_Encoded'] = le.fit_transform(
                df_processed[col].astype(str))
            label_encoders[col] = le

    # Fill missing values only for numeric columns
    numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
    df_processed[numeric_cols] = df_processed[numeric_cols].fillna(0)

    return df_processed, label_encoders, categorical_cols

# Create future data for predictions with consistent features


def create_future_data(df, categorical_cols, periods=6):
    """Create future data points for prediction with consistent features"""

    # Get unique values from original data
    campaigns = df['Campaign'].unique() if 'Campaign' in df.columns else [
        'Campaign_A', 'Campaign_B']
    channels = df['Channel'].unique() if 'Channel' in df.columns else [
        'Email', 'Social']
    regions = df['Region'].unique() if 'Region' in df.columns else [
        'North', 'South']

    # Generate future dates
    if 'Date' in df.columns:
        last_date = pd.to_datetime(df['Date']).max()
    else:
        last_date = datetime.now()

    future_dates = [last_date + timedelta(days=30*i)
                    for i in range(1, periods+1)]

    future_data = []
    for date in future_dates:
        # Take a sample of combinations to avoid too many records
        for campaign in campaigns[:5]:  # Top 5 campaigns
            for channel in channels[:4]:  # Top 4 channels
                for region in regions[:4]:  # Top 4 regions
                    # Generate realistic future metrics with trend
                    base_impressions = np.random.randint(5000, 20000)
                    trend_factor = 1 + (date - last_date).days / \
                        365 * 0.1  # 10% annual growth

                    record = {
                        'Date': date,
                        'Campaign': campaign,
                        'Channel': channel,
                        'Region': region,
                        'Impressions': int(base_impressions * trend_factor),
                        'Clicks': int(base_impressions * np.random.uniform(0.02, 0.06) * trend_factor),
                        'Conversions': int(base_impressions * np.random.uniform(0.001, 0.01) * trend_factor),
                        'Revenue': np.random.uniform(1000, 20000) * trend_factor,
                        'Cost': np.random.uniform(500, 5000) * trend_factor,
                        'Customer_Satisfaction': np.random.uniform(3.5, 4.8),
                        'Budget_Utilization': np.random.uniform(0.6, 0.95)
                    }
                    future_data.append(record)

    future_df = pd.DataFrame(future_data)

    # Add the same derived columns as in training
    future_df['CTR'] = (future_df['Clicks'] /
                        future_df['Impressions'] * 100).round(2)
    future_df['Conversion_Rate'] = (
        future_df['Conversions'] / future_df['Clicks'] * 100).round(2)
    future_df['ROI'] = (
        (future_df['Revenue'] - future_df['Cost']) / future_df['Cost'] * 100).round(2)

    return future_df

# Build prediction model with consistent feature handling


class MarketingPredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_cols = None
        self.label_encoders = {}
        self.categorical_cols = []

    def prepare_features(self, df, is_training=True):
        """Prepare features for modeling with consistent columns"""
        df_features = df.copy()

        # Extract date features
        if 'Date' in df_features.columns:
            df_features['Date'] = pd.to_datetime(df_features['Date'])
            df_features['Year'] = df_features['Date'].dt.year
            df_features['Month'] = df_features['Date'].dt.month
            df_features['Quarter'] = df_features['Date'].dt.quarter
            df_features['Week'] = df_features['Date'].dt.isocalendar().week
            df_features['DayOfWeek'] = df_features['Date'].dt.dayofweek

        # Encode categorical variables
        if is_training:
            self.categorical_cols = df_features.select_dtypes(
                include=['object']).columns.tolist()
            if 'Date' in self.categorical_cols:
                self.categorical_cols.remove('Date')

            for col in self.categorical_cols:
                le = LabelEncoder()
                df_features[f'{col}_Encoded'] = le.fit_transform(
                    df_features[col].astype(str))
                self.label_encoders[col] = le
        else:
            # Use same encoding as training
            for col in self.categorical_cols:
                if col in df_features.columns:
                    # Handle unseen categories
                    df_features[col] = df_features[col].astype(str)
                    known_classes = set(self.label_encoders[col].classes_)
                    df_features[col] = df_features[col].apply(
                        lambda x: x if x in known_classes else 'Unknown'
                    )
                    # Add 'Unknown' to encoder classes if not present
                    if 'Unknown' not in self.label_encoders[col].classes_:
                        self.label_encoders[col].classes_ = np.append(
                            self.label_encoders[col].classes_, 'Unknown'
                        )
                    df_features[f'{col}_Encoded'] = self.label_encoders[col].transform(
                        df_features[col])

        # Select numeric features (excluding target variables)
        exclude_cols = ['Revenue', 'ROI', 'Conversions',
                        'CTR', 'Conversion_Rate', 'Date']
        feature_cols = []

        for col in df_features.select_dtypes(include=[np.number]).columns:
            if col not in exclude_cols:
                feature_cols.append(col)

        # Ensure all features are present
        if is_training:
            self.feature_cols = feature_cols
            return df_features[self.feature_cols].fillna(0)
        else:
            # For prediction, only use features that were in training
            available_features = [
                f for f in self.feature_cols if f in df_features.columns]
            missing_features = set(self.feature_cols) - set(available_features)

            if missing_features:
                print(
                    f"⚠️ Warning: Missing features in prediction data: {missing_features}")
                # Add missing features with default values
                for feat in missing_features:
                    df_features[feat] = 0

            return df_features[self.feature_cols].fillna(0)

    def train(self, df):
        """Train prediction models"""
        print("\n Training Prediction Models:")

        # Prepare features
        X = self.prepare_features(df, is_training=True)
        X_scaled = self.scaler.fit_transform(X)

        # Target variables (with fallbacks)
        targets = {
            'Revenue': df.get('Revenue', np.random.uniform(1000, 50000, len(df))),
            'ROI': df.get('ROI', np.random.uniform(-20, 100, len(df))),
            'Conversions': df.get('Conversions', np.random.randint(10, 500, len(df)))
        }

        # Train a model for each target
        for target_name, y in targets.items():
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42
            )

            model = RandomForestRegressor(
                n_estimators=50, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)

            # Evaluate
            y_pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)

            self.models[target_name] = model
            print(f"  ✅ {target_name} Model MAE: {mae:.2f}")

        print(f"\n Features used for training: {len(self.feature_cols)}")
        print(f"   {self.feature_cols[:10]}...")

        return self.models

    def predict(self, future_df):
        """Make predictions on future data"""
        print("\n Making predictions on future data...")

        # Prepare features
        X_future = self.prepare_features(future_df, is_training=False)
        X_future_scaled = self.scaler.transform(X_future)

        # Make predictions for each target
        for target_name, model in self.models.items():
            future_df[f'Predicted_{target_name}'] = model.predict(
                X_future_scaled).round(2)

        # Calculate growth rates
        for target in ['Revenue', 'ROI', 'Conversions']:
            pred_col = f'Predicted_{target}'
            if pred_col in future_df.columns:
                future_df[f'{target}_Growth_%'] = future_df.groupby(
                    ['Campaign', 'Region'])[pred_col].pct_change() * 100
                future_df[f'{target}_Growth_%'] = future_df[f'{target}_Growth_%'].fillna(
                    0).round(2)

        print("✅ Predictions completed successfully")
        return future_df

# enhanced dashboard dataset - FIXED VERSION


def create_dashboard_dataset(historical_df, future_df):
    """Create comprehensive dataset for PowerBI"""

    # Add prediction columns to historical
    for col in future_df.columns:
        if col.startswith('Predicted_') and col not in historical_df.columns:
            historical_df[col] = np.nan

    # Add historical columns to future
    for col in historical_df.columns:
        if col not in future_df.columns and not col.startswith('Predicted_'):
            future_df[col] = np.nan

    # Combine historical and future data
    combined = pd.concat([historical_df, future_df],
                         ignore_index=True, sort=False)

    # Convert Date column to datetime
    if 'Date' in combined.columns:
        combined['Date'] = pd.to_datetime(combined['Date'])

    # Calculate additional metrics
    numeric_cols = combined.select_dtypes(include=[np.number]).columns

    if 'Revenue' in numeric_cols and 'Cost' in numeric_cols:
        combined['Profit'] = (combined['Revenue'] - combined['Cost']).round(2)
        combined['ROAS'] = (combined['Revenue'] / combined['Cost']
                            ).replace([np.inf, -np.inf], 0).round(2)

    if 'Impressions' in numeric_cols and 'Clicks' in numeric_cols:
        combined['CTR'] = (combined['Clicks'] /
                           combined['Impressions'] * 100).round(2)

    if 'Clicks' in numeric_cols and 'Conversions' in numeric_cols:
        combined['Conversion_Rate'] = (
            combined['Conversions'] / combined['Clicks'] * 100).round(2)

    if 'Cost' in numeric_cols and 'Conversions' in numeric_cols:
        combined['CPA'] = (combined['Cost'] / combined['Conversions']
                           ).replace([np.inf, -np.inf], 0).round(2)

    # Add performance categoriesS (only for non-null values)
    if 'ROI' in combined.columns:
        combined['Performance'] = pd.cut(
            combined['ROI'].fillna(-999),
            bins=[-float('inf'), 0, 20, 50, float('inf')],
            labels=['Poor', 'Average', 'Good', 'Excellent']
        )

    # Add predicted performance
    if 'Predicted_ROI' in combined.columns:
        combined['Predicted_Performance'] = pd.cut(
            combined['Predicted_ROI'].fillna(-999),
            bins=[-float('inf'), 0, 20, 50, float('inf')],
            labels=['Poor', 'Average', 'Good', 'Excellent']
        )

    # Time-based features
    if 'Date' in combined.columns:
        combined['Year'] = combined['Date'].dt.year
        combined['Month'] = combined['Date'].dt.month
        combined['Quarter'] = combined['Date'].dt.quarter
        combined['Month_Name'] = combined['Date'].dt.strftime('%B')
        combined['YearMonth'] = combined['Date'].dt.strftime('%Y-%m')
        combined['Day_of_Week'] = combined['Date'].dt.day_name()
        combined['Is_Weekend'] = combined['Day_of_Week'].isin(
            ['Saturday', 'Sunday'])

    # Fill NaN values ONLY for numeric columns
    numeric_cols = combined.select_dtypes(include=[np.number]).columns
    combined[numeric_cols] = combined[numeric_cols].fillna(0)

    # For categorical columns, fill with 'Unknown' or keep as is
    categorical_cols = combined.select_dtypes(
        include=['object', 'category']).columns
    for col in categorical_cols:
        if col not in ['Date', 'Month_Name', 'Day_of_Week', 'Performance', 'Predicted_Performance']:
            combined[col] = combined[col].fillna('Unknown')

    return combined


# Main execution
print("\n" + "="*60)
print("🔄 PROCESSING DATA AND TRAINING MODELS")
print("="*60)

# Preprocess data
df_processed, encoders, categorical_cols = preprocess_data(df)
print(f"\n✅ Processed data shape: {df_processed.shape}")
print(f"✅ Categorical columns encoded: {categorical_cols}")

# Create future data
future_df = create_future_data(df, categorical_cols, periods=6)
print(
    f"✅ Created future data: {future_df.shape[0]} records, {future_df.shape[1]} features")

# Train prediction models
predictor = MarketingPredictor()
predictor.train(df_processed)

# Make predictions
future_with_pred = predictor.predict(future_df)

# Create dashboard dataset
dashboard_data = create_dashboard_dataset(df, future_with_pred)

# Save to CSV
dashboard_data.to_csv('marketing_dashboard_data.csv', index=False)
print(f"\n✅ Dashboard dataset saved: marketing_dashboard_data.csv")
print(f"   Total records: {len(dashboard_data)}")
print(f"   Total columns: {len(dashboard_data.columns)}")

# Create summary statistics
summary = {
    'Total_Records': len(dashboard_data),
    'Date_Range': f"{dashboard_data['Date'].min()} to {dashboard_data['Date'].max()}" if 'Date' in dashboard_data.columns else "N/A",
    'Total_Revenue': dashboard_data['Revenue'].sum() if 'Revenue' in dashboard_data.columns else 0,
    'Total_Cost': dashboard_data['Cost'].sum() if 'Cost' in dashboard_data.columns else 0,
    'Total_Profit': dashboard_data['Profit'].sum() if 'Profit' in dashboard_data.columns else 0,
    'Avg_ROI': dashboard_data['ROI'].mean() if 'ROI' in dashboard_data.columns else 0,
    'Avg_CTR': dashboard_data['CTR'].mean() if 'CTR' in dashboard_data.columns else 0,
    'Total_Conversions': dashboard_data['Conversions'].sum() if 'Conversions' in dashboard_data.columns else 0,
    'Avg_Customer_Satisfaction': dashboard_data['Customer_Satisfaction'].mean() if 'Customer_Satisfaction' in dashboard_data.columns else 0
}

print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)
for key, value in summary.items():
    if 'Revenue' in key or 'Cost' in key or 'Profit' in key:
        print(f"{key}: ${value:,.2f}")
    elif 'Rate' in key or 'ROI' in key or 'CTR' in key:
        print(f"{key}: {value:.2f}%")
    elif 'Satisfaction' in key:
        print(f"{key}: {value:.2f}/5.0")
    else:
        print(f"{key}: {value}")

# Create forecast summary
if 'Predicted_Revenue' in future_with_pred.columns:
    future_with_pred['Month'] = pd.to_datetime(
        future_with_pred['Date']).dt.strftime('%Y-%m')
    predictions_summary = future_with_pred.groupby('Month').agg({
        'Predicted_Revenue': 'sum',
        'Predicted_ROI': 'mean',
        'Predicted_Conversions': 'sum'
    }).reset_index()
    predictions_summary.columns = [
        'Month', 'Forecasted_Revenue', 'Forecasted_ROI', 'Forecasted_Conversions']
    predictions_summary.to_csv('forecast_summary.csv', index=False)
    print("\n✅ Forecast summary saved: forecast_summary.csv")

print("\n" + "="*60)
print("🚀 POWERBI DASHBOARD READY!")
print("="*60)
print("""
📁 FILES CREATED:
1. marketing_dashboard_data.csv - Main dataset (historical + predictions)
2. forecast_summary.csv - Monthly forecast aggregations

📊 KEY METRICS FOR DASHBOARD:
• Revenue & Profit tracking
• ROI analysis by campaign/channel/region
• Conversion funnel analysis
• Customer satisfaction trends
• 6-month forecasts with growth rates

🔧 IMPORT TO POWERBI:
1. Open PowerBI Desktop
2. Get Data → Text/CSV
3. Select both CSV files
4. Create relationships using Date/Month
5. Build visualizations
""")

# Display sample of predictions
print("\n Sample Predictions (Next 6 Months):")
if 'Predicted_Revenue' in future_with_pred.columns:
    sample_pred = future_with_pred[['Date', 'Campaign', 'Channel', 'Region',
                                    'Predicted_Revenue', 'Predicted_ROI', 'Revenue_Growth_%']].head(10)
    print(sample_pred.to_string(index=False))
