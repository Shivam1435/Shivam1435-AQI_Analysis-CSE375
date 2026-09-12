import os
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(page_title="AQI Dashboard", page_icon="🌿", layout="wide")
st.title("🌿 AQI Analysis Dashboard")
st.caption("Data source: data.gov.in — Real-time Air Quality Index, India")
st.divider()

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH  = os.path.join(BASE_DIR, "aqi.csv")
MODEL_PATH = os.path.join(BASE_DIR, "aqi_model.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip() for c in df.columns]

    # Pivot: one row per station, one column per pollutant
    pivot = df.pivot_table(
        index=["country", "state", "city", "station", "last_update", "latitude", "longitude"],
        columns="pollutant_id",
        values="pollutant_avg",
        aggfunc="mean",
    ).reset_index()
    pivot.columns.name = None

    # Make sure standard pollutant columns exist
    for col in ["PM2.5", "PM10", "NO2", "OZONE", "SO2", "NH3"]:
        if col not in pivot.columns:
            pivot[col] = np.nan

    # AQI category based on PM2.5
    def aqi_category(val):
        if pd.isna(val):      return "Unknown"
        elif val <= 30:       return "Good"
        elif val <= 60:       return "Satisfactory"
        elif val <= 90:       return "Moderate"
        elif val <= 120:      return "Poor"
        elif val <= 250:      return "Very Poor"
        else:                 return "Severe"

    pivot["AQI_Category"] = pivot["PM2.5"].apply(aqi_category)
    return df, pivot

raw_df, pivot_df = load_data()
POLLUTANTS = [p for p in ["PM2.5", "PM10", "NO2", "OZONE", "SO2", "NH3"] if p in pivot_df.columns]

# ------------------------------------------------------------------
# Sidebar — filters
# ------------------------------------------------------------------
st.sidebar.header("🔎 Filters")

all_states = sorted(pivot_df["state"].dropna().unique())
selected_states = st.sidebar.multiselect(
    "Select States",
    options=all_states,
    default=list(all_states[:8]),
)

selected_pollutants = st.sidebar.multiselect(
    "Select Pollutants",
    options=POLLUTANTS,
    default=POLLUTANTS,
)

top_n = st.sidebar.slider("Top N Cities", 5, 25, 10, 5)

# Apply state filter
df = pivot_df[pivot_df["state"].isin(selected_states)].copy() if selected_states else pivot_df.copy()
active_poll = [p for p in selected_pollutants if p in df.columns and df[p].notna().sum() > 0]

# ------------------------------------------------------------------
# Navigation tabs
# ------------------------------------------------------------------
tab_overview, tab_charts, tab_cities, tab_map, tab_predict = st.tabs([
    "📊 Overview",
    "📈 Pollutant Charts",
    "🏙️ City Rankings",
    "🗺️ Map",
    "🤖 Prediction",
])

# ==================================================================
# TAB 1 — OVERVIEW
# ==================================================================
with tab_overview:
    st.subheader("Key Metrics")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Avg PM2.5",  f"{df['PM2.5'].mean():.1f} μg/m³"  if "PM2.5" in df else "N/A")
    col2.metric("Avg PM10",   f"{df['PM10'].mean():.1f} μg/m³"   if "PM10"  in df else "N/A")
    col3.metric("Avg NO₂",    f"{df['NO2'].mean():.1f} μg/m³"    if "NO2"   in df else "N/A")
    col4.metric("Cities",     df["city"].nunique())
    col5.metric("States",     df["state"].nunique())

    st.divider()

    # AQI Category bar chart (matplotlib — simple)
    st.subheader("AQI Category Distribution")
    cat_counts = df["AQI_Category"].value_counts()
    category_colors = {
        "Good":         "green",
        "Satisfactory": "limegreen",
        "Moderate":     "gold",
        "Poor":         "orange",
        "Very Poor":    "red",
        "Severe":       "darkred",
        "Unknown":      "gray",
    }
    colors = [category_colors.get(c, "steelblue") for c in cat_counts.index]

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")
    bars = ax.bar(cat_counts.index, cat_counts.values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("AQI Category", color="white")
    ax.set_ylabel("Number of Stations", color="white")
    ax.set_title("Stations per AQI Category", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334")
    for bar, val in zip(bars, cat_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, str(val),
                ha="center", color="white", fontsize=10)
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # PM2.5 by state bar chart
    if "PM2.5" in df.columns:
        st.subheader("Average PM2.5 by State")
        state_pm25 = df.groupby("state")["PM2.5"].mean().sort_values(ascending=False)
        fig2, ax2 = plt.subplots(figsize=(14, 5))
        fig2.patch.set_facecolor("#0d1b2a")
        ax2.set_facecolor("#0d1b2a")
        ax2.bar(state_pm25.index, state_pm25.values, color="steelblue", edgecolor="white", linewidth=0.4)
        ax2.set_xlabel("State", color="white")
        ax2.set_ylabel("Avg PM2.5 (μg/m³)", color="white")
        ax2.tick_params(colors="white", axis="both")
        plt.xticks(rotation=60, ha="right", color="white", fontsize=8)
        for spine in ax2.spines.values():
            spine.set_edgecolor("#334")
        st.pyplot(fig2)
        plt.close(fig2)

# ==================================================================
# TAB 2 — POLLUTANT CHARTS
# ==================================================================
with tab_charts:
    if not active_poll:
        st.warning("No pollutant data available. Adjust your filters.")
    else:
        st.subheader("Average Pollutant Levels by State")
        state_means = df.groupby("state")[active_poll].mean()

        fig3, ax3 = plt.subplots(figsize=(14, 6))
        fig3.patch.set_facecolor("#0d1b2a")
        ax3.set_facecolor("#0d1b2a")
        state_means.plot(kind="bar", ax=ax3, width=0.8)
        ax3.set_xlabel("State", color="white")
        ax3.set_ylabel("Avg Concentration (μg/m³)", color="white")
        ax3.set_title("Pollutant Levels by State", color="white")
        ax3.tick_params(colors="white")
        ax3.legend(facecolor="#0d1b2a", labelcolor="white")
        plt.xticks(rotation=60, ha="right", color="white", fontsize=8)
        for spine in ax3.spines.values():
            spine.set_edgecolor("#334")
        st.pyplot(fig3)
        plt.close(fig3)

        st.divider()

        # Box plots
        st.subheader("Pollutant Distribution (Box Plot)")
        box_data = df[active_poll].dropna(how="all")
        fig4, ax4 = plt.subplots(figsize=(12, 5))
        fig4.patch.set_facecolor("#0d1b2a")
        ax4.set_facecolor("#0d1b2a")
        bp = ax4.boxplot(
            [box_data[p].dropna() for p in active_poll],
            labels=active_poll,
            patch_artist=True,
            medianprops=dict(color="yellow", linewidth=2),
        )
        colors_box = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b"]
        for patch, color in zip(bp["boxes"], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax4.set_ylabel("Concentration (μg/m³)", color="white")
        ax4.tick_params(colors="white")
        for spine in ax4.spines.values():
            spine.set_edgecolor("#334")
        st.pyplot(fig4)
        plt.close(fig4)

        st.divider()

        # Summary stats table
        st.subheader("Summary Statistics")
        st.dataframe(df[active_poll].describe().round(2), use_container_width=True)

# ==================================================================
# TAB 3 — CITY RANKINGS
# ==================================================================
with tab_cities:
    if "PM2.5" not in df.columns:
        st.warning("PM2.5 data not available.")
    else:
        city_avg = df.groupby(["city", "state"])["PM2.5"].mean().dropna().reset_index()
        city_avg = city_avg.sort_values("PM2.5", ascending=False)

        col_top, col_clean = st.columns(2)

        with col_top:
            st.subheader(f"🔴 Top {top_n} Most Polluted Cities")
            top_cities = city_avg.head(top_n)
            fig5, ax5 = plt.subplots(figsize=(7, max(4, top_n * 0.45)))
            fig5.patch.set_facecolor("#0d1b2a")
            ax5.set_facecolor("#0d1b2a")
            ax5.barh(top_cities["city"], top_cities["PM2.5"], color="tomato", edgecolor="white", linewidth=0.4)
            ax5.set_xlabel("Avg PM2.5 (μg/m³)", color="white")
            ax5.invert_yaxis()
            ax5.tick_params(colors="white")
            for spine in ax5.spines.values():
                spine.set_edgecolor("#334")
            st.pyplot(fig5)
            plt.close(fig5)

        with col_clean:
            st.subheader(f"🟢 Top {top_n} Cleanest Cities")
            clean_cities = city_avg.tail(top_n).sort_values("PM2.5")
            fig6, ax6 = plt.subplots(figsize=(7, max(4, top_n * 0.45)))
            fig6.patch.set_facecolor("#0d1b2a")
            ax6.set_facecolor("#0d1b2a")
            ax6.barh(clean_cities["city"], clean_cities["PM2.5"], color="mediumseagreen", edgecolor="white", linewidth=0.4)
            ax6.set_xlabel("Avg PM2.5 (μg/m³)", color="white")
            ax6.tick_params(colors="white")
            for spine in ax6.spines.values():
                spine.set_edgecolor("#334")
            st.pyplot(fig6)
            plt.close(fig6)

# ==================================================================
# TAB 4 — MAP
# ==================================================================
with tab_map:
    st.subheader("🗺️ Station Locations on India Map")

    map_df = df.dropna(subset=["latitude", "longitude"]).copy()
    map_df = map_df[
        map_df["latitude"].between(5, 38) &
        map_df["longitude"].between(65, 100)
    ]

    if map_df.empty:
        st.warning("No location data available for selected filters.")
    else:
        # Streamlit built-in map (simple)
        map_data = map_df[["latitude", "longitude", "city", "state"]].rename(
            columns={"latitude": "lat", "longitude": "lon"}
        )
        st.map(map_data, zoom=4)

        st.divider()

        # PM2.5 scatter on lat/lon using matplotlib
        if "PM2.5" in map_df.columns:
            st.subheader("PM2.5 Level by Location")
            plot_map = map_df.dropna(subset=["PM2.5"])
            fig7, ax7 = plt.subplots(figsize=(12, 7))
            fig7.patch.set_facecolor("#0d1b2a")
            ax7.set_facecolor("#111")
            sc = ax7.scatter(
                plot_map["longitude"], plot_map["latitude"],
                c=plot_map["PM2.5"], cmap="RdYlGn_r",
                s=60, alpha=0.8, edgecolors="white", linewidths=0.3
            )
            plt.colorbar(sc, ax=ax7, label="PM2.5 (μg/m³)")
            ax7.set_xlabel("Longitude", color="white")
            ax7.set_ylabel("Latitude", color="white")
            ax7.set_title("PM2.5 Pollution Map — India", color="white")
            ax7.tick_params(colors="white")
            for spine in ax7.spines.values():
                spine.set_edgecolor("#334")
            st.pyplot(fig7)
            plt.close(fig7)

# ==================================================================
# TAB 5 — PREDICTION
# ==================================================================
with tab_predict:
    st.subheader("🤖 Predict PM2.5 Using Machine Learning")
    st.info("The model uses **PM10, NO2, OZONE, SO2, NH3** to predict **PM2.5**. "
            "It is trained on the dataset and saved as a pickle file for reuse.")

    FEATURES = [p for p in ["PM10", "NO2", "OZONE", "SO2", "NH3"] if p in pivot_df.columns]
    TARGET   = "PM2.5"

    # ── Train & save model with pickle ──────────────────────────────
    def train_and_save_model():
        """Train Random Forest on full dataset, save to pickle."""
        model_df = pivot_df[FEATURES + [TARGET]].dropna()
        if len(model_df) < 20:
            return None, None, None

        X = model_df[FEATURES]
        y = model_df[TARGET]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        r2  = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        # Save model to pickle file
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": model, "features": FEATURES}, f)

        return model, r2, mae

    def load_model_from_pickle():
        """Load the saved model from pickle file."""
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, "rb") as f:
                data = pickle.load(f)
            return data["model"], data["features"]
        return None, None

    # ── Load or train model ──────────────────────────────────────────
    if not TARGET in pivot_df.columns or len(FEATURES) < 2:
        st.error("Not enough pollutant columns to build a model.")
    else:
        # Check if pickle exists
        model_exists = os.path.exists(MODEL_PATH)

        col_status, col_btn = st.columns([2, 1])
        with col_status:
            if model_exists:
                st.success(f"✅ Saved model found: `aqi_model.pkl`")
            else:
                st.warning("⚠️ No saved model found. Click **Train & Save Model** to create one.")

        with col_btn:
            if st.button("🔄 Train & Save Model", key="train_btn"):
                with st.spinner("Training Random Forest model... please wait"):
                    model, r2, mae = train_and_save_model()
                if model:
                    st.success(f"✅ Model trained and saved!  R² = {r2:.3f}  |  MAE = {mae:.2f} μg/m³")
                else:
                    st.error("Not enough data to train.")

        # Load from pickle
        saved_model, saved_features = load_model_from_pickle()

        if saved_model is None:
            st.info("👆 Train the model first using the button above.")
        else:
            st.divider()

            # ── Model info ───────────────────────────────────────────
            st.subheader("📊 Feature Importance")
            importances = saved_model.feature_importances_
            imp_df = pd.DataFrame({
                "Pollutant":  saved_features,
                "Importance": importances
            }).sort_values("Importance", ascending=False)

            fig8, ax8 = plt.subplots(figsize=(8, 4))
            fig8.patch.set_facecolor("#0d1b2a")
            ax8.set_facecolor("#0d1b2a")
            ax8.barh(imp_df["Pollutant"], imp_df["Importance"],
                     color="steelblue", edgecolor="white", linewidth=0.4)
            ax8.set_xlabel("Importance", color="white")
            ax8.set_title("Which pollutant matters most for predicting PM2.5?", color="white")
            ax8.invert_yaxis()
            ax8.tick_params(colors="white")
            for spine in ax8.spines.values():
                spine.set_edgecolor("#334")
            st.pyplot(fig8)
            plt.close(fig8)

            st.divider()

            # ── Prediction form ──────────────────────────────────────
            st.subheader("🎯 Enter Pollutant Values to Predict PM2.5")

            defaults = {"PM10": 80.0, "NO2": 20.0, "OZONE": 30.0, "SO2": 10.0, "NH3": 8.0}
            max_vals = {"PM10": 800.0, "NO2": 200.0, "OZONE": 150.0, "SO2": 100.0, "NH3": 100.0}

            user_vals = {}
            cols = st.columns(len(saved_features))
            for i, feat in enumerate(saved_features):
                with cols[i]:
                    user_vals[feat] = st.number_input(
                        label=f"{feat} (μg/m³)",
                        min_value=0.0,
                        max_value=max_vals.get(feat, 300.0),
                        value=defaults.get(feat, 50.0),
                        step=1.0,
                        key=f"input_{feat}"
                    )

            if st.button("🔮 Predict PM2.5", key="predict_btn"):
                input_array = np.array([[user_vals[f] for f in saved_features]])
                predicted_pm25 = float(saved_model.predict(input_array)[0])
                predicted_pm25 = max(0.0, predicted_pm25)

                # AQI category
                if predicted_pm25 <= 30:
                    category, color = "Good",        "🟢"
                elif predicted_pm25 <= 60:
                    category, color = "Satisfactory","🟡"
                elif predicted_pm25 <= 90:
                    category, color = "Moderate",    "🟠"
                elif predicted_pm25 <= 120:
                    category, color = "Poor",        "🔴"
                elif predicted_pm25 <= 250:
                    category, color = "Very Poor",   "🔴"
                else:
                    category, color = "Severe",      "☠️"

                health_tips = {
                    "Good":         "Air quality is great. No precautions needed.",
                    "Satisfactory": "Air quality is acceptable. Sensitive individuals should be cautious.",
                    "Moderate":     "Some people may experience effects. Reduce outdoor activity.",
                    "Poor":         "Health effects for everyone. Wear a mask outdoors.",
                    "Very Poor":    "Serious health effects. Avoid going outside.",
                    "Severe":       "Emergency level! Everyone should stay indoors.",
                }

                st.divider()
                st.subheader("📋 Prediction Result")

                res1, res2, res3 = st.columns(3)
                with res1:
                    st.metric("Predicted PM2.5", f"{predicted_pm25:.1f} μg/m³")
                with res2:
                    st.metric("AQI Category", f"{color} {category}")
                with res3:
                    st.metric("Data Model", "Random Forest")

                st.info(f"💡 **Health Advisory:** {health_tips[category]}")
