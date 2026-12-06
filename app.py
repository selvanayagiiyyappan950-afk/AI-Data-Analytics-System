
import streamlit as st
import pandas as pd
import numpy as np
import os
import io

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Data Analytics System",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# 2. CUSTOM CSS - MODERN DARK + PURPLE
# ==================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0B0B14, #111126, #17132B);
    color: #F5F3FF;
    font-family: 'Segoe UI', sans-serif;
}

.main .block-container {
    padding: 2rem 2.5rem;
    max-width: 1500px;
}

h1, h2, h3, h4 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

p, label, li {
    color: #D1CDE5 !important;
}

[data-testid="stSidebar"] {
    background: #131020;
    border-right: 1px solid #352653;
}

[data-testid="stSidebar"] * {
    color: #E9DFFF !important;
}

[data-testid="stMetric"] {
    background: #1A1730;
    border: 1px solid #493477;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.3);
}

[data-testid="stMetricLabel"] {
    color: #C4B5FD !important;
}

[data-testid="stMetricValue"] {
    color: #B88AFF !important;
    font-size: 30px !important;
    font-weight: bold !important;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, #7C3AED, #A855F7);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #9333EA;
    box-shadow: 0 0 15px rgba(168,85,247,0.5);
}

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #211D35 !important;
    color: white !important;
    border: 1px solid #60458D !important;
    border-radius: 8px !important;
}

.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {
    background: #211D35 !important;
    color: white !important;
    border: 1px solid #60458D !important;
}

[data-testid="stFileUploader"] {
    background: #1A1730;
    border: 1px dashed #A855F7;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #171426;
    border: 1px solid #493477;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    background: #211D35;
    color: #D8CCF5 !important;
    border-radius: 8px;
}

.stTabs [aria-selected="true"] {
    background: #7C3AED !important;
    color: white !important;
}

[data-testid="stExpander"] {
    background: #19162B;
    border: 1px solid #493477;
    border-radius: 10px;
}

[data-testid="stAlert"] {
    background: #211D35;
    border: 1px solid #7045A8;
    border-radius: 10px;
}

[data-testid="stPlotlyChart"],
[data-testid="stVegaLiteChart"] {
    background: #171426;
    border: 1px solid #493477;
    border-radius: 12px;
    padding: 10px;
}

hr {
    border-color: #493477 !important;
}

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #0B0B14;
}

::-webkit-scrollbar-thumb {
    background: #7C3AED;
    border-radius: 10px;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. FILE LOADING
# ==================================================

@st.cache_data
def read_uploaded_file(file_bytes, file_name):

    extension = os.path.splitext(file_name)[1].lower()

    if extension == ".csv":
        data = pd.read_csv(io.BytesIO(file_bytes))

    elif extension in [".xlsx", ".xls"]:
        data = pd.read_excel(io.BytesIO(file_bytes))

    else:
        raise ValueError("Unsupported file format.")

    return data


# ==================================================
# 4. DATA CLEANING FUNCTION
# ==================================================

def clean_data(data):

    data = data.copy()

    data.columns = data.columns.astype(str).str.strip()

    data = data.dropna(how="all")
    data = data.dropna(axis=1, how="all")
    data = data.drop_duplicates()

    for col in data.select_dtypes(include="object").columns:

        converted = pd.to_numeric(
            data[col].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        )

        if converted.notna().mean() >= 0.85:
            data[col] = converted

    return data


# ==================================================
# 5. DATASET UPLOAD
# ==================================================

st.sidebar.title("📊 AI Data Analytics")
st.sidebar.markdown("---")
st.sidebar.subheader("Upload Your Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Choose CSV or Excel File",
    type=["csv", "xlsx", "xls"]
)

st.sidebar.caption("Upload your dataset for automatic analysis.")

if uploaded_file is not None:

    try:
        raw_df = read_uploaded_file(
            uploaded_file.getvalue(),
            uploaded_file.name
        )

        df = clean_data(raw_df)

        st.session_state["dataset"] = df
        st.session_state["filename"] = uploaded_file.name

    except Exception as error:
        st.sidebar.error(f"File Error: {error}")
        st.stop()

elif "dataset" in st.session_state:

    df = st.session_state["dataset"]

else:

    default_file = "flipkart_com-ecommerce_sample.csv"

    if os.path.exists(default_file):

        try:
            raw_df = pd.read_csv(default_file)
            df = clean_data(raw_df)

            st.session_state["dataset"] = df
            st.session_state["filename"] = default_file

        except Exception as error:
            st.error(f"Dataset Error: {error}")
            st.stop()

    else:

        st.title("📊 AI Data Analytics System")
        st.info("Upload a CSV or Excel dataset using the sidebar.")
        st.stop()


if df.empty or len(df.columns) == 0:
    st.error("The uploaded dataset is empty. Please upload another dataset.")
    st.stop()


# ==================================================
# 6. DATASET INFORMATION
# ==================================================

numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_cols = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

date_cols = []

for col in df.columns:

    if col in numeric_cols or col in categorical_cols:
        continue

    converted = pd.to_datetime(df[col], errors="coerce")

    if converted.notna().mean() >= 0.8:
        date_cols.append(col)


# ==================================================
# 7. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Explorer",
        "Data Cleaning",
        "Column Analysis",
        "Data Visualization",
        "AI Insights",
        "AI Rating Prediction",
        "Data Quality Checker",
        "Download Reports"
    ]
)

st.sidebar.markdown("---")

st.sidebar.write(
    "📁 File:",
    st.session_state.get("filename", "Dataset")
)

st.sidebar.write("📌 Rows:", f"{len(df):,}")
st.sidebar.write("📌 Columns:", f"{len(df.columns):,}")


# ==================================================
# 8. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("📊 AI Data Analytics Dashboard")

    st.caption("Automatic Dataset Analysis and Visualization")

    st.success(
        f"Dataset loaded successfully: "
        f"{st.session_state.get('filename')}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Total Columns", f"{len(df.columns):,}")
    c3.metric("Numeric Columns", len(numeric_cols))
    c4.metric("Missing Values", f"{int(df.isnull().sum().sum()):,}")

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("Dataset Information")

        st.write("Rows:", df.shape[0])
        st.write("Columns:", df.shape[1])
        st.write("Numeric Columns:", len(numeric_cols))
        st.write("Categorical Columns:", len(categorical_cols))
        st.write("Date Columns:", len(date_cols))

    with right:

        st.subheader("Data Types")

        st.dataframe(
            df.dtypes.astype(str).rename("Data Type"),
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("Missing Values")

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if not missing.empty:
        st.bar_chart(missing)
    else:
        st.success("No missing values found.")


# ==================================================
# 9. DATA EXPLORER
# ==================================================

elif page == "Data Explorer":

    st.title("🔍 Data Explorer")

    st.write("Explore and filter the uploaded dataset.")

    search_column = st.selectbox(
        "Select Search Column",
        df.columns.tolist()
    )

    search_value = st.text_input("Enter Search Value")

    filtered_df = df.copy()

    if search_value:

        filtered_df = filtered_df[
            filtered_df[search_column]
            .astype(str)
            .str.contains(
                search_value,
                case=False,
                na=False,
                regex=False
            )
        ]

    st.write(f"Records Found: {len(filtered_df):,}")

    st.dataframe(filtered_df, use_container_width=True)

    st.download_button(
        "Download Filtered Data",
        filtered_df.to_csv(index=False).encode("utf-8"),
        "filtered_data.csv",
        "text/csv"
    )


# ==================================================
# 10. DATA CLEANING
# ==================================================

elif page == "Data Cleaning":

    st.title("🧹 Data Cleaning Analysis")

    st.subheader("Data Quality Report")

    missing = df.isnull().sum()

    quality = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": missing.values,
        "Missing Percentage": (
            missing.values / max(len(df), 1) * 100
        ).round(2)
    })

    st.dataframe(quality, use_container_width=True)

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Missing Values", int(df.isnull().sum().sum()))
    c2.metric("Duplicate Records", int(df.duplicated().sum()))
    c3.metric("Complete Records", int(df.notna().all(axis=1).sum()))

    st.subheader("Cleaned Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    st.info(
        "The uploaded dataset is cleaned by removing completely empty rows, "
        "empty columns, and duplicate records. Other missing values are reported, "
        "not automatically deleted."
    )


# ==================================================
# 11. COLUMN ANALYSIS
# ==================================================

elif page == "Column Analysis":

    st.title("📋 Column Analysis")

    selected_column = st.selectbox(
        "Select a Column",
        df.columns.tolist()
    )

    selected_data = df[selected_column]

    st.subheader(f"Analysis: {selected_column}")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Values", len(selected_data))
    c2.metric("Unique Values", selected_data.nunique())
    c3.metric("Missing Values", int(selected_data.isnull().sum()))

    if selected_column in numeric_cols:

        st.subheader("Numerical Statistics")

        st.dataframe(
            selected_data.describe().to_frame(),
            use_container_width=True
        )

        st.subheader("Distribution")

        distribution = selected_data.dropna().value_counts().sort_index()

        if not distribution.empty:
            st.bar_chart(distribution)
        else:
            st.info("No valid numerical values available.")

    else:

        st.subheader("Top Categories")

        counts = (
            selected_data.fillna("Missing")
            .astype(str)
            .value_counts()
            .head(15)
        )

        st.bar_chart(counts)

        st.dataframe(
            counts.rename("Count"),
            use_container_width=True
        )


# ==================================================
# 12. DATA VISUALIZATION
# ==================================================

elif page == "Data Visualization":

    st.title("📈 Data Visualization")

    chart_type = st.selectbox(
        "Select Chart Type",
        [
            "Histogram",
            "Bar Chart",
            "Line Chart",
            "Scatter Plot"
        ]
    )

    if chart_type == "Histogram":

        if numeric_cols:

            col = st.selectbox("Select Numeric Column", numeric_cols)

            values = df[col].dropna()

            if not values.empty:

                counts, edges = np.histogram(values, bins=10)

                histogram = pd.DataFrame({
                    "Range": [
                        f"{edges[i]:.2f} - {edges[i+1]:.2f}"
                        for i in range(len(edges) - 1)
                    ],
                    "Count": counts
                }).set_index("Range")

                st.bar_chart(histogram)

            else:
                st.warning("This column has no valid numeric values.")

        else:
            st.warning("No numeric columns available.")

    elif chart_type == "Bar Chart":

        if categorical_cols:

            col = st.selectbox(
                "Select Category Column",
                categorical_cols
            )

            counts = (
                df[col].fillna("Missing")
                .astype(str)
                .value_counts()
                .head(15)
            )

            st.bar_chart(counts)

        else:
            st.warning("No categorical columns available.")

    elif chart_type == "Line Chart":

        if numeric_cols:

            col = st.selectbox("Select Numeric Column", numeric_cols)

            st.line_chart(
                df[col].dropna().reset_index(drop=True)
            )

        else:
            st.warning("No numeric columns available.")

    elif chart_type == "Scatter Plot":

        if len(numeric_cols) >= 2:

            x_col = st.selectbox("Select X Axis", numeric_cols)

            y_col = st.selectbox(
                "Select Y Axis",
                [c for c in numeric_cols if c != x_col]
            )

            scatter_data = df[[x_col, y_col]].dropna()

            st.scatter_chart(
                scatter_data,
                x=x_col,
                y=y_col
            )

        else:
            st.warning("At least two numeric columns are required.")


# ==================================================
# 13. AI INSIGHTS
# ==================================================

elif page == "AI Insights":

    st.title("🤖 Automatic Data Insights")

    st.write("The system generates insights from the uploaded dataset.")

    st.subheader("Dataset Summary")

    st.write(
        f"The dataset contains {len(df):,} records "
        f"and {len(df.columns)} columns."
    )

    st.write(
        f"There are {len(numeric_cols)} numerical columns "
        f"and {len(categorical_cols)} categorical columns."
    )

    st.markdown("---")

    st.subheader("Data Quality Insights")

    missing_total = int(df.isnull().sum().sum())
    duplicate_total = int(df.duplicated().sum())

    if missing_total == 0:
        st.success("No missing values were detected.")
    else:
        st.warning(f"The dataset contains {missing_total} missing values.")
        st.write(df.isnull().sum()[df.isnull().sum() > 0])

    if duplicate_total > 0:
        st.warning(f"{duplicate_total} duplicate records were detected.")
    else:
        st.success("No duplicate records were detected.")

    st.markdown("---")

    st.subheader("Numerical Insights")

    if numeric_cols:

        for col in numeric_cols:

            series = df[col].replace([np.inf, -np.inf], np.nan).dropna()

            if series.empty:
                continue

            st.write(f"**{col}**")
            st.write(f"Average: {series.mean():,.2f}")
            st.write(f"Minimum: {series.min():,.2f}")
            st.write(f"Maximum: {series.max():,.2f}")
            st.write(f"Median: {series.median():,.2f}")

            if series.nunique() > 1:
                st.write(f"Standard Deviation: {series.std():,.2f}")

            st.markdown("---")

    else:
        st.info("No numerical columns found.")

    st.subheader("Categorical Insights")

    if categorical_cols:

        for col in categorical_cols:

            st.write(f"**{col}**")

            top = (
                df[col].fillna("Missing")
                .astype(str)
                .value_counts()
                .head(5)
            )

            st.dataframe(
                top.rename("Count"),
                use_container_width=True
            )

    else:
        st.info("No categorical columns found.")

    st.caption(
        "These are automatic statistical insights, not responses "
        "generated by a language model."
    )


# ==================================================
# 14. AI RATING PREDICTION
# ==================================================

elif page == "AI Rating Prediction":

    st.title("🤖 AI Rating Prediction")

    st.write("Predict ratings using Machine Learning.")

    # Find possible rating columns, including numeric text columns.
    rating_candidates = [
        col for col in df.columns
        if any(
            word in col.lower()
            for word in ["rating", "score", "marks"]
        )
        and pd.to_numeric(
            df[col].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        ).notna().sum() >= 10
    ]

    if not rating_candidates:

        st.warning("No numeric rating column found in your dataset.")

        st.info(
            "Upload a dataset containing a numeric rating or score column."
        )

    else:

        target = st.selectbox(
            "Select Rating Column to Predict",
            rating_candidates
        )

        # Prepare dataset
        data = df.copy()

        # Convert rating columns into numeric values
        for col in rating_candidates:

            data[col] = pd.to_numeric(
                data[col].astype(str).str.replace(",", "", regex=False),
                errors="coerce"
            )

        data = data.replace([np.inf, -np.inf], np.nan)
        data = data.dropna(subset=[target])

        # Remove columns that cannot help prediction
        feature_cols = [
            col for col in data.columns
            if col != target and data[col].notna().any()
        ]

        if len(data) < 10:

            st.warning(
                "At least 10 valid records are required for prediction."
            )

        elif not feature_cols:

            st.warning("No usable feature columns available.")

        elif data[target].nunique() < 2:

            st.warning(
                "The selected rating column must contain at least "
                "two different rating values."
            )

        else:

            X = data[feature_cols]
            y = data[target]

            numeric_features = X.select_dtypes(
                include=np.number
            ).columns.tolist()

            categorical_features = X.select_dtypes(
                exclude=np.number
            ).columns.tolist()

            transformers = []

            if numeric_features:

                numeric_pipeline = Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="median"))
                ])

                transformers.append(
                    ("numeric", numeric_pipeline, numeric_features)
                )

            if categorical_features:

                categorical_pipeline = Pipeline(steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="constant",
                            fill_value="Missing"
                        )
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ])

                transformers.append(
                    (
                        "categorical",
                        categorical_pipeline,
                        categorical_features
                    )
                )

            if not transformers:

                st.warning("No usable input features found.")

            else:

                preprocessor = ColumnTransformer(
                    transformers=transformers
                )

                model = Pipeline(steps=[
                    ("preprocessor", preprocessor),
                    (
                        "regressor",
                        RandomForestRegressor(
                            n_estimators=100,
                            random_state=42
                        )
                    )
                ])

                if st.button("🚀 Train AI Prediction Model"):

                    try:

                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=0.2,
                            random_state=42
                        )

                        model.fit(X_train, y_train)

                        predictions = model.predict(X_test)

                        mae = mean_absolute_error(
                            y_test,
                            predictions
                        )

                        r2 = r2_score(
                            y_test,
                            predictions
                        )

                        st.session_state["rating_model"] = model
                        st.session_state["rating_features"] = feature_cols
                        st.session_state["rating_target"] = target
                        st.session_state["rating_numeric_features"] = numeric_features
                        st.session_state["rating_categorical_features"] = categorical_features

                        st.success("AI Model Trained Successfully!")

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Mean Absolute Error",
                            f"{mae:.3f}"
                        )

                        col2.metric(
                            "R2 Score",
                            f"{r2:.3f}"
                        )

                        result_df = pd.DataFrame({
                            "Actual Rating": y_test.values,
                            "Predicted Rating": predictions
                        })

                        st.subheader("Actual vs Predicted Ratings")

                        st.dataframe(
                            result_df,
                            use_container_width=True
                        )

                    except Exception as error:

                        st.error(f"Model training failed: {error}")

                # New prediction section
                st.divider()

                st.subheader("🔮 Predict a New Rating")

                if (
                    "rating_model" in st.session_state
                    and st.session_state.get("rating_target") == target
                ):

                    trained_model = st.session_state["rating_model"]
                    trained_features = st.session_state["rating_features"]

                    with st.form("rating_prediction_form"):

                        st.write("Enter new record details:")

                        new_record = {}

                        for col in trained_features:

                            if col in numeric_features:

                                default_value = pd.to_numeric(
                                    df[col],
                                    errors="coerce"
                                ).median()

                                if pd.isna(default_value):
                                    default_value = 0

                                new_record[col] = st.number_input(
                                    col,
                                    value=float(default_value)
                                )

                            else:

                                new_record[col] = st.text_input(
                                    col,
                                    value=""
                                )

                        submitted = st.form_submit_button(
                            "Predict Rating"
                        )

                    if submitted:

                        try:

                            input_df = pd.DataFrame(
                                [new_record],
                                columns=trained_features
                            )

                            predicted_rating = trained_model.predict(
                                input_df
                            )[0]

                            st.success(
                                f"Predicted Rating: {predicted_rating:.2f}"
                            )

                        except Exception as error:

                            st.error(
                                f"Prediction failed: {error}"
                            )

                else:

                    st.info(
                        "Train the AI model first to predict a new rating."
                    )


# ==================================================
# 15. DATA QUALITY CHECKER
# ==================================================

elif page == "Data Quality Checker":

    st.title("🔍 Data Quality Checker")

    st.write(
        "Automatically analyze the quality of your uploaded dataset."
    )

    total_rows = len(df)
    total_columns = len(df.columns)

    missing_values = df.isnull().sum()
    total_missing = int(missing_values.sum())

    duplicate_rows = int(df.duplicated().sum())

    empty_columns = int(df.isnull().all().sum())
    empty_rows = int(df.isnull().all(axis=1).sum())

    total_cells = total_rows * total_columns

    if total_cells > 0:

        quality_score = (
            (total_cells - total_missing) / total_cells
        ) * 100

    else:
        quality_score = 0

    quality_score = max(0, quality_score)

    # Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", total_rows)
    col2.metric("Total Columns", total_columns)
    col3.metric("Quality Score", f"{quality_score:.2f}%")

    col4, col5, col6 = st.columns(3)

    col4.metric("Missing Values", total_missing)
    col5.metric("Duplicate Rows", duplicate_rows)
    col6.metric("Empty Columns", empty_columns)

    st.divider()

    # Missing value report
    st.subheader("📊 Missing Value Analysis")

    missing_report = pd.DataFrame({
        "Column Name": df.columns,
        "Missing Values": missing_values.values,
        "Missing Percentage": (
            missing_values.values / max(total_rows, 1) * 100
        ).round(2)
    })

    st.dataframe(
        missing_report,
        use_container_width=True
    )

    # Duplicate report
    st.subheader("🔁 Duplicate Records")

    if duplicate_rows > 0:
        st.warning(f"{duplicate_rows} duplicate records found.")
    else:
        st.success("No duplicate records found.")

    # Empty rows and columns
    st.subheader("📋 Empty Data Analysis")

    st.write(f"Empty Rows: {empty_rows}")
    st.write(f"Empty Columns: {empty_columns}")

    # Data types
    st.subheader("🧾 Column Data Types")

    dtype_report = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(
        dtype_report,
        use_container_width=True
    )

    # Recommendations
    st.subheader("💡 Data Quality Recommendations")

    if total_missing > 0:
        st.warning("Handle missing values before model training.")

    if duplicate_rows > 0:
        st.warning("Consider reviewing duplicate records.")

    if empty_columns > 0:
        st.warning("Consider removing completely empty columns.")

    if total_missing == 0 and duplicate_rows == 0:
        st.success(
            "Your dataset has no missing values or duplicate rows."
        )

    st.info(
        "This checker reports dataset quality issues. "
        "It does not automatically modify your original dataset."
    )


# ==================================================
# 16. DOWNLOAD REPORTS
# ==================================================

elif page == "Download Reports":

    st.title("📥 Download Reports")

    st.write(
        "Download your dataset and analysis reports."
    )

    st.subheader("Dataset Download")

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Dataset as CSV",
        data=csv_data,
        file_name="cleaned_dataset.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Data Quality Report")

    report = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(report, use_container_width=True)

    report_csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Data Quality Report",
        data=report_csv,
        file_name="data_quality_report.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Dataset Summary")

    summary = pd.DataFrame({
        "Metric": [
            "Total Records",
            "Total Columns",
            "Numeric Columns",
            "Categorical Columns",
            "Missing Values",
            "Duplicate Records"
        ],
        "Value": [
            len(df),
            len(df.columns),
            len(numeric_cols),
            len(categorical_cols),
            int(df.isnull().sum().sum()),
            int(df.duplicated().sum())
        ]
    })

    st.dataframe(summary, use_container_width=True)

    summary_csv = summary.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Dataset Summary",
        data=summary_csv,
        file_name="dataset_summary.csv",
        mime="text/csv"
    )


# ==================================================
# 17. SIDEBAR FOOTER
# ==================================================

st.sidebar.markdown("---")

st.sidebar.caption("AI Data Analytics System")

st.sidebar.caption(
    "Python | Streamlit | Pandas | Scikit-learn"
)
