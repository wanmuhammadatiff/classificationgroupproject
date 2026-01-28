import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_squared_error, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt

# -----------------------------
# Helpers
# -----------------------------
def check_missing(df):
    return df.isnull().sum()

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Classification Web App (Random Forest, Gradient Boosting, XG Boosting)", layout="wide")

st.title("Classification Web App (Random Forest, Gradient Boosting, XG Boosting)")
st.caption(
    "Load Airline Customer Satisfaction Dataset, select features & target, train a model classifier and inspect performance."
)


# Sidebar - logo / authors
with st.sidebar:
    st.image(
        "https://brand.umpsa.edu.my/images/2024/02/29/umpsa-bangunan__1764x719.png",
        use_container_width=True,
    )
    st.header("Developers:")
    st.write("- Wan Muhammad Atiff Wan Ahmad Rafidi")
    st.write("- Amirul Asyraf")

    st.divider()
    st.header("1) Dataset Upload")

    df = None

    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)

        file_id = up.name

        if "file_id" not in st.session_state or st.session_state.file_id != file_id:
            st.session_state.file_id = file_id
            st.session_state.df_original = df.copy()
            st.session_state.df_work = df.copy()
            st.session_state.show_missing_info = True

    st.divider()
    st.header("2) Target & Features")

    target_col = None
    feature_cols = []

    if df is not None:
        all_columns = df.columns.tolist()

        default_target = "satisfaction"
        if default_target in all_columns:
            default_index = all_columns.index(default_target)
        else:
            default_index = len(all_columns) - 1

        target_col = st.selectbox("Target column (y)", all_columns, index=default_index)
        feature_cols = st.multiselect(
            "Feature columns (X)",
            [c for c in all_columns if c != target_col],
            default=[c for c in all_columns if c != target_col],
        )

        if len(feature_cols) == 0:
            st.error("Please select at least one feature column.")
            st.stop()

        X = df[feature_cols].values
        y = df[target_col].values

tabs = st.tabs(["📌 Data Preview", "📊 EDA", "🧠 Train Model", "🔎 Prediction"])
# -----------------------------
# Data Preview
# -----------------------------
with tabs[0]:
    if df is None:
        st.info("Load a dataset using the sidebar to start.")
    else:
        df_work = st.session_state.df_work
        df_original = st.session_state.df_original

        st.subheader("Dataset Preview")
        st.dataframe(df_work.head(30), use_container_width=True)

        with st.spinner("Checking missing values... please wait ⚙️"):
            missing_summary = check_missing(df_work)

        total_missing = missing_summary.sum()

        if total_missing == 0:
            st.success("No missing values found in the dataset.")
        else:
            st.warning(f"Detected {total_missing} missing values in the dataset.")
            st.write("Missing values by column:")
            st.write(missing_summary[missing_summary > 0])

        st.divider()
        st.subheader("Missing Value Cleaner (Multi-Column)")

        df_work = st.session_state.df_work

        # Safety: df_work must exist
        if df_work is None or not isinstance(df_work, pd.DataFrame):
            st.error("Working dataset not available. Please upload a dataset first.")
            st.stop()

        missing_counts = df_work.isnull().sum()
        cols_with_missing = missing_counts[missing_counts > 0].index.tolist()

        if len(cols_with_missing) == 0:
            st.success("✅ No missing values to clean.")
        else:
            cols_to_clean = st.multiselect(
                "Select column(s) to clean",
                cols_with_missing
            )

            if len(cols_to_clean) == 0:
                st.info("Select at least one column to clean.")
                st.stop()

            # Show only selected columns summary
            summary_df = pd.DataFrame({
                "Column": cols_to_clean,
                "MissingCount": [int(missing_counts.get(c, 0)) for c in cols_to_clean]
            })
            st.dataframe(summary_df, use_container_width=True)

            method = st.radio(
                "Choose fill method (applies to all selected columns)",
                ["Fill with 0", "Fill with mean (numeric)", "Fill with median (numeric)", "Fill with mode (most frequent)", "Fill with custom value"],
                horizontal=False
            )

            custom_val = None
            if method == "Fill with custom value":
                custom_val = st.text_input("Enter custom value (text or number)", value="0")
                if custom_val is None or str(custom_val).strip() == "":
                    st.warning("Custom value is empty. Please enter a value.")
                    st.stop()

            if st.button("Clean selected column(s)"):
                cleaned = []
                skipped = []
                changes = []

                for col in cols_to_clean:
                    if col not in st.session_state.df_work.columns:
                        skipped.append((col, "column not found"))
                        continue

                    s = st.session_state.df_work[col]
                    missing_before = int(s.isna().sum())

                    if missing_before == 0:
                        skipped.append((col, "no missing values"))
                        continue

                    # Decide fill value
                    if method == "Fill with 0":
                        fill_value = 0

                    elif method == "Fill with mean (numeric)":
                        if pd.api.types.is_numeric_dtype(s):
                            fill_value = float(s.mean())
                        else:
                            skipped.append((col, "not numeric (mean)"))
                            continue

                    elif method == "Fill with median (numeric)":
                        if pd.api.types.is_numeric_dtype(s):
                            fill_value = float(s.median())
                        else:
                            skipped.append((col, "not numeric (median)"))
                            continue

                    elif method == "Fill with mode (most frequent)":
                        modes = s.mode(dropna=True)
                        if len(modes) > 0:
                            fill_value = modes.iloc[0]
                        else:
                            # Column could be all NaN
                            fill_value = 0

                    else:  # custom
                        if pd.api.types.is_numeric_dtype(s):
                            try:
                                fill_value = float(custom_val)
                            except ValueError:
                                skipped.append((col, "custom value not numeric"))
                                continue
                        else:
                            fill_value = custom_val

                    # Apply fill
                    st.session_state.df_work[col] = s.fillna(fill_value)
                    missing_after = int(st.session_state.df_work[col].isna().sum())

                    cleaned.append(col)
                    changes.append((col, missing_before, missing_after, str(fill_value)))

                if cleaned:
                    st.success(f"✅ Cleaned {len(cleaned)} column(s): {', '.join(cleaned)}")
                    st.dataframe(
                        pd.DataFrame(changes, columns=["Column", "MissingBefore", "MissingAfter", "FillValue"]),
                        use_container_width=True
                    )
                    st.session_state.show_missing_info = False

                if skipped:
                    st.warning("Some columns were skipped:")
                    st.dataframe(pd.DataFrame(skipped, columns=["Column", "Reason"]), use_container_width=True)

                st.rerun()

        c1, c2, c3 = st.columns([1.2, 1.2, 2])

        is_cleaned = not df_work.equals(df_original)

        with c1:
            st.markdown("### Dataset Status")

        with c2:
            if is_cleaned:
                st.success("CLEANED ✅")
            else:
                st.info("ORIGINAL 📄")

        with c3:
            if st.button("🔄 Reset cleaned data"):
                st.session_state.df_work = st.session_state.df_original.copy()
                st.session_state.show_missing_info = True
                st.success("Reset done. Working dataset restored to original upload.")
                st.rerun()

with tabs[1]:
    if df is None:
        st.info("Load a dataset using the sidebar to start.")
    else:
        df_work = st.session_state.df_work

        st.subheader("EDA")

        st.write("### Column Distribution (Categorical)")

        # Candidate columns: categorical OR low-unique columns
        candidate_cols = []
        for c in df_work.columns:
            nunique = df_work[c].nunique(dropna=False)
            if df_work[c].dtype == "object" or nunique <= 20:
                candidate_cols.append(c)

        # Default = target_col if possible
        default_index = candidate_cols.index(target_col) if target_col in candidate_cols else 0

        dist_col = st.selectbox(
            "Select column to view distribution",
            candidate_cols,
            index=default_index
        )

        vc = df_work[dist_col].value_counts(dropna=False)

        st.write(f"Value counts for **{dist_col}**:")
        st.dataframe(vc.rename("Count"), use_container_width=True)

        st.bar_chart(vc)

        st.write("### Data Types (Schema Overview)")

        # 1) Data type counts (quick summary)
        dtype_counts = df_work.dtypes.astype(str).value_counts()
        st.write("**Data type counts:**")
        st.dataframe(dtype_counts.rename("Count"), use_container_width=True)

        # 2) Detailed schema table (column-by-column)
        schema_df = pd.DataFrame({
            "Column": df_work.columns,
            "DataType": df_work.dtypes.astype(str),
            "MissingCount": df_work.isna().sum().values,
            "MissingPercent (%)": (df_work.isna().sum() / len(df_work) * 100).round(2).values
        }).sort_values(by="MissingCount", ascending=False)

        st.write("**Column schema:**")
        st.dataframe(schema_df, use_container_width=True)

        st.write("### Numeric Summary")
        num_cols = df_work.select_dtypes(include=[np.number]).columns.tolist()
        st.dataframe(df_work[num_cols].describe().T, use_container_width=True)

with tabs[2]:
    if df is None:
        st.info("Load a dataset using the sidebar to start.")
    else:
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, roc_auc_score
        )

        st.subheader("🧠 Model Selection (Train & Evaluate)")

        df_work = st.session_state.df_work

        if "run_history" not in st.session_state:
            st.session_state.run_history = []

        # -----------------------------
        # Basic validation
        # -----------------------------
        if target_col is None or target_col not in df_work.columns:
            st.error("Target column is not selected or not found.")
            st.stop()

        if feature_cols is None or len(feature_cols) == 0:
            st.error("Please select at least one feature column in the sidebar.")
            st.stop()

        # -----------------------------
        # UI controls (Tab 2 only)
        # -----------------------------
        cA, cB, cC = st.columns(3)
        with cA:
            model_name = st.selectbox("Choose model", ["Random Forest", "Gradient Boosting", "XGBoost"])
        with cB:
            test_size = st.slider("Test size", 0.1, 0.4, 0.2, step=0.05)
        with cC:
            random_state = st.number_input("Random state", value=42, step=1)

        use_scaler = st.checkbox("✅ Apply StandardScaler to numeric features", value=True)
        show_preprocess = st.checkbox("Show preprocessing details (numeric/categorical columns)", value=False)

        # -----------------------------
        # Prepare X, y
        # -----------------------------
        X = df_work[feature_cols].copy()
        y_raw = df_work[target_col].copy()

        # Handle missing in y
        mask = ~y_raw.isna()
        X = X.loc[mask].copy()
        y_raw = y_raw.loc[mask].copy()

        # Encode y (target) safely
        y = None
        if y_raw.dtype == "object":
            y_clean = y_raw.astype(str).str.strip().str.lower()

            # For airline dataset specifically:
            if set(y_clean.unique()).issubset({"satisfied", "neutral or dissatisfied"}):
                y = y_clean.map({"neutral or dissatisfied": 0, "satisfied": 1}).astype(int)
            else:
                # fallback: label encode any string classes
                le = LabelEncoder()
                y = pd.Series(le.fit_transform(y_clean), index=y_clean.index)
                st.info(f"Target encoded with LabelEncoder. Classes: {list(le.classes_)}")
        else:
            y = y_raw.astype(int) if pd.api.types.is_integer_dtype(y_raw) else y_raw

        # -----------------------------
        # Detect numeric vs categorical features
        # -----------------------------
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in X.columns if c not in num_cols]

        if show_preprocess:
            st.write("Numeric columns:", num_cols)
            st.write("Categorical columns:", cat_cols)
            st.write("Scaling:", "ON ✅" if use_scaler else "OFF ❌")

        # OneHotEncoder compatibility (new/old sklearn)
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)

        # Numeric transformer with optional scaling
        if use_scaler and len(num_cols) > 0:
            num_transformer = StandardScaler()
        else:
            num_transformer = "passthrough"

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_transformer, num_cols),
                ("cat", ohe, cat_cols),
            ],
            remainder="drop"
        )

        # GradientBoosting needs dense input (often). RF/XGB are fine with sparse.
        densify = FunctionTransformer(lambda x: x.toarray() if hasattr(x, "toarray") else x)

        # -----------------------------
        # Choose model
        # -----------------------------
        if model_name == "Random Forest":
            model = RandomForestClassifier(
                n_estimators=100,
                random_state=int(random_state),
                class_weight="balanced"
            )
            pipe = Pipeline([("preprocess", preprocessor), ("model", model)])

        elif model_name == "Gradient Boosting":
            model = GradientBoostingClassifier(random_state=int(random_state))
            pipe = Pipeline([("preprocess", preprocessor), ("to_dense", densify), ("model", model)])

        else:  # XGBoost
            model = XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=4,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=int(random_state)
            )
            pipe = Pipeline([("preprocess", preprocessor), ("model", model)])

        # -----------------------------
        # Train + Evaluate
        # -----------------------------
        if st.button("🚀 Train & Evaluate"):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=float(test_size),
                random_state=int(random_state),
                stratify=y if len(pd.unique(y)) > 1 else None
            )

            with st.spinner(f"Training {model_name}..."):
                pipe.fit(X_train, y_train)

            # Predictions
            y_pred = pipe.predict(X_test)

            # Probabilities for ROC-AUC (if available & binary)
            y_prob = None
            roc_auc = None
            if hasattr(pipe, "predict_proba") and len(pd.unique(y_test)) == 2:
                y_prob = pipe.predict_proba(X_test)[:, 1]
                roc_auc = roc_auc_score(y_test, y_prob)

            # Metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)

            # Save into session for Tab 3 (Predict) later
            st.session_state.trained_model = pipe
            st.session_state.last_model_name = model_name
            st.session_state.last_metrics = {
                "Model": model_name,
                "Scaling": "ON" if use_scaler else "OFF",
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1": f1,
                "ROC_AUC": roc_auc
            }

            st.session_state.run_history.append(st.session_state.last_metrics.copy())

            st.success("✅ Training complete!")

            # Show metrics nicely
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy", f"{acc:.3f}")
            m2.metric("Precision", f"{prec:.3f}")
            m3.metric("Recall", f"{rec:.3f}")
            m4.metric("F1", f"{f1:.3f}")
            m5.metric("ROC-AUC", "-" if roc_auc is None else f"{roc_auc:.3f}")

            # Confusion matrix
            st.write("### Confusion Matrix (Test Set)")
            cm = confusion_matrix(y_test, y_pred)
            st.dataframe(
                pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]),
                use_container_width=True
            )

            # Classification report
            st.write("### Classification Report")
            report_dict = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report_dict).T
            report_df = report_df.round(3)
            st.dataframe(report_df, use_container_width=True)

        st.divider()
        st.subheader("📌 Last 5 Runs Summary")

        if "run_history" not in st.session_state or len(st.session_state.run_history) == 0:
            st.info("No runs yet. Train a model to see results.")
        else:
            last5 = st.session_state.run_history[-5:]
            last5_df = pd.DataFrame(last5)

            # show latest first
            last5_df = last5_df.iloc[::-1].reset_index(drop=True)

            # nicer rounding
            for col in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
                if col in last5_df.columns:
                    last5_df[col] = last5_df[col].astype(float).round(4)

            st.dataframe(last5_df, use_container_width=True)

            if st.button("🧹 Clear history"):
                st.session_state.run_history = []
                st.rerun()

with tabs[3]:
    st.subheader("🔎 Predict (Fill-in Inputs)")

    if df is None:
        st.info("Load a dataset using the sidebar to start.")
        st.stop()

    if "trained_model" not in st.session_state:
        st.warning("No trained model found yet. Please train a model in Tab 2 first.")
        st.stop()

    if feature_cols is None or len(feature_cols) == 0:
        st.warning("Please select feature columns in the sidebar first.")
        st.stop()

    df_work = st.session_state.df_work
    model = st.session_state.trained_model

    model_used = st.session_state.get("last_model_name", "Unknown")

    st.info(f"🔍 Prediction Model Used: **{model_used}**")

    scaling_used = st.session_state.get("last_metrics", {}).get("Scaling", "Unknown")
    st.caption(f"Preprocessing: StandardScaler = **{scaling_used}**")

    st.caption("Fill in the feature values below, then click **Predict**.")

    # --- helper: get safe min/max for numeric inputs ---
    def _safe_min_max(series: pd.Series):
        s = pd.to_numeric(series, errors="coerce")
        s = s.dropna()
        if len(s) == 0:
            return 0.0, 1.0
        return float(s.min()), float(s.max())

    # --- Build input form ---
    with st.form("predict_form"):
        input_data = {}

        # Arrange inputs into 2 columns for nicer layout
        col_left, col_right = st.columns(2)

        for i, col in enumerate(feature_cols):
            target_container = col_left if (i % 2 == 0) else col_right

            with target_container:
                s = df_work[col]

                # Numeric column
                if pd.api.types.is_numeric_dtype(s):
                    # Columns that should behave like "real numbers / larger ranges"
                    big_range_cols = {
                        "Flight Distance",
                        "Departure Delay in Minutes",
                        "Arrival Delay in Minutes",
                    }

                    if col == "Age":
                        # Age: integer step 1
                        s_num = pd.to_numeric(s, errors="coerce").dropna()
                        min_v = int(s_num.min()) if len(s_num) else 0
                        max_v = int(s_num.max()) if len(s_num) else 100
                        default_v = int(s_num.median()) if len(s_num) else 30

                        input_data[col] = st.number_input(
                            col,
                            min_value=min_v,
                            max_value=max_v,
                            value=default_v,
                            step=1
                        )

                    elif col in big_range_cols:
                        # Delays / distance: integer minutes/km (step 1)
                        s_num = pd.to_numeric(s, errors="coerce").dropna()
                        min_v = int(s_num.min()) if len(s_num) else 0
                        max_v = int(s_num.max()) if len(s_num) else 5000
                        default_v = int(s_num.median()) if len(s_num) else 0

                        input_data[col] = st.number_input(
                            col,
                            min_value=min_v,
                            max_value=max_v,
                            value=default_v,
                            step=1
                        )

                    else:
                        # All other numeric columns: assume rating 0–5 (integer)
                        # Use selectbox to force valid discrete values
                        default_v = 3
                        # If your dataset has 1–5 instead of 0–5, change list to [1,2,3,4,5]
                        rating_options = [0, 1, 2, 3, 4, 5]
                        input_data[col] = st.selectbox(
                            f"{col} (0–5)",
                            rating_options,
                            index=rating_options.index(default_v)
                        )

                # Categorical / text column
                else:
                    # show most frequent values first
                    vals = s.dropna().astype(str)
                    if len(vals) == 0:
                        options = ["(missing)"]
                        default = options[0]
                    else:
                        top = vals.value_counts().index.tolist()
                        options = top  # already most frequent first
                        default = options[0]

                    input_data[col] = st.selectbox(f"{col}", options, index=0)

        submitted = st.form_submit_button("✅ Predict")

    # --- Run prediction ---
    if submitted:
        # Build 1-row dataframe for pipeline
        X_new = pd.DataFrame([input_data], columns=feature_cols)

        try:
            pred = model.predict(X_new)[0]
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        # Probability (if available)
        prob = None
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_new)
                if proba.shape[1] >= 2:
                    prob = float(proba[0, 1])  # probability of class '1'
            except Exception:
                prob = None

        # Nice label mapping (Airline satisfaction default)
        pred_label = str(pred)

        # If your target is satisfaction-like and binary, map 0/1 to labels
        if str(target_col).strip().lower() == "satisfaction":
            # common mapping used in Tab 2
            if str(pred) in ["1", "1.0"]:
                pred_label = "Satisfied"
            elif str(pred) in ["0", "0.0"]:
                pred_label = "Neutral or Dissatisfied"

        st.divider()
        st.subheader("Prediction Result")

        if pred_label.lower() == "satisfied":
            st.success(f"✅ Predicted: **{pred_label}**")
        elif pred_label.lower() == "neutral or dissatisfied":
            st.error(f"❌ Predicted: **{pred_label}**")
        else:
            st.info(f"Predicted class: **{pred_label}**")

        if prob is not None:
            st.write(f"Probability (class 1): **{prob:.4f}**")

        with st.expander("Show input row used for prediction"):
            st.dataframe(X_new, use_container_width=True)







        
