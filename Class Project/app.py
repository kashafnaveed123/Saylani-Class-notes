# ============================================================
# app.py  —  THE FACE OF OUR PROJECT 🖥️
# ============================================================
#
# This file ONLY handles:
#   ✅ Page layout & styling
#   ✅ Sidebar controls (sliders, dropdowns, buttons)
#   ✅ Displaying results (charts, tables, metrics)
#
# ALL the machine learning logic lives in backend.py
# This file calls backend functions like:
#   backend.load_dataset(...)
#   backend.train_model(...)
#   backend.evaluate_model(...)
#
# Run this file with:  streamlit run app.py
# ============================================================


# ============================================================
# STEP 1 — Import libraries
# ============================================================
import streamlit as st    # The web-app framework
import backend            # ← Our own backend.py file!
                          #   (This must be in the same folder)


# ============================================================
# STEP 2 — Page configuration  (must be the FIRST st. call)
# ============================================================
st.set_page_config(
    page_title         = "🌲 Random Forest Explorer",
    page_icon          = "🌲",
    layout             = "wide",
    initial_sidebar_state = "expanded",
)


# ============================================================
# STEP 3 — Custom CSS  (makes the app look nice)
# ============================================================
st.markdown("""
<style>
/* ── Page background ── */
.main { background-color: #f0f7f0; }

/* ── Headings ── */
h1 { color: #1a5c2a; font-family: Georgia, serif; }
h2, h3 { color: #2d7a3a; }

/* ── Metric boxes ── */
div[data-testid="metric-container"] {
    background-color : #d4edda;
    border           : 2px solid #28a745;
    border-radius    : 10px;
    padding          : 10px;
}

/* ── Train button ── */
.stButton>button {
    background-color : #28a745;
    color            : white;
    border-radius    : 8px;
    border           : none;
    padding          : 10px 25px;
    font-size        : 16px;
    font-weight      : bold;
    width            : 100%;
}
.stButton>button:hover { background-color: #1a5c2a; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab"] { font-size: 15px; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# STEP 4 — Header
# ============================================================
st.title("🌲 Random Forest Explorer")
st.markdown("#### A Beginner-Friendly Machine Learning App")
st.caption(
    "📁 **Project layout:** `backend.py` handles all ML logic · "
    "`app.py` (this file) handles all the UI"
)
st.markdown("---")


# ============================================================
# STEP 5 — Sidebar: all user controls live here
# ============================================================
st.sidebar.title("🎛️ Control Panel")
st.sidebar.markdown("Adjust settings, then click **Train Model!**")

# ── 5a: Dataset picker ──────────────────────────────────────
st.sidebar.markdown("### 📂 Step 1 — Choose a Dataset")
dataset_choice = st.sidebar.selectbox(
    "Dataset:",
    ["🌸 Iris (Flowers)", "🍷 Wine (Wine Types)", "🏥 Breast Cancer"],
    help="All three are classic beginner datasets built into scikit-learn."
)

# ── 5b: Train / Test split ──────────────────────────────────
st.sidebar.markdown("### ✂️ Step 2 — Split the Data")
test_size = st.sidebar.slider(
    "Test size (%):", 10, 40, 20, 5,
    help="How much data to HOLD BACK for testing. 20% is the standard."
)
st.sidebar.caption(f"🔵 {100 - test_size}% training  |  🟠 {test_size}% testing")

# ── 5c: Model hyperparameters ────────────────────────────────
st.sidebar.markdown("### 🌲 Step 3 — Model Settings")

n_estimators = st.sidebar.slider(
    "Number of trees (n_estimators):", 10, 300, 100, 10,
    help="More trees → usually better accuracy, but slower to train."
)
max_depth = st.sidebar.slider(
    "Max depth per tree (max_depth):", 1, 20, 5,
    help="Deeper trees learn more detail — but can overfit. Try 5 first."
)
min_samples_split = st.sidebar.slider(
    "Min samples to split a node:", 2, 20, 2,
    help="Higher value → simpler trees."
)
random_state = st.sidebar.number_input(
    "Random seed:", 0, 999, 42,
    help="Same seed = same results every run. 42 is a popular choice!"
)

# ── 5d: Train button ─────────────────────────────────────────
st.sidebar.markdown("---")
train_clicked = st.sidebar.button("🚀 Train Model!")
st.sidebar.markdown("---")
st.sidebar.info("💡 **Tip:** Try n_estimators = 10 vs 200 and compare accuracy!")


# ============================================================
# STEP 6 — Load & display dataset  (always visible)
# ============================================================

# Call backend to load the data  ←  THIS is how frontend talks to backend
df, feature_names, target_names, description = backend.load_dataset(dataset_choice)

st.markdown("## 📊 Dataset Overview")
st.markdown(description)

# Key numbers row
c1, c2, c3, c4 = st.columns(4)
c1.metric("📦 Total Rows",    df.shape[0])
c2.metric("📋 Features",      len(feature_names))
c3.metric("🏷️ Classes",       len(target_names))
c4.metric("❓ Missing Values", int(df[feature_names].isnull().sum().sum()))

# Optional raw table
with st.expander("🔍 View Raw Data Table (first 20 rows)"):
    st.dataframe(df.head(20), use_container_width=True)
    st.caption(f"Full dataset has {len(df)} rows.")

# Class distribution chart  — backend draws it, frontend shows it
st.markdown("### Distribution of Classes")
st.caption("How many samples does each class have?")
fig_dist = backend.plot_class_distribution(df, target_names)
st.pyplot(fig_dist)

st.markdown("---")


# ============================================================
# STEP 7 — Theory explainer (collapsible)
# ============================================================
with st.expander("📚 What is a Random Forest? (Click to read!)", expanded=False):
    left, right = st.columns(2)

    with left:
        st.markdown("""
        ### 🌳 The Big Idea

        Imagine asking **one friend** for advice — they might be wrong.
        Asking **100 different friends** and taking the majority answer?
        Much more reliable!

        **Random Forest** works the same way:
        1. Build **many Decision Trees** (= many friends)
        2. Each tree is trained on a **random slice** of the data
        3. Each tree votes on the prediction
        4. **Majority vote = final answer**

        ### 🎯 Why "Random"?
        - Random subset of **training rows** per tree
        - Random subset of **features** considered at each split
        - Diversity → strength!
        """)

    with right:
        st.markdown("""
        ### 📖 Glossary

        | Term | Plain-English Meaning |
        |------|-----------------------|
        | `n_estimators` | Number of trees to build |
        | `max_depth` | How deep each tree grows |
        | Training data | Data the model LEARNS from |
        | Test data | Unseen data used to CHECK it |
        | Accuracy | % of correct predictions |
        | Feature importance | Which column matters most? |
        | Overfitting | Memorised training data, fails on new data |

        ### ✅ Why Random Forest is Great for Beginners
        - Works well without much tuning
        - Handles noisy data gracefully
        - Shows you which features matter
        - Rarely overfits badly
        """)

st.markdown("---")


# ============================================================
# STEP 8 — Training & Results  (only after button click)
# ============================================================
if train_clicked:

    st.markdown("## 🚀 Model Training & Results")

    # ── 8a: Split data ───────────────────────────────────────
    X_train, X_test, y_train, y_test = backend.split_data(
        df, feature_names, test_size, int(random_state)
    )

    col1, col2 = st.columns(2)
    col1.info(f"📚 **Training set:** {len(X_train)} samples — model LEARNS from these")
    col2.info(f"🧪 **Test set:** {len(X_test)} samples — we CHECK performance on these")

    # ── 8b: Train the model ──────────────────────────────────
    with st.spinner("🌲 Growing your forest… please wait!"):
        model = backend.train_model(
            X_train, y_train,
            n_estimators, max_depth, min_samples_split, int(random_state)
        )
    st.success(f"✅ Forest trained! ({n_estimators} trees, max depth {max_depth})")

    # ── 8c: Evaluate the model ───────────────────────────────
    results = backend.evaluate_model(
        model, X_train, X_test, y_train, y_test, target_names
    )

    # ── 8d: Top-level metrics ─────────────────────────────────
    st.markdown("### 🎯 Accuracy Metrics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Test Accuracy",  f"{results['test_accuracy']} %",
              help="How often the model is correct on UNSEEN data")
    m2.metric("Train Accuracy", f"{results['train_accuracy']} %",
              help="How often correct on training data")
    m3.metric("Overfit Gap",    f"{results['overfit_gap']} %",
              help="Train − Test accuracy. >10% suggests overfitting.")

    # Contextual warning / celebration
    if results["overfit_gap"] > 10:
        st.warning(
            f"⚠️ **Possible Overfitting!** Train accuracy is "
            f"{results['overfit_gap']}% higher than test accuracy. "
            "Try reducing **Max Depth** in the sidebar."
        )
    elif results["test_accuracy"] >= 95:
        st.success(f"🎉 Excellent! {results['test_accuracy']}% accuracy!")
    else:
        st.info("💡 Try increasing n_estimators or tuning max_depth.")

    st.markdown("---")

    # ============================================================
    # STEP 9 — Four result tabs
    # ============================================================
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔥 Confusion Matrix",
        "⭐ Feature Importance",
        "🌳 One Tree Peek",
        "📋 Full Report",
    ])

    # ── TAB 1: Confusion Matrix ──────────────────────────────
    with tab1:
        st.markdown("### 🔥 Confusion Matrix")
        st.markdown(
            "> **Diagonal** = correct predictions ✅ &nbsp;&nbsp; "
            "**Off-diagonal** = wrong predictions ❌"
        )
        fig_cm = backend.plot_confusion_matrix(
            results["conf_matrix"], target_names
        )
        st.pyplot(fig_cm)

    # ── TAB 2: Feature Importance ────────────────────────────
    with tab2:
        st.markdown("### ⭐ Feature Importance")
        st.markdown(
            "> Which input column does the forest rely on the most?"
        )
        fig_fi, top_feature, top_score = backend.plot_feature_importance(
            model, feature_names
        )
        st.pyplot(fig_fi)
        st.success(
            f"⭐ Most important feature: **`{top_feature}`** "
            f"(score = `{top_score}`)"
        )

    # ── TAB 3: One Tree Peek ─────────────────────────────────
    with tab3:
        st.markdown("### 🌳 Peek Inside One Tree")
        st.markdown(
            "> Your forest has many trees. Here is what Tree #1 looks like "
            "(depth capped at 3 so it stays readable)."
        )
        fig_tree = backend.plot_single_tree(model, feature_names, target_names)
        st.pyplot(fig_tree)
        st.caption(
            "Each box asks a question. True → go left, False → go right. "
            "Leaf nodes show the predicted class."
        )

    # ── TAB 4: Full Report ───────────────────────────────────
    with tab4:
        st.markdown("### 📋 Full Classification Report")
        st.markdown("""
        | Column | Meaning |
        |--------|---------|
        | **precision** | When it predicts a class, how often is it right? |
        | **recall** | Of all true members of a class, how many did it find? |
        | **f1-score** | Harmonic mean of precision & recall (higher = better) |
        | **support** | How many samples of that class are in the test set? |
        """)
        st.dataframe(
            results["report_df"].style.background_gradient(cmap="Greens"),
            use_container_width=True,
        )

        st.markdown("---")
        st.markdown("### 🔬 First 15 Predictions vs Actual")
        st.dataframe(results["sample_df"], use_container_width=True)

else:
    # ── Welcome screen shown before training ─────────────────
    st.markdown("## 👋 Welcome!")
    st.markdown("""
    ### How to use this app

    1. **👈 Open the sidebar** (left panel)
    2. **Pick a dataset** from the dropdown
    3. **Adjust the sliders** (or keep the defaults — they work great!)
    4. **Click 🚀 Train Model!**
    5. **Explore the 4 result tabs!**

    ---
    ### 💡 Experiment Ideas for Students

    | Experiment | What to change | What to observe |
    |------------|---------------|-----------------|
    | More trees | n_estimators 10 → 300 | Does accuracy improve? |
    | Deeper trees | max_depth 2 → 20 | Does the overfit gap grow? |
    | Different datasets | Switch Iris / Wine / Cancer | Which is easiest? |
    | Less training data | Test size 10% → 40% | Does accuracy drop? |
    """)
    st.info("👈 Ready? Use the **Control Panel** in the sidebar!")


# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.markdown(
    "<center>🌲 Random Forest Explorer &nbsp;|&nbsp; "
    "Frontend: <code>app.py</code> &nbsp;·&nbsp; "
    "Backend: <code>backend.py</code> &nbsp;|&nbsp; "
    "Built with Python + Streamlit</center>",
    unsafe_allow_html=True,
)
