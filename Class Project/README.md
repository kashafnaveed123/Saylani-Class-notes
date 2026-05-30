# 🌲 Random Forest Explorer

A beginner-friendly Machine Learning project built with **Python + Streamlit**.

---

## 📁 Project Structure

```
random_forest_project/
│
├── app.py            ← FRONTEND  — Streamlit UI (layout, sliders, charts display)
├── backend.py        ← BACKEND   — All ML logic  (load data, train, evaluate)
├── requirements.txt  ← Libraries to install
└── README.md         ← This guide
```

### How the two files connect

```
app.py  (frontend)                backend.py  (backend)
──────────────────────────────────────────────────────
import backend             ──►   (loaded into memory)

backend.load_dataset(...)  ──►   loads Iris / Wine / Cancer
backend.split_data(...)    ──►   train_test_split
backend.train_model(...)   ──►   RandomForestClassifier.fit()
backend.evaluate_model(...)──►   accuracy, conf matrix, report
backend.plot_*()           ──►   returns matplotlib figures
```

> 💡 **For Colab students:** Think of `backend.py` as your Colab notebook
> cells (the code that *runs* ML) and `app.py` as the cells that *display*
> results — just with interactive sliders instead of hardcoded values!

---

## 🖥️ VSCode Setup — Step by Step

### Step 1 — Install Python
Download from **https://python.org/downloads**
✅ During install, check **"Add Python to PATH"**

Verify in any terminal:
```
python --version
```

### Step 2 — Install VSCode
Download from **https://code.visualstudio.com**

Install the **Python extension** (by Microsoft) from the Extensions panel.

### Step 3 — Open the project
1. File → Open Folder
2. Select the `random_forest_project` folder
3. You should see `app.py`, `backend.py`, `requirements.txt` in the sidebar ✅

### Step 4 — Open the terminal inside VSCode
Press **Ctrl + `** (backtick key, top-left of keyboard)
OR go to **Terminal → New Terminal**

### Step 5 — Install libraries
```bash
pip install -r requirements.txt
```
Wait for the green "Successfully installed …" message.

### Step 6 — Run the app
```bash
streamlit run app.py
```
A browser window opens at **http://localhost:8501** 🎉

### Step 7 (optional) — Test the backend alone
```bash
python backend.py
```
This runs the self-test at the bottom of `backend.py` and prints accuracy —
great for debugging without the UI!

---

## 🧪 Experiments (Student Assignments)

| # | Experiment | Steps | Expected finding |
|---|-----------|-------|-----------------|
| 1 | More trees | n_estimators: 10 → 300 | Accuracy rises then plateaus |
| 2 | Overfitting | max_depth: 2 → 20 | Train acc rises, test acc drops |
| 3 | Dataset comparison | Try all 3 datasets | Cancer hardest, Iris easiest |
| 4 | Small training set | Test size: 10% → 40% | Accuracy drops with more testing |
| 5 | Feature importance | Compare across datasets | Different features matter each time |

---

## ❓ Common Problems

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `streamlit: command not found` | Run `pip install streamlit` |
| Port already in use | Run `streamlit run app.py --server.port 8502` |
| Browser doesn't open | Manually visit `http://localhost:8501` |
| `python backend.py` errors | Check that all libraries are installed |

---

## 📚 Key Concepts

| Term | Meaning |
|------|---------|
| `n_estimators` | Number of trees in the forest |
| `max_depth` | How deep each tree can grow |
| Train / Test split | Separate data for learning vs. checking |
| Accuracy | % of correct predictions |
| Confusion matrix | Table of right vs. wrong predictions per class |
| Feature importance | How much each column influences the result |
| Overfitting | Model memorised training data, fails on new data |

---

*Built with Python · scikit-learn · Streamlit · matplotlib · seaborn*
