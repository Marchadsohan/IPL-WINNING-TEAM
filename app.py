import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="IPL Win Predictor", page_icon="🏏", layout="centered")

@st.cache_resource
def load_model():
    with open("rf_win_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("feature_cols.pkl", "rb") as f:
        feat_cols = pickle.load(f)
    return model, feat_cols

model, feat_cols = load_model()

TEAMS = [
    'Chennai Super Kings',
    'Delhi Daredevils',
    'Kings XI Punjab',
    'Kolkata Knight Riders',
    'Mumbai Indians',
    'Rajasthan Royals',
    'Royal Challengers Bangalore',
    'Sunrisers Hyderabad'
]

def predict_win(batting_team, bowling_team, runs, wickets, overs, runs_left, balls_left):
    crr          = runs / overs if overs > 0 else 0
    rrr          = (runs_left / (balls_left / 6)) if balls_left > 0 else 0
    wickets_left = 10 - wickets

    bat_enc  = [1 if batting_team == t else 0 for t in TEAMS]
    bowl_enc = [1 if bowling_team == t else 0 for t in TEAMS]
    numeric  = [runs, wickets, runs_left, balls_left, wickets_left, crr, rrr]

    n   = model.n_features_in_
    row = bat_enc + bowl_enc + numeric
    while len(row) < n:
        row.append(0)
    row = np.array([row[:n]])

    proba = model.predict_proba(row)[0]
    return round(proba[1] * 100, 1), round(proba[0] * 100, 1)


st.title("🏏 IPL Win Probability Predictor")
st.markdown("Predict **who will win** based on the live 2nd innings match situation.")
st.divider()

col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox("🏏 Batting Team (Chasing)", TEAMS, index=3)
with col2:
    bowl_opts    = [t for t in TEAMS if t != batting_team]
    bowling_team = st.selectbox("🎳 Bowling Team (Defending)", bowl_opts)

st.divider()
st.subheader("📊 Current Match Situation")

c1, c2, c3 = st.columns(3)
target  = c1.number_input("🎯 Target Score",   min_value=50,  max_value=400, value=165)
runs    = c2.number_input("🏃 Runs Scored",     min_value=0,   max_value=400, value=80)
wickets = c3.number_input("⚡ Wickets Fallen",  min_value=0,   max_value=9,   value=3)

c4, c5 = st.columns(2)
overs      = c4.number_input("⏱️ Overs Completed", min_value=0.1, max_value=19.5,
                               value=10.0, step=0.1, format="%.1f")
balls_done = int(overs * 6)
balls_left = max(0, 120 - balls_done)
runs_left  = max(0, target - runs)
c5.metric("Balls Remaining", balls_left)

st.divider()

if st.button("🔮 Predict Win Probability", use_container_width=True, type="primary"):

    bat_prob, bowl_prob = predict_win(
        batting_team, bowling_team,
        runs, wickets, overs, runs_left, balls_left
    )

    st.subheader("🏆 Win Probability")
    col_a, col_b = st.columns(2)
    col_a.metric(f"🏏 {batting_team}", f"{bat_prob}%",
                 delta="Favourites" if bat_prob > bowl_prob else "Underdogs")
    col_b.metric(f"🎳 {bowling_team}", f"{bowl_prob}%",
                 delta="Favourites" if bowl_prob > bat_prob else "Underdogs")

    st.progress(int(bat_prob))

    st.divider()
    st.subheader("📈 Live Match Stats")

    crr = round(runs / overs, 2) if overs > 0 else 0
    rrr = round((runs_left / (balls_left / 6)), 2) if balls_left > 0 else 0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Score",     f"{runs}/{wickets}")
    m2.metric("Target",    target)
    m3.metric("Runs Left", runs_left)
    m4.metric("CRR",       crr)
    m5.metric("RRR",       rrr)

    if bat_prob > bowl_prob:
        st.success(f"✅ **{batting_team}** are favourites to win!")
    else:
        st.warning(f"🛡️ **{bowling_team}** are in control of the match!")

st.divider()
st.caption("🏏 IPL Win Probability Predictor | Built with Streamlit | Model: Random Forest Classifier")