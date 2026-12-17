import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Eco-Sync | Predictive Marine Intelligence MVP",
    page_icon="🌊",
    layout="wide"
)

@st.cache_resource
def inizializza_motore_proprietario():
    np.random.seed(42)
    X_rows = []
    y_rows = []

    for _ in range(180):
        fase = np.random.choice(
            ["ACCUMULO", "PICCO_STADIO_III", "CHIUSURA_FINESTRA", "SPAWNING_STOP"],
            p=[0.25, 0.35, 0.20, 0.20]
        )
        if fase == "ACCUMULO":
            bio_phys = np.random.uniform(0.15, 0.48)
            trophic = np.random.uniform(0.30, 0.65)
            mol_readiness = np.random.uniform(0.10, 0.40)
            mol_alert = np.random.uniform(0.00, 0.12)
        elif fase == "PICCO_STADIO_III":
            bio_phys = np.random.uniform(0.65, 0.95)
            trophic = np.random.uniform(0.75, 0.98)
            mol_readiness = np.random.uniform(0.75, 0.98)
            mol_alert = np.random.uniform(0.00, 0.14)
        elif fase == "CHIUSURA_FINESTRA":
            bio_phys = np.random.uniform(0.75, 0.98)
            trophic = np.random.uniform(0.35, 0.60)
            mol_readiness = np.random.uniform(0.45, 0.70)
            mol_alert = np.random.uniform(0.25, 0.55)
        else:
            bio_phys = np.random.uniform(0.80, 1.00)
            trophic = np.random.uniform(0.05, 0.25)
            mol_readiness = np.random.uniform(0.10, 0.35)
            mol_alert = np.random.uniform(0.65, 0.98)

        X_rows.append([bio_phys, trophic, mol_readiness, mol_alert])
        y_rows.append(fase)

    features = ["bio_phys", "trophic", "mol_readiness", "mol_alert"]
    X_df = pd.DataFrame(X_rows, columns=features)
    modello = RandomForestClassifier(n_estimators=150, random_state=42)
    modello.fit(X_df, y_rows)
    return modello, features

modello, features = inizializza_motore_proprietario()

st.title("🌊 Eco-Sync — Predictive Marine Intelligence (MVP Demo)")
st.markdown(
    "**Piattaforma predittiva proprietaria** per la gestione sostenibile degli stock mediterranei di *Paracentrotus lividus* "
    "e l'ottimizzazione della finestra di picco organolettico (**Stadio III**)."
)

st.divider()

col_left, col_right = st.columns([1.05, 1.45], gap="large")

with col_left:
    st.subheader("1. Simulazione Input di Campo")
    st.caption("Indicatori sintetici proprietari (dati aggregati da sensoristica oceanografica e screening molecolare non invasivo).")

    stazione = st.selectbox(
        "Unita operativa / Stazione di monitoraggio",
        ["Stazione Alpha (Batimetria -5m)", "Stazione Beta (Batimetria -10m)", "Stazione Pilota Gamma (Batimetria -7m)"]
    )

    bio_phys_idx = st.slider("Eco-Sync Bio-Physical Energy Index™", 0.0, 1.0, 0.82, step=0.02)
    trophic_idx = st.slider("Benthic Trophic Activity Index™", 0.0, 1.0, 0.88, step=0.02)
    mol_readiness_idx = st.slider("Molecular Readiness Signal™ (Stadio III)", 0.0, 1.0, 0.86, step=0.02)
    mol_alert_idx = st.slider("Pre-Spawning Transition Alert™", 0.0, 1.0, 0.05, step=0.02)

with col_right:
    st.subheader("2. Semaforo Operativo & Previsione Commerciale")

    input_df = pd.DataFrame([[bio_phys_idx, trophic_idx, mol_readiness_idx, mol_alert_idx]], columns=features)
    probs = modello.predict_proba(input_df)[0]
    prob_map = dict(zip(modello.classes_, probs))

    p_picco = prob_map.get("PICCO_STADIO_III", 0.0)
    p_chiusura = prob_map.get("CHIUSURA_FINESTRA", 0.0)
    p_stop = prob_map.get("SPAWNING_STOP", 0.0)
    p_accumulo = prob_map.get("ACCUMULO", 0.0)

    if p_picco >= 0.55 and mol_alert_idx < 0.20:
        st.success("### 🟢 SEMAFORO VERDE — FINESTRA OTTIMALE APERTA (STADIO III)")
        st.write(
            f"**Probabilita Picco Organolettico: {p_picco*100:.1f}%** — "
            "Condizioni ottimali per raccolta commerciale ad alta resa gonadica o selezione riproduttori."
        )
    elif (p_chiusura >= 0.35 or (0.20 <= mol_alert_idx < 0.55)) and p_stop < 0.45:
        st.warning("### 🟡 SEMAFORO GIALLO — CHIUSURA FINESTRA IMMINENTE (TRANSIZIONE III → IV)")
        st.write(
            f"**Indice di Transizione: {(p_chiusura + p_stop)*100:.1f}%** — "
            "Ultimi giorni operativi utili prima dell'avvio della fase gametica fluida."
        )
    elif p_stop >= 0.45 or mol_alert_idx >= 0.55:
        st.error("### 🔴 SEMAFORO ROSSO — STOP PRELIEVO (STADIO IV–V / SPAWNING)")
        st.write(
            f"**Allerta Rilascio Gametico: {p_stop*100:.1f}%** — "
            "Divieto di raccolta per tutela dello stock naturale e bassa resa commerciale."
        )
    else:
        st.info("### 🔵 FASE DI ACCUMULO ENERGETICO — ATTENDERE (STADIO I–II)")
        st.write(
            f"**Indice di Accrescimento: {p_accumulo*100:.1f}%** — "
            "Soglia organolettica non ancora raggiunta. Monitoraggio passivo attivo."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accumulo (Stadio I-II)", f"{p_accumulo*100:.1f}%")
    m2.metric("Picco Top (Stadio III)", f"{p_picco*100:.1f}%")
    m3.metric("Chiusura Finestra", f"{p_chiusura*100:.1f}%")
    m4.metric("Stop Spawning (IV-V)", f"{p_stop*100:.1f}%")

st.divider()
st.caption(
    "Eco-Sync Proprietary Architecture (MVP Demo v1.0) — I parametri bio-fisici grezzi, i target molecolari specifici "
    "e i pesi algoritmici sono protetti da segreto industriale e condivisi esclusivamente sotto NDA."
)
