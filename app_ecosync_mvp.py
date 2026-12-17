import sqlite3
import datetime
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# ============================================================================
# CONFIGURAZIONE INTERFACCIA WEB (STREAMLIT MVP)
# ============================================================================
st.set_page_config(
    page_title="Eco-Sync | Predictive Marine Intelligence MVP",
    page_icon="🌊",
    layout="wide"
)

# ============================================================================
# 1. ARCHITETTURA DATABASE RELAZIONALE (SQLite - Agnostica per Sito)
# ============================================================================
def inizializza_database(db_name="ecosync_mvp.db"):
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()
    cursor.executescript("""
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS stazioni_monitoraggio (
        stazione_id TEXT PRIMARY KEY,
        nome_stazione TEXT NOT NULL,
        profondita_metri REAL NOT NULL,
        tipo_substrato TEXT NOT NULL,
        modalita_operativa TEXT CHECK(modalita_operativa IN ('WILD_STOCK', 'RANCHING_PILOT'))
    );

    CREATE TABLE IF NOT EXISTS serie_storiche_sensori (
        record_id INTEGER PRIMARY KEY AUTOINCREMENT,
        stazione_id TEXT NOT NULL,
        data_rilevamento DATE NOT NULL,
        temperatura_c REAL NOT NULL,
        irradianza_par REAL NOT NULL,
        ore_mare_calmo_24h REAL NOT NULL,
        indice_idrodinamico REAL NOT NULL,
        edna_pascolo_algale REAL NOT NULL,
        edna_diatomee_trigger REAL NOT NULL,
        erna_gameti_bindina REAL NOT NULL,
        edna_coi_densita REAL NOT NULL,
        stadio_gonadico_reale TEXT CHECK(
            stadio_gonadico_reale IN (
                'STADIO_I_II_CRESCITA',
                'STADIO_III_PICCO_COMMERCIALE',
                'TRANSIZIONE_III_IV',
                'STADIO_IV_V_SPAWNING'
            )
        ),
        FOREIGN KEY (stazione_id) REFERENCES stazioni_monitoraggio(stazione_id) ON DELETE CASCADE
    );
    """)

    stazioni = [
        ("STZ-ALPHA", "Stazione Monitoraggio Alpha (Batimetria -5m)", 5.0, "Substrato Roccioso / Macroalghe", "WILD_STOCK"),
        ("STZ-BETA", "Stazione Monitoraggio Beta (Batimetria -10m)", 10.0, "Substrato Misto / Posidonia", "WILD_STOCK"),
        ("STZ-GAMMA", "Stazione Pilota Gamma (Batimetria -7m)", 7.0, "Area Sperimentale Controllata", "RANCHING_PILOT")
    ]
    cursor.executemany("INSERT OR IGNORE INTO stazioni_monitoraggio VALUES (?, ?, ?, ?, ?)", stazioni)

    cursor.execute("SELECT COUNT(*) FROM serie_storiche_sensori")
    if cursor.fetchone()[0] == 0:
        np.random.seed(42)
        base_date = datetime.date(2026, 10, 1)
        records = []

        for stz_id, _, prof, _, _ in stazioni:
            offset_termico = 0.8 if prof <= 6.0 else 0.0
            for day in range(60):
                dt = base_date + datetime.timedelta(days=day)
                temp = 15.2 + offset_termico + (day * 0.06) + np.random.normal(0, 0.2)
                par = max(40.0, 210.0 - (prof * 8.0) + np.random.normal(0, 12.0))
                calma = np.clip(18.0 + np.random.normal(0, 3.5), 4.0, 24.0)
                idro = round(1.0 - (calma / 24.0), 2)
                coi = round(np.random.uniform(0.65, 0.95), 2)

                if day < 22:
                    pascolo = round(np.random.uniform(0.45, 0.70), 2)
                    diatomee = round(np.random.uniform(0.05, 0.15), 2)
                    erna_gameti = round(np.random.uniform(0.00, 0.04), 2)
                    stadio = "STADIO_I_II_CRESCITA"
                elif 22 <= day < 42:
                    pascolo = round(np.random.uniform(0.80, 0.98), 2)
                    diatomee = round(np.random.uniform(0.10, 0.25), 2)
                    erna_gameti = round(np.random.uniform(0.00, 0.05), 2)
                    stadio = "STADIO_III_PICCO_COMMERCIALE"
                elif 42 <= day < 50:
                    pascolo = round(np.random.uniform(0.40, 0.60), 2)
                    diatomee = round(np.random.uniform(0.55, 0.80), 2)
                    erna_gameti = round(np.random.uniform(0.10, 0.25), 2)
                    stadio = "TRANSIZIONE_III_IV"
                else:
                    pascolo = round(np.random.uniform(0.05, 0.20), 2)
                    diatomee = round(np.random.uniform(0.75, 0.98), 2)
                    erna_gameti = round(np.random.uniform(0.65, 0.98), 2)
                    stadio = "STADIO_IV_V_SPAWNING"

                records.append((
                    stz_id, dt.isoformat(), round(temp, 2), round(par, 1), round(calma, 1),
                    idro, pascolo, diatomee, erna_gameti, coi, stadio
                ))

        cursor.executemany("""
            INSERT INTO serie_storiche_sensori (
                stazione_id, data_rilevamento, temperatura_c, irradianza_par, ore_mare_calmo_24h,
                indice_idrodinamico, edna_pascolo_algale, edna_diatomee_trigger, erna_gameti_bindina,
                edna_coi_densita, stadio_gonadico_reale
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, records)

    conn.commit()
    conn.close()


# ============================================================================
# 2. MOTORE PREDITTIVO MACHINE LEARNING (Bio-Fisico + Biomarcatori Acqua)
# ============================================================================
@st.cache_resource
def addestra_modello_ecosync(db_name="ecosync_mvp.db"):
    conn = sqlite3.connect(db_name)
    df = pd.read_sql_query(
        "SELECT * FROM serie_storiche_sensori ORDER BY stazione_id, data_rilevamento ASC",
        conn
    )
    conn.close()

    df["gradi_giorno_netti"] = np.maximum(0.0, df["temperatura_c"] - 9.0) * (1.0 - 0.4 * df["indice_idrodinamico"])
    df["gradi_giorno_cumulati"] = df.groupby("stazione_id")["gradi_giorno_netti"].cumsum()

    df["ratio_pascolo_norm"] = df["edna_pascolo_algale"] / df["edna_coi_densita"]
    df["ratio_gameti_norm"] = df["erna_gameti_bindina"] / df["edna_coi_densita"]

    features = [
        "gradi_giorno_cumulati",
        "irradianza_par",
        "ore_mare_calmo_24h",
        "ratio_pascolo_norm",
        "edna_diatomee_trigger",
        "ratio_gameti_norm"
    ]

    X = df[features]
    y = df["stadio_gonadico_reale"]

    modello = RandomForestClassifier(n_estimators=150, random_state=42)
    modello.fit(X, y)
    return modello, features, df


# ============================================================================
# 3. DASHBOARD OPERATIVA INTERATTIVA (DEMO PER INVESTITORI / PARTNER)
# ============================================================================
inizializza_database()
modello, feature_cols, storico_df = addestra_modello_ecosync()

st.title("🌊 Eco-Sync — Predictive Marine Intelligence (MVP)")
st.markdown(
    "**Sistema predittivo multi-fattore (Fisica Oceanografica + Biomarcatori Molecolari Non Invasivi + Machine Learning)** "
    "per l'identificazione della finestra di picco organolettico (**Stadio III**) e la gestione sostenibile degli stock di *Paracentrotus lividus*."
)

st.divider()

col_input, col_output = st.columns([1.1, 1.4], gap="large")

with col_input:
    st.subheader("1. Parametri Rilevati sul Campo (Simulatore Sito)")
    st.caption("Modifica i parametri fisici e molecolari dello strato limite bentonico per testare la risposta del modello.")

    stazione_sel = st.selectbox(
        "Seleziona Stazione di Monitoraggio",
        ["Stazione Alpha (-5m)", "Stazione Beta (-10m)", "Stazione Pilota Gamma (-7m)"]
    )

    st.markdown("**A. Bilancio Energetico & Idrodinamica**")
    gg_cumulati = st.slider("Gradi-Giorno Cumulati (unità termiche nette)", 50, 500, 260, step=10)
    par_luce = st.slider("Irradianza PAR al fondale (µmol/m²/s)", 30, 250, 155, step=5)
    ore_calma = st.slider("Ore di mare calmo / pascolo attivo (ultime 24h)", 0, 24, 20, step=1)

    st.markdown("**B. Pannello Molecolare Rapido sull'Acqua (4 Target)**")
    pascolo_val = st.slider("1. DNA Macroalghe Dieta & Microbioma Fecale (Pascolo Attivo)", 0.0, 1.0, 0.88, step=0.02)
    diatomee_val = st.slider("2. DNA Diatomee Trigger (Fioritura Bentonico-Planctonica)", 0.0, 1.0, 0.16, step=0.02)
    erna_gameti_val = st.slider("3. eRNA Gameti Pionieri (Bindina / MYP)", 0.0, 1.0, 0.02, step=0.02)
    coi_val = st.slider("4. eDNA COI Specie-Specifico (Normalizzatore Densità Banco)", 0.2, 1.0, 0.85, step=0.05)

with col_output:
    st.subheader("2. Output Predittivo & Semaforo Operativo")

    input_df = pd.DataFrame([{
        "gradi_giorno_cumulati": gg_cumulati,
        "irradianza_par": par_luce,
        "ore_mare_calmo_24h": ore_calma,
        "ratio_pascolo_norm": pascolo_val / coi_val,
        "edna_diatomee_trigger": diatomee_val,
        "ratio_gameti_norm": erna_gameti_val / coi_val
    }])

    probabilita = modello.predict_proba(input_df)[0]
    classi = list(modello.classes_)
    prob_dict = dict(zip(classi, probabilita))

    p_stadio_3 = prob_dict.get("STADIO_III_PICCO_COMMERCIALE", 0.0)
    p_transizione = prob_dict.get("TRANSIZIONE_III_IV", 0.0)
    p_spawning = prob_dict.get("STADIO_IV_V_SPAWNING", 0.0)
    p_crescita = prob_dict.get("STADIO_I_II_CRESCITA", 0.0)

    if p_stadio_3 >= 0.60 and erna_gameti_val < 0.15:
        st.success("### 🟢 SEMAFORO VERDE — FINESTRA OTTIMALE APERTA (STADIO III)")
        st.write(
            f"**Probabilità Picco Organolettico: {p_stadio_3*100:.1f}%** — "
            "Accumulo energetico a soglia, pascolo algale attivo e assenza di rilascio gametico. "
            "Condizione ottimale per raccolta commerciale ad alta resa o selezione riproduttori."
        )
    elif (p_transizione >= 0.35 or diatomee_val >= 0.50) and erna_gameti_val < 0.35:
        st.warning("### 🟡 SEMAFORO GIALLO — TRANSIZIONE III → IV (CHIUSURA FINESTRA IMMINENTE)")
        st.write(
            f"**Allerta Pre-Spawning ({(p_transizione + p_spawning)*100:.1f}%)** — "
            "Calo dell'attività di pascolo e salita delle diatomee trigger. "
            "Ultima finestra operativa utile prima della fluidificazione delle gonadi."
        )
    elif p_spawning >= 0.40 or erna_gameti_val >= 0.35:
        st.error("### 🔴 SEMAFORO ROSSO — SPAWNING IN CORSO / STADIO IV–V (STOP PRELIEVO)")
        st.write(
            f"**Rilascio Gametico Rilevato ({p_spawning*100:.1f}%)** — "
            "Presenza di eRNA gametico (Bindina/MYP) nello strato limite. "
            "Divieto di raccolta: bassa resa commerciale e tutela della riproduzione naturale."
        )
    else:
        st.info("### 🔵 FASE DI ACCUMULO ENERGETICO — STADIO I–II (ATTENDERE)")
        st.write(
            f"**Fase di Crescita ({p_crescita*100:.1f}%)** — "
            "Gradi-giorno o riserve trofiche non ancora a soglia commerciale. Continuare il monitoraggio passivo."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stadio I–II (Crescita)", f"{p_crescita*100:.1f}%")
    m2.metric("Stadio III (Picco Top)", f"{p_stadio_3*100:.1f}%")
    m3.metric("Transizione III → IV", f"{p_transizione*100:.1f}%")
    m4.metric("Stadio IV–V (Spawning)", f"{p_spawning*100:.1f}%")

    st.markdown("#### Peso delle Variabili nel Modello (Feature Importance)")
    importances = pd.DataFrame({
        "Variabile": [
            "Gradi-Giorno Cumulati",
            "Irradianza PAR",
            "Ore Mare Calmo (Pascolo)",
            "Pascolo Algale (Norm. COI)",
            "Diatomee Trigger",
            "eRNA Gameti (Norm. COI)"
        ],
        "Peso (%)": np.round(modello.feature_importances_ * 100, 1)
    }).sort_values(by="Peso (%)", ascending=True)

    st.bar_chart(importances.set_index("Variabile"))

st.divider()
with st.expander("Visualizza Struttura Database & Serie Storica di Calibrazione (SQLite)"):
    st.dataframe(storico_df.head(20), use_container_width=True)
