from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "risk_mlp.joblib"
MIN_LEAD_DAYS = 2.0

st.set_page_config(page_title="Yörünge Risk Analizi", page_icon="🛰️", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stToolbar"],
    [data-testid="stAppDeployButton"],
    [data-testid="stStatusWidget"],
    [data-testid="stDecoration"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def risk_band(log_risk: float) -> tuple[str, str]:
    if log_risk >= -6:
        return "Yüksek", "🔴"
    if log_risk >= -10:
        return "Orta", "🟠"
    return "Düşük", "🟢"


st.title("🛰️ Uydu Yakın Geçiş Risk Analizi")

bundle = load_model()
if bundle is None:
    st.error("Model dosyası bulunamadı.")
    st.stop()

model = bundle["model"]
features = bundle["features"]
metadata = bundle["metadata"]

with st.sidebar:
    st.header("Model bilgisi")
    st.write("**Ağ:** 64 ve 32 nöronlu iki gizli katman (ReLU)")
    st.write("**Çıktı:** Son CDM'deki log₁₀ risk tahmini")
    st.write("**Erken tahmin:** TCA'dan en az 2 gün önceki son CDM")
    st.write(f"**Eğitim olayı:** {metadata['events_total']:,}")
    st.write(f"**Test MAE:** {metadata['mae_log10']:.3f} log₁₀")
    st.divider()
    st.caption("Eğitsel araştırma aracıdır; operasyonel çarpışma önleme kararı için kullanılmamalıdır.")

st.markdown(
    "Bu uygulama, yüklediğiniz CDM tablosundaki **TCA'ya en az 2 gün kalan son kayıtları** "
    "kullanıp her olay için olayın son CDM'sindeki risk değerini tahmin eder. "
    "Model doğrudan çarpışma olup olmayacağını veya manevra gerekip gerekmediğini söylemez."
)

uploaded = st.file_uploader("CDM kayıtlarını içeren CSV dosyasını yükleyin", type=["csv"])
st.caption("Dosya ESA Kelvins veri biçiminde olmalı; zorunlu sütunlar: event_id, time_to_tca. Tek olay için event_id sütunu isteğe bağlıdır.")

if uploaded is not None:
    try:
        frame = pd.read_csv(uploaded, low_memory=False)
        if "time_to_tca" not in frame.columns:
            st.error("CSV içinde `time_to_tca` sütunu bulunamadı.")
            st.stop()
        frame["time_to_tca"] = pd.to_numeric(frame["time_to_tca"], errors="coerce")
        if "event_id" not in frame.columns:
            frame["event_id"] = "Yüklenen olay"
        eligible = frame.loc[frame["time_to_tca"] >= MIN_LEAD_DAYS].copy()
        if eligible.empty:
            st.warning("TCA'ya en az 2 gün kalan bir CDM bulunamadı. Bu modelin tahmin aralığı dışında.")
            st.stop()

        selected = (
            eligible.sort_values(["event_id", "time_to_tca"], ascending=[True, True])
            .groupby("event_id", sort=False)
            .head(1)
            .reset_index()
        )
        X = selected.reindex(columns=features)
        for column in X.columns:
            X[column] = pd.to_numeric(X[column], errors="coerce")
        predictions = np.clip(
            model.predict(X), metadata["risk_min_log10"], metadata["risk_max_log10"]
        )

        results = pd.DataFrame(
            {
                "Olay": selected["event_id"].astype(str),
                "Tahmin anında TCA'ya kalan gün": selected["time_to_tca"].round(2),
                "Tahmini log₁₀ risk": np.round(predictions, 3),
                "Tahmini risk düzeyi": [risk_band(float(p))[0] for p in predictions],
            }
        )
        st.subheader("Tahmin sonuçları")
        st.dataframe(results, use_container_width=True, hide_index=True)

        if len(results) == 1:
            chosen = results.iloc[0]["Olay"]
            st.caption("Tek olay yüklendi; ayrıntısı aşağıda gösteriliyor.")
        else:
            chosen = st.selectbox("Ayrıntısını görmek için olay seçin", results["Olay"].tolist())
        row = results.loc[results["Olay"] == chosen].iloc[0]
        log_value = float(row["Tahmini log₁₀ risk"])
        band, icon = risk_band(log_value)
        left, middle, right = st.columns(3)
        left.metric("Risk sınıfı", f"{icon} {band}")
        middle.metric("Tahmini log₁₀ risk", f"{log_value:.3f}")
        probability = 10.0 ** min(0.0, log_value)
        right.metric("10 tabanında risk skor karşılığı", f"{probability:.2e}")
        st.download_button(
            "Sonuçları CSV indir",
            results.to_csv(index=False).encode("utf-8-sig"),
            file_name="risk_tahminleri.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Dosya okunamadı veya tahmin üretilemedi: {exc}")

with st.expander("Modelin değerlendirmesi ve sınırları"):
    st.write(
        f"Model, olay bazında ayrılmış test kümesinde MAE={metadata['mae_log10']:.3f} ve "
        f"RMSE={metadata['rmse_log10']:.3f} log₁₀ biriminde elde etti. "
        "Bu, test olaylarındaki tahmin hatasını gösterir; gerçek çarpışma oranını veya "
        "operasyonel güvenilirliği kanıtlamaz."
    )
    st.write(
        f"Yüksek gösterge sınıfı (log₁₀ risk ≥ -6) için precision="
        f"{metadata['high_indicator_precision']:.3f}, recall="
        f"{metadata['high_indicator_recall']:.3f}, F1="
        f"{metadata['high_indicator_f1']:.3f}; test kümesinde "
        f"{metadata['test_high_indicator_events']} gerçek yüksek gösterge olayı vardır."
    )
    st.write(
        f"Daha seyrek olan 10⁻⁴ ve üstü risk değerleri eğitim verisinde yalnızca "
        f"{metadata['events_risk_ge_1e_minus_4']} olayda bulundu; bu düzey için model "
        "güvenilir bir sınıflandırıcı olarak değerlendirilmemelidir."
    )
    st.write(
        "Eğitim etiketleri ESA CDM'lerinde hesaplanan risk değerleridir; gerçekleşmiş çarpışma "
        "etiketleri değildir. Veriler 2015–2019 dönemine aittir ve risk tahminleri yeni gözlemlerle "
        "değişebilir. Güncel bir CDM kaydı kullanılmalıdır."
    )
