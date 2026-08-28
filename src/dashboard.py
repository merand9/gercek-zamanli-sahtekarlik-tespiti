"""
Streamlit gosterge paneli.

streaming_pipeline.py'nin uretti sonuclari (stream_output/) canli olarak
okuyup gosterir:
    - toplam islenen islem sayisi
    - fraud olarak isaretlenen islem sayisi ve orani
    - ortalama tahmin gecikmesi (ms)
    - batch bazinda fraud tespitlerinin akis icindeki davranisi
    - son islemler tablosu (risk skoru, tahmin, gercek etiket)
    - risk skoru dagilimi

Kullanim (proje kok dizininden, simulator.py ve streaming_pipeline.py
calisirken AYRI bir terminalde):
    streamlit run src/dashboard.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

PROJE_KOKU = Path(__file__).resolve().parents[1]
CIKTI_KLASORU = PROJE_KOKU / "stream_output"
METRIK_YOLU = CIKTI_KLASORU / "metrikler.json"

st.set_page_config(page_title="Gercek Zamanli Sahtekarlik Tespiti", layout="wide")
st.title("Gercek Zamanli Sahtekarlik Tespiti — Canli Panel")
st.caption("Veri kaynagi: PySpark Structured Streaming ciktisi (stream_output/)")


def metrikleri_oku() -> dict | None:
    if METRIK_YOLU.exists():
        try:
            return json.loads(METRIK_YOLU.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def son_islemleri_oku(n: int = 300) -> pd.DataFrame:
    dosyalar = sorted(CIKTI_KLASORU.glob("sonuclar_*.json"))
    if not dosyalar:
        return pd.DataFrame()
    kayitlar = []
    for dosya in dosyalar[-60:]:
        for satir in dosya.read_text(encoding="utf-8").splitlines():
            if satir.strip():
                kayitlar.append(json.loads(satir))
    if not kayitlar:
        return pd.DataFrame()
    return pd.DataFrame(kayitlar).tail(n)


def ciz() -> None:
    metrik = metrikleri_oku()
    df = son_islemleri_oku()

    if metrik is None:
        st.info(
            "Henuz veri yok. Once `python src/simulator.py`, sonra ayri bir "
            "terminalde `python src/streaming_pipeline.py` calistirdigindan emin ol."
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    toplam_islem = metrik.get("toplam_islem", 0)
    toplam_fraud = metrik.get("toplam_fraud_tahmini", 0)
    c1.metric("Toplam islenen islem", f"{toplam_islem:,}")
    c2.metric("Fraud olarak isaretlenen", f"{toplam_fraud:,}")
    c3.metric("Ortalama tahmin gecikmesi", f"{metrik.get('ortalama_tahmin_gecikmesi_ms', 0):.0f} ms")
    oran = (toplam_fraud / toplam_islem * 100) if toplam_islem else 0
    c4.metric("Fraud tespit orani", f"%{oran:.3f}")

    hatali_batch = metrik.get("hatali_batch_sayisi", 0)
    if hatali_batch:
        st.warning(
            f"{hatali_batch} batch islenirken hata olustu ve atlandi. Detaylar icin "
            "logs/streaming_pipeline.log dosyasina bak."
        )

    st.subheader("Batch bazli izlenebilirlik (giris -> on isleme -> tahmin -> esik)")
    batch_df = pd.DataFrame(metrik.get("son_batchler", []))
    if not batch_df.empty:
        col1, col2 = st.columns(2)
        col1.line_chart(batch_df.set_index("batch_id")[["fraud_tahmini", "gercek_fraud"]])
        col2.line_chart(batch_df.set_index("batch_id")[["ortalama_gecikme_ms"]])
        st.dataframe(batch_df, use_container_width=True, hide_index=True)
    else:
        st.write("Henuz batch calismadi.")

    st.subheader("Son islemler")
    if not df.empty:
        goster_sutunlari = [
            c
            for c in [
                "gonderim_zamani",
                "islem_turu",
                "islem_tutari",
                "risk_skoru",
                "fraud_tahmini",
                "sahtekarlik_mi",
                "tahmin_gecikmesi_ms",
            ]
            if c in df.columns
        ]
        df_goster = df[goster_sutunlari].sort_values("gonderim_zamani", ascending=False)

        def satir_renklendir(satir: pd.Series):
            return ["background-color:#ffe1e1" if satir.get("fraud_tahmini") == 1 else "" for _ in satir]

        st.dataframe(
            df_goster.style.apply(satir_renklendir, axis=1),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.write("Henuz islem yok.")

    st.subheader("Risk skoru dagilimi (son islemler)")
    if not df.empty and "risk_skoru" in df.columns:
        binler = pd.cut(df["risk_skoru"], bins=10, include_lowest=True)
        dagilim = binler.value_counts().sort_index()
        dagilim.index = [f"{aralik.left:.2f}-{aralik.right:.2f}" for aralik in dagilim.index]
        st.bar_chart(dagilim)
    else:
        st.write("Henuz risk skoru verisi yok.")


with st.sidebar:
    st.header("Ayarlar")
    canli_izleme = st.checkbox("Canli izleme (otomatik yenile)", value=True)
    yenileme_saniye = st.slider("Yenileme araligi (sn)", 1, 10, 2)
    st.divider()
    st.caption("Model: HistGradientBoosting")
    st.caption("Karar esigi: 0.9935")

ciz()

if canli_izleme:
    time.sleep(yenileme_saniye)
    st.rerun()
else:
    st.button("Yenile")
