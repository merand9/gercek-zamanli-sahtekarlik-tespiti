"""
PySpark Structured Streaming ile ucdan uca fraud tespit hatti.

Akis:
    1) GIRIS     : stream_input/ klasorune dusen yeni CSV dosyalarini okur
                   (Spark'in "file source"u; her yeni dosya bir mikro-batch'i
                   tetikler).
    2) ON ISLEME : features.ozellik_uret ile TAM OLARAK egitimdeki ile ayni
                   donusumler uygulanir (bkz. src/features.py).
    3) TAHMIN    : kaydedilmis HistGradientBoosting modeli ile risk skoru
                   uretilir (models/fraud_tespit_modeli.joblib).
    4) ESIK      : karar esigi (modelin kendi dosyasindan okunur) uygulanarak
                   fraud_tahmini (0/1) belirlenir.
    5) CIKTI     : sonuc + gecikme bilgisi stream_output/ klasorune JSON
                   satirlari olarak yazilir; Streamlit paneli buradan okur.

Her adim konsola loglanir ve stream_output/metrikler.json dosyasina
biriktirilir; boylece akisin her asamasi izlenebilir durumdadir.

Kullanim (proje kok dizininden, simulator.py AYRI bir terminalde calisirken):
    python src/streaming_pipeline.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FraudModeli  # noqa: E402

PROJE_KOKU = Path(__file__).resolve().parents[1]
GIRIS_KLASORU = PROJE_KOKU / "stream_input"
CIKTI_KLASORU = PROJE_KOKU / "stream_output"
CHECKPOINT_KLASORU = PROJE_KOKU / "stream_checkpoint"
MODEL_YOLU = PROJE_KOKU / "models" / "fraud_tespit_modeli.joblib"
BILGI_YOLU = PROJE_KOKU / "models" / "fraud_tespit_modeli_bilgileri.json"
METRIK_YOLU = CIKTI_KLASORU / "metrikler.json"

GIRIS_SEMASI = StructType(
    [
        StructField("zaman_adimi", IntegerType(), True),
        StructField("islem_turu", StringType(), True),
        StructField("islem_tutari", DoubleType(), True),
        StructField("gonderen_onceki_bakiye", DoubleType(), True),
        StructField("alici_onceki_bakiye", DoubleType(), True),
        StructField("sahtekarlik_mi", IntegerType(), True),
        StructField("gonderim_zamani", StringType(), True),
        StructField("gonderim_epoch_ms", LongType(), True),
    ]
)

TOPLAM_ISLEM = 0
TOPLAM_FRAUD_TAHMINI = 0
TOPLAM_GERCEK_FRAUD = 0
GECIKME_TOPLAM_MS = 0.0
BATCH_GECMISI: list[dict] = []


def _model_yukle() -> FraudModeli:
    print(f"[pipeline] Model yukleniyor: {MODEL_YOLU}")
    model = FraudModeli(MODEL_YOLU, BILGI_YOLU)
    print(f"[pipeline] Model: {model.model_adi} | karar esigi: {model.karar_esigi:.6f}")
    return model


def _metrikleri_yaz() -> None:
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
    ortalama_gecikme = GECIKME_TOPLAM_MS / TOPLAM_ISLEM if TOPLAM_ISLEM else 0.0
    METRIK_YOLU.write_text(
        json.dumps(
            {
                "toplam_islem": TOPLAM_ISLEM,
                "toplam_fraud_tahmini": TOPLAM_FRAUD_TAHMINI,
                "toplam_gercek_fraud": TOPLAM_GERCEK_FRAUD,
                "ortalama_tahmin_gecikmesi_ms": round(ortalama_gecikme, 2),
                "son_batchler": BATCH_GECMISI[-50:],
                "guncelleme_zamani": time.time(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def batch_isle(model: FraudModeli):
    def _isle(batch_df: DataFrame, batch_id: int) -> None:
        global TOPLAM_ISLEM, TOPLAM_FRAUD_TAHMINI, TOPLAM_GERCEK_FRAUD, GECIKME_TOPLAM_MS

        adim_baslangic = time.perf_counter()
        satir_sayisi = batch_df.count()
        if satir_sayisi == 0:
            return

        print(f"\n[pipeline] === Batch #{batch_id} | {satir_sayisi} islem alindi (GIRIS) ===")

        t0 = time.perf_counter()
        pdf = batch_df.toPandas()
        sonuc = model.tahmin_uret(pdf)
        tahmin_suresi_ms = (time.perf_counter() - t0) * 1000
        print(f"[pipeline] ON ISLEME + TAHMIN tamamlandi: {tahmin_suresi_ms:.1f} ms")

        fraud_sayisi = int(sonuc["fraud_tahmini"].sum())
        gercek_fraud_sayisi = int(sonuc["sahtekarlik_mi"].sum()) if "sahtekarlik_mi" in sonuc else 0
        print(f"[pipeline] ESIK uygulandi ({model.karar_esigi:.4f}): {fraud_sayisi} islem fraud olarak isaretlendi (gercek: {gercek_fraud_sayisi})")

        simdi_ms = time.time() * 1000
        sonuc["tahmin_gecikmesi_ms"] = simdi_ms - sonuc["gonderim_epoch_ms"]
        ortalama_batch_gecikme = float(sonuc["tahmin_gecikmesi_ms"].mean())

        CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
        cikti_dosyasi = CIKTI_KLASORU / f"sonuclar_{batch_id:06d}.json"
        sonuc.to_json(cikti_dosyasi, orient="records", lines=True, force_ascii=False)
        print(f"[pipeline] CIKTI dashboard'a yazildi: {cikti_dosyasi.name}")

        TOPLAM_ISLEM += satir_sayisi
        TOPLAM_FRAUD_TAHMINI += fraud_sayisi
        TOPLAM_GERCEK_FRAUD += gercek_fraud_sayisi
        GECIKME_TOPLAM_MS += float(sonuc["tahmin_gecikmesi_ms"].sum())

        toplam_batch_suresi_ms = (time.perf_counter() - adim_baslangic) * 1000
        BATCH_GECMISI.append(
            {
                "batch_id": batch_id,
                "islem_sayisi": satir_sayisi,
                "fraud_tahmini": fraud_sayisi,
                "gercek_fraud": gercek_fraud_sayisi,
                "ortalama_gecikme_ms": round(ortalama_batch_gecikme, 2),
                "batch_suresi_ms": round(toplam_batch_suresi_ms, 2),
            }
        )
        _metrikleri_yaz()
        print(f"[pipeline] Batch #{batch_id} tamamlandi ({toplam_batch_suresi_ms:.1f} ms) | toplam islenen: {TOPLAM_ISLEM}")

    return _isle


def ana() -> None:
    GIRIS_KLASORU.mkdir(parents=True, exist_ok=True)
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder.appName("SahtekarlikTespitiStreaming")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    model = _model_yukle()

    akis = (
        spark.readStream.format("csv")
        .schema(GIRIS_SEMASI)
        .option("header", "true")
        .option("maxFilesPerTrigger", 1)
        .load(str(GIRIS_KLASORU))
    )

    print(f"[pipeline] Dinlenen klasor: {GIRIS_KLASORU}")
    print(f"[pipeline] Sonuclarin yazilacagi klasor: {CIKTI_KLASORU}")
    print("[pipeline] Akis basliyor... (durdurmak icin Ctrl+C)")

    sorgu = (
        akis.writeStream.foreachBatch(batch_isle(model))
        .option("checkpointLocation", str(CHECKPOINT_KLASORU))
        .trigger(processingTime="2 seconds")
        .start()
    )

    try:
        sorgu.awaitTermination()
    except KeyboardInterrupt:
        print("\n[pipeline] Durduruluyor...")
        sorgu.stop()
        spark.stop()


if __name__ == "__main__":
    ana()
