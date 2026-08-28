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
    4) ESIK      : karar esigi (0.9935 - modelin kendi dosyasindan okunur)
                   uygulanarak fraud_tahmini (0/1) belirlenir.
    5) CIKTI     : sonuc + gecikme bilgisi stream_output/ klasorune JSON
                   satirlari olarak yazilir; Streamlit paneli buradan okur.

Her adim hem konsola hem de logs/streaming_pipeline.log dosyasina loglanir
ve stream_output/metrikler.json dosyasina biriktirilir; boylece akisin her
asamasi izlenebilir ve denetlenebilir durumdadir. Pipeline yeniden
baslatildiginda (Ctrl+C sonrasi tekrar calistirilirsa) mevcut
metrikler.json'dan devam eder; sayaclar sifirlanmaz. Bir batch'te beklenmedik
bir hata olursa (orn. bozuk bir satir), pipeline COKMEZ; hatayi loglayip bir
sonraki batch'e devam eder.

Kullanim (proje kok dizininden, simulator.py AYRI bir terminalde calisirken):
    python src/streaming_pipeline.py
"""
from __future__ import annotations

import json
import logging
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
LOG_KLASORU = PROJE_KOKU / "logs"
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


def _logger_kur() -> logging.Logger:
    """Hem konsola hem de logs/streaming_pipeline.log dosyasina yazan logger kurar."""
    LOG_KLASORU.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("pipeline")
    log.setLevel(logging.INFO)
    log.propagate = False
    if not log.handlers:
        bicim = logging.Formatter("%(asctime)s [pipeline] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

        dosya_handler = logging.FileHandler(LOG_KLASORU / "streaming_pipeline.log", encoding="utf-8")
        dosya_handler.setFormatter(bicim)
        log.addHandler(dosya_handler)

        konsol_handler = logging.StreamHandler(sys.stdout)
        konsol_handler.setFormatter(logging.Formatter("[pipeline] %(message)s"))
        log.addHandler(konsol_handler)
    return log


LOG = _logger_kur()

# Batch'ler arasi biriken metrikler (driver surecinde tutulan basit durum).
# ana() basinda mevcut metrikler.json varsa buradan geri yuklenir; boylece
# pipeline yeniden baslatildiginda sayaclar sifirlanmaz.
TOPLAM_ISLEM = 0
TOPLAM_FRAUD_TAHMINI = 0
TOPLAM_GERCEK_FRAUD = 0
GECIKME_TOPLAM_MS = 0.0
BATCH_GECMISI: list[dict] = []
HATALI_BATCH_SAYISI = 0


def _model_yukle() -> FraudModeli:
    LOG.info(f"Model yukleniyor: {MODEL_YOLU}")
    model = FraudModeli(MODEL_YOLU, BILGI_YOLU)
    LOG.info(f"Model: {model.model_adi} | karar esigi: {model.karar_esigi:.6f}")
    return model


def _metrikleri_yukle() -> None:
    """Onceki bir calistirmadan kalan metrikler.json varsa sayaclari oradan devam ettirir."""
    global TOPLAM_ISLEM, TOPLAM_FRAUD_TAHMINI, TOPLAM_GERCEK_FRAUD, GECIKME_TOPLAM_MS, BATCH_GECMISI

    if not METRIK_YOLU.exists():
        return
    try:
        onceki = json.loads(METRIK_YOLU.read_text(encoding="utf-8"))
        TOPLAM_ISLEM = int(onceki.get("toplam_islem", 0))
        TOPLAM_FRAUD_TAHMINI = int(onceki.get("toplam_fraud_tahmini", 0))
        TOPLAM_GERCEK_FRAUD = int(onceki.get("toplam_gercek_fraud", 0))
        ortalama = float(onceki.get("ortalama_tahmin_gecikmesi_ms", 0.0))
        GECIKME_TOPLAM_MS = ortalama * TOPLAM_ISLEM
        BATCH_GECMISI = list(onceki.get("son_batchler", []))
        LOG.info(
            f"Onceki calistirmadan metrikler geri yuklendi: {TOPLAM_ISLEM} islem, "
            f"{TOPLAM_FRAUD_TAHMINI} fraud tahmini (sayaclar sifirlanmadi)."
        )
    except (json.JSONDecodeError, OSError, ValueError) as hata:
        LOG.warning(f"Onceki metrikler.json okunamadi, sifirdan baslaniyor: {hata}")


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
                "hatali_batch_sayisi": HATALI_BATCH_SAYISI,
                "son_batchler": BATCH_GECMISI[-50:],
                "guncelleme_zamani": time.time(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def batch_isle(model: FraudModeli):
    """foreachBatch icin kapanis (closure): her mikro-batch icin cagrilir."""

    def _isle(batch_df: DataFrame, batch_id: int) -> None:
        global TOPLAM_ISLEM, TOPLAM_FRAUD_TAHMINI, TOPLAM_GERCEK_FRAUD, GECIKME_TOPLAM_MS, HATALI_BATCH_SAYISI

        adim_baslangic = time.perf_counter()
        try:
            satir_sayisi = batch_df.count()
            if satir_sayisi == 0:
                return

            LOG.info(f"=== Batch #{batch_id} | {satir_sayisi} islem alindi (GIRIS) ===")

            # --- ON ISLEME + TAHMIN (ayni pandas fonksiyonu ile, tutarlilik icin) ---
            t0 = time.perf_counter()
            pdf = batch_df.toPandas()
            sonuc = model.tahmin_uret(pdf)
            tahmin_suresi_ms = (time.perf_counter() - t0) * 1000
            LOG.info(f"ON ISLEME + TAHMIN tamamlandi: {tahmin_suresi_ms:.1f} ms")

            # --- ESIK ---
            fraud_sayisi = int(sonuc["fraud_tahmini"].sum())
            gercek_fraud_sayisi = int(sonuc["sahtekarlik_mi"].sum()) if "sahtekarlik_mi" in sonuc else 0
            LOG.info(
                f"ESIK uygulandi ({model.karar_esigi:.4f}): {fraud_sayisi} islem fraud olarak "
                f"isaretlendi (gercek: {gercek_fraud_sayisi})"
            )

            # --- GECIKME OLCUMU (islemin uretildigi an -> tahminin bittigi an) ---
            simdi_ms = time.time() * 1000
            sonuc["tahmin_gecikmesi_ms"] = simdi_ms - sonuc["gonderim_epoch_ms"]
            ortalama_batch_gecikme = float(sonuc["tahmin_gecikmesi_ms"].mean())

            # --- CIKTI: dashboard'un okuyacagi sink ---
            CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
            cikti_dosyasi = CIKTI_KLASORU / f"sonuclar_{batch_id:06d}.json"
            sonuc.to_json(cikti_dosyasi, orient="records", lines=True, force_ascii=False)
            LOG.info(f"CIKTI dashboard'a yazildi: {cikti_dosyasi.name}")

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
            LOG.info(f"Batch #{batch_id} tamamlandi ({toplam_batch_suresi_ms:.1f} ms) | toplam islenen: {TOPLAM_ISLEM}")

        except Exception:
            # Bir batch'teki beklenmedik hata (bozuk satir, model hatasi vb.)
            # tum akisi durdurmasin; hatayi loglayip bir sonraki batch'e devam et.
            HATALI_BATCH_SAYISI += 1
            LOG.exception(f"Batch #{batch_id} islenirken HATA olustu, bu batch atlanip akisa devam ediliyor.")
            _metrikleri_yaz()

    return _isle


def ana() -> None:
    GIRIS_KLASORU.mkdir(parents=True, exist_ok=True)
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)

    _metrikleri_yukle()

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

    LOG.info(f"Dinlenen klasor: {GIRIS_KLASORU}")
    LOG.info(f"Sonuclarin yazilacagi klasor: {CIKTI_KLASORU}")
    LOG.info(f"Log dosyasi: {LOG_KLASORU / 'streaming_pipeline.log'}")
    LOG.info("Akis basliyor... (durdurmak icin Ctrl+C)")

    sorgu = (
        akis.writeStream.foreachBatch(batch_isle(model))
        .option("checkpointLocation", str(CHECKPOINT_KLASORU))
        .trigger(processingTime="2 seconds")
        .start()
    )

    try:
        sorgu.awaitTermination()
    except KeyboardInterrupt:
        LOG.info("Durduruluyor...")
        sorgu.stop()
        spark.stop()


if __name__ == "__main__":
    ana()
