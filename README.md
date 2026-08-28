# Gerçek Zamanlı Finansal İşlem Analizi ve Sahtekârlık Tespiti

Bu projede finansal işlem verileri analiz edilerek şüpheli işlemleri tespit
eden bir makine öğrenmesi modeli geliştirilmiş, model PySpark Structured
Streaming kullanılarak yakın gerçek zamanlı bir işlem akışına entegre
edilmiş ve sonuçlar Streamlit tabanlı bir gösterge panelinde sunulmuştur.

## Veri Seti

Projede PaySim sentetik finansal işlem veri seti kullanılmıştır (6.362.620 işlem, %0,129 fraud oranı).

## Sistem Mimarisi

```
                 ┌───────────────────┐
                 │  src/simulator.py │   PaySim test kümesinden rastgele
                 │  (işlem üretici)  │   işlemler seçer, periyodik CSV
                 └─────────┬─────────┘   olarak stream_input/'e yazar
                           │
                           ▼
                  stream_input/*.csv
                           │
                           ▼
        ┌──────────────────────────────────────┐
        │   src/streaming_pipeline.py           │
        │   (PySpark Structured Streaming)      │
        │                                        │
        │  GİRİŞ → ÖN İŞLEME → TAHMİN → EŞİK    │
        │  (src/features.py ile notebook'taki   │
        │   ile BİREBİR AYNI dönüşüm)            │
        │  models/fraud_tespit_modeli.joblib     │
        └──────────────────┬─────────────────────┘
                           │  her adım konsola loglanır
                           ▼
          stream_output/sonuclar_*.json
          stream_output/metrikler.json
                           │
                           ▼
                ┌────────────────────┐
                │  src/dashboard.py  │   Streamlit paneli: işlem sayısı,
                │  (Streamlit)       │   fraud oranı, gecikme, son işlemler
                └────────────────────┘
```

Ön işleme kodu (`src/features.py`) hem `02_modelleme_ve_model_secimi.ipynb`
notebook'unda hem de streaming pipeline'da kullanılan TEK ortak modüldür;
böylece eğitim ile canlı tahmin arasında tutarsızlık (train/serve skew)
oluşmaz.

## Projenin Aşamaları

1. Veri setinin incelenmesi (`notebooks/01_veri_analizi.ipynb`)
2. Keşifsel veri analizi
3. Veri ön işleme ve özellik mühendisliği
4. Makine öğrenmesi modellerinin geliştirilmesi (`notebooks/02_modelleme_ve_model_secimi.ipynb`)
5. Modellerin karşılaştırılması ve değerlendirilmesi (bkz. `docs/final_rapor.docx`)
6. PySpark ile işlem akışının simüle edilmesi (`src/simulator.py`, `src/streaming_pipeline.py`)
7. Streamlit gösterge panelinin hazırlanması (`src/dashboard.py`)

## Model Bilgisi

- **Final model:** HistGradientBoosting
- **Karar eşiği:** 0,9935 (doğrulama kümesinde F1-optimal)
- **Test kümesi:** precision 0,9992 · recall 0,9992 · F1 0,9992 · PR-AUC 0,9992 · ROC-AUC 0,9997
- **Confusion matrix (test):** TN 88.213 · FP 1 · FN 1 · TP 1.251

Detaylı model karşılaştırması, eşik gerekçesi ve gerçek zamanlı sistem
sonuçları için bkz. `docs/final_rapor.docx`.

## Kullanılacak Teknolojiler

- Python, NumPy ve Pandas
- Scikit-learn
- PySpark ve Spark Structured Streaming
- Streamlit
- Git

## Kurulum

```bash
# proje kök dizininde
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PySpark, yerel makinede Java (JDK 11 veya üzeri) gerektirir. Java kurulu
değilse önce onu kurmanız gerekir (`java -version` ile kontrol edebilirsiniz).

## Çalıştırma

Sistem 3 ayrı süreçten oluşur; her biri **ayrı bir terminalde** çalıştırılmalıdır
(hepsi proje kök dizininden):

```bash
# Terminal 1 — işlem simülatörü
source .venv/bin/activate
python src/simulator.py

# Terminal 2 — Spark Structured Streaming pipeline'ı
source .venv/bin/activate
python src/streaming_pipeline.py

# Terminal 3 — Streamlit paneli
source .venv/bin/activate
streamlit run src/dashboard.py
```

Panel varsayılan olarak http://localhost:8501 adresinde açılır. Simülatör
ve pipeline çalıştıkça panel birkaç saniyede bir otomatik yenilenir.

Simülatörün parametreleri (`--parti-boyutu`, `--bekleme-saniye`,
`--parti-sayisi`) ile akış hızı ayarlanabilir, örneğin:

```bash
python src/simulator.py --parti-boyutu 10 --bekleme-saniye 1
```

## Örnek Çıktı

Gerçek test verisiyle yapılan bir çalıştırmada (60 mikro-batch, batch
başına 8 işlem, toplam 480 gerçek işlem), sistem test kümesindeki 8 gerçek
fraud işleminin tamamını doğru tespit etmiş, hiç yanlış alarm üretmemiş ve
ortalama model tahmin süresi batch başına 3,09 ms olarak ölçülmüştür.
Güncel/canlı metrikler her çalıştırmada `stream_output/metrikler.json`
dosyasına yazılır; örnek görünüm:

```json
{
  "toplam_islem": 480,
  "toplam_fraud_tahmini": 8,
  "toplam_gercek_fraud": 8,
  "ortalama_tahmin_gecikmesi_ms": 640.2,
  "son_batchler": [ { "batch_id": 59, "islem_sayisi": 8, "fraud_tahmini": 0, "gercek_fraud": 0, "ortalama_gecikme_ms": 210.4, "batch_suresi_ms": 231.7 } ]
}
```

Streamlit paneli bu veriyi KPI kutuları, batch bazlı grafikler ve son
işlemler tablosu (fraud olarak işaretlenen satırlar kırmızı vurgulu) olarak
gösterir.

## Proje Yapısı

```
data/               PaySim ham ve işlenmiş veri (git'e dahil değil)
models/             Kaydedilmiş model ve model bilgileri (joblib, json)
notebooks/          Veri analizi ve modelleme notebook'ları
src/                Ortak ön işleme, simülatör, streaming pipeline, dashboard
stream_input/       Simülatörün ürettiği işlem dosyaları (çalışma zamanında oluşur)
stream_output/      Pipeline'ın ürettiği sonuçlar ve metrikler (çalışma zamanında oluşur)
docs/               Yol haritası ve final rapor
```
