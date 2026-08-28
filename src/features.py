"""
Ortak ozellik muhendisligi modulu.

Bu modul, 02_modelleme_ve_model_secimi.ipynb notebook'unda tanimlanan
`ozellik_uret` fonksiyonunun BIREBIR AYNISINI barindirir. Amac, egitim
sirasinda kullanilan donusumlerle canli akista (Structured Streaming)
kullanilan donusumlerin her zaman ayni kalmasini garanti etmektir.

Egitim/serving skew (egitim ve canli tahmin arasindaki tutarsizlik),
gercek zamanli ML sistemlerinde en sik karsilasilan hatalardan biridir.
Bu yuzden fonksiyon TEK bir yerde tanimlanir ve hem notebook hem de
streaming pipeline buradan import eder.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Modelin egitildigi ozellik sirasi (fraud_tespit_modeli.joblib ile birebir ayni)
OZELLIK_SUTUNLARI = [
    "zaman_adimi",
    "saat",
    "gun",
    "islem_turu",
    "islem_tutari",
    "log_islem_tutari",
    "gonderen_onceki_bakiye",
    "alici_onceki_bakiye",
    "gonderen_bakiye_yetersiz_mi",
    "tutar_gonderen_bakiye_orani",
    "tutar_alici_bakiye_orani",
]

# Canli/ham islemden beklenen minimum sutunlar (simulator bu sutunlari uretir)
HAM_SUTUNLAR = [
    "zaman_adimi",
    "islem_turu",
    "islem_tutari",
    "gonderen_onceki_bakiye",
    "alici_onceki_bakiye",
]


def ozellik_uret(df: pd.DataFrame) -> pd.DataFrame:
    """02 numarali notebook'taki ozellik_uret fonksiyonuyla birebir aynidir.

    Canli islem geldigi anda bilinebilecek alanlardan yeni ozellikler
    uretir. Islem SONRASI bakiyeler ve kural_uyarisi_mi kasitli olarak
    KULLANILMAZ; bunlar veri sizintisina yol acabilir (bkz. 01/02 notebook
    yorumlari).
    """
    sonuc = df.copy()
    sonuc["saat"] = (sonuc["zaman_adimi"] - 1) % 24
    sonuc["gun"] = (sonuc["zaman_adimi"] - 1) // 24
    sonuc["log_islem_tutari"] = np.log1p(sonuc["islem_tutari"].clip(lower=0))
    sonuc["gonderen_bakiye_yetersiz_mi"] = (
        sonuc["islem_tutari"] > sonuc["gonderen_onceki_bakiye"]
    ).astype("int8")
    sonuc["tutar_gonderen_bakiye_orani"] = (
        sonuc["islem_tutari"] / (sonuc["gonderen_onceki_bakiye"] + 1)
    ).clip(upper=1_000_000)
    sonuc["tutar_alici_bakiye_orani"] = (
        sonuc["islem_tutari"] / (sonuc["alici_onceki_bakiye"] + 1)
    ).clip(upper=1_000_000)
    return sonuc


class FraudModeli:
    """Kaydedilmis model paketini (joblib) yukleyip tahmin uretmeyi kolaylastiran sarmalayici."""

    def __init__(self, model_yolu: str | Path, bilgi_yolu: str | Path | None = None):
        self.model_yolu = Path(model_yolu)
        paket = joblib.load(self.model_yolu)
        self.pipeline = paket["model"]
        self.karar_esigi = float(paket["karar_esigi"])
        self.ozellik_sutunlari = paket["ozellik_sutunlari"]
        self.model_adi = paket["model_adi"]

        self.bilgi = None
        if bilgi_yolu is not None and Path(bilgi_yolu).exists():
            self.bilgi = json.loads(Path(bilgi_yolu).read_text(encoding="utf-8"))

    def tahmin_uret(self, ham_df: pd.DataFrame) -> pd.DataFrame:
        """Ham islem verisinden ozellik uretir, risk skoru ve fraud tahmini ekler."""
        ozellikli = ozellik_uret(ham_df)
        X = ozellikli[self.ozellik_sutunlari]
        risk_skoru = self.pipeline.predict_proba(X)[:, 1]

        sonuc = ozellikli.copy()
        sonuc["risk_skoru"] = risk_skoru
        sonuc["fraud_tahmini"] = (risk_skoru >= self.karar_esigi).astype(int)
        sonuc["model_adi"] = self.model_adi
        sonuc["karar_esigi"] = self.karar_esigi
        return sonuc


if __name__ == "__main__":
    ornek = pd.DataFrame(
        [
            {
                "zaman_adimi": 200,
                "islem_turu": "TRANSFER",
                "islem_tutari": 181000.0,
                "gonderen_onceki_bakiye": 181000.0,
                "alici_onceki_bakiye": 0.0,
            }
        ]
    )
    model = FraudModeli("models/fraud_tespit_modeli.joblib", "models/fraud_tespit_modeli_bilgileri.json")
    print(model.tahmin_uret(ornek)[["risk_skoru", "fraud_tahmini", "model_adi", "karar_esigi"]])
