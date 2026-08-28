"""
Islem simulatoru.

Gercek bir odeme sisteminde islemler tek tek/gruplar halinde gelir.
Bu script, PaySim'in "test" zaman araligindan (egitimde hic kullanilmayan,
son %15'lik zaman dilimi) rastgele islemler secer ve bunlari belirli
araliklarla `stream_input/` klasorune kucuk CSV dosyalari olarak yazar.

Spark Structured Streaming, bu klasoru "file source" olarak izler; her
yeni dosya bir yeni mikro-batch tetikler. Boylece gercek bir akan veri
kaynagi (Kafka vb.) olmadan da uctan uca akisi calistirip gosterebiliriz.

Kullanim (proje kok dizininden):
    python src/simulator.py
    python src/simulator.py --parti-boyutu 10 --bekleme-saniye 1 --parti-sayisi 30
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from features import HAM_SUTUNLAR

VARSAYILAN_VERI_YOLU = Path("data/processed/paysim_temiz.csv")
VARSAYILAN_CIKTI_KLASORU = Path("stream_input")

OKUNACAK_SUTUNLAR = [
    "zaman_adimi",
    "islem_turu",
    "islem_tutari",
    "gonderen_onceki_bakiye",
    "alici_onceki_bakiye",
    "sahtekarlik_mi",
]


def test_havuzunu_yukle(veri_yolu: Path) -> pd.DataFrame:
    """02 numarali notebook'taki ile AYNI zamana dayali bolme mantigiyla
    yalnizca test araligindaki (son %15) islemleri yukler.

    Bu islemler egitimde HIC kullanilmadigi icin canli akisi simule etmek
    icin uygundur; model bu islemleri hic gormemistir.
    """
    veri = pd.read_csv(veri_yolu, usecols=OKUNACAK_SUTUNLAR)

    benzersiz_adimlar = np.sort(veri["zaman_adimi"].unique())
    dogrulama_son_indeks = int(len(benzersiz_adimlar) * 0.85)
    dogrulama_son_adim = benzersiz_adimlar[dogrulama_son_indeks - 1]

    test_havuzu = veri.loc[veri["zaman_adimi"] > dogrulama_son_adim].reset_index(drop=True)
    return test_havuzu


def parti_uret(havuz: pd.DataFrame, parti_boyutu: int, rastgele_durum: np.random.Generator) -> pd.DataFrame:
    secilen_indeksler = rastgele_durum.integers(0, len(havuz), size=parti_boyutu)
    parti = havuz.iloc[secilen_indeksler].copy().reset_index(drop=True)
    parti["gonderim_zamani"] = datetime.now(timezone.utc).isoformat()
    parti["gonderim_epoch_ms"] = int(time.time() * 1000)
    return parti


def calistir(veri_yolu: Path, cikti_klasoru: Path, parti_boyutu: int, bekleme_saniye: float, parti_sayisi: int | None, tohum: int) -> None:
    cikti_klasoru.mkdir(parents=True, exist_ok=True)
    print(f"[simulator] Test havuzu yukleniyor: {veri_yolu.resolve()}")
    havuz = test_havuzunu_yukle(veri_yolu)
    fraud_orani = havuz["sahtekarlik_mi"].mean() * 100
    print(f"[simulator] Test havuzu: {len(havuz):,} islem, fraud orani %{fraud_orani:.3f}")
    print(f"[simulator] Ciktilar yazilacak klasor: {cikti_klasoru.resolve()}")

    rastgele_durum = np.random.default_rng(tohum)
    sayac = 0
    try:
        while parti_sayisi is None or sayac < parti_sayisi:
            parti = parti_uret(havuz, parti_boyutu, rastgele_durum)
            dosya_adi = f"islemler_{int(time.time() * 1000)}.csv"
            hedef = cikti_klasoru / dosya_adi
            gecici = cikti_klasoru / f".tmp_{dosya_adi}"
            parti[HAM_SUTUNLAR + ["sahtekarlik_mi", "gonderim_zamani", "gonderim_epoch_ms"]].to_csv(
                gecici, index=False
            )
            gecici.rename(hedef)  # atomik yazma: Spark yariden okunmus dosya gormesin
            sayac += 1
            fraud_sayisi = int(parti["sahtekarlik_mi"].sum())
            print(f"[simulator] Parti #{sayac}: {len(parti)} islem yazildi -> {dosya_adi} (icinde {fraud_sayisi} gercek fraud)")
            time.sleep(bekleme_saniye)
    except KeyboardInterrupt:
        print("[simulator] Durduruldu.")

    print(f"[simulator] Toplam {sayac} parti yazildi.")


if __name__ == "__main__":
    ayristirici = argparse.ArgumentParser(description="PaySim test kumesinden canli islem simulatoru")
    ayristirici.add_argument("--veri-yolu", type=Path, default=VARSAYILAN_VERI_YOLU)
    ayristirici.add_argument("--cikti-klasoru", type=Path, default=VARSAYILAN_CIKTI_KLASORU)
    ayristirici.add_argument("--parti-boyutu", type=int, default=5, help="Her partide kac islem uretilecek")
    ayristirici.add_argument("--bekleme-saniye", type=float, default=2.0, help="Partiler arasi bekleme")
    ayristirici.add_argument("--parti-sayisi", type=int, default=None, help="Belirtilirse bu kadar parti sonra durur; verilmezse Ctrl+C'ye kadar surer")
    ayristirici.add_argument("--tohum", type=int, default=42)
    args = ayristirici.parse_args()

    calistir(args.veri_yolu, args.cikti_klasoru, args.parti_boyutu, args.bekleme_saniye, args.parti_sayisi, args.tohum)
