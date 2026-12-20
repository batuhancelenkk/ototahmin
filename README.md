# OtoTahmin

Türkiye'deki ikinci el otomobiller için **Aralık 2025 ilan fiyatı** tahmin eden makine öğrenmesi dönem projesi. Aynı ekranda bir aracı değerlendirebilir veya farklı kilometre ve motor seçeneklerini karşılaştırabilirsiniz.

[Proje raporu](reports/proje_raporu.md) · [Sunum dosyası](reports/sunum.html) · [Analiz defteri](notebooks/01_veri_analizi.ipynb) · [Model karşılaştırması](reports/december/validation.csv)

## Kapsam

- **76 marka**, 537 marka-seri çifti ve 15.506 marka-seri-yıl-donanım seçeneği. Model yılları 1980–2025 arasında değişir.
- **26 marka** için Aralık kaynağı mevcut. Doğrudan eşleşmeyen donanımlarda Haziran tahmini Aralık düzeyine uyarlanır. Tahminin yanında yöntem ve veri desteği gösterilir.
- Fiyatlar TL cinsindendir. İlan tutarı, gerçekleşen satış tutarından ve güncel piyasadan farklı olabilir.

## Kaggle veri setleri

| Kaynak | Dosya | Kullanım |
|---|---|---|
| [Turkey Used Cars Marketplace December 2025](https://www.kaggle.com/datasets/eyupyilmazx/turkish-used-cars-dataset-december-2025) | `turkey_used_cars.csv` | Ana fiyat modeli, grafikler ve test |
| [Used Car Prices Dataset Turkey · arabam.com](https://www.kaggle.com/datasets/mehmettanriverdi/used-car-prices-dataset-turkey-arabam-com) | `car_price_prediction.csv` | Teknik özellikler, ek markalar ve dönem uyarlaması |

Eğitim amaçlı, ticari olmayan çalışmadır. Ham dosyalar ve eğitilmiş modeller depoya eklenmez. [Haziran](data/source.json) ve [Aralık](reports/extra_sources.json) kaynak kayıtlarında beklenen dosya özetleri bulunur.

## Kurulum

Windows PowerShell ve 64 bit Python 3.13 ile çalıştırın. Git kullanmıyorsanız GitHub'dan **Code → Download ZIP** seçip arşivi açın ve doğrudan proje klasöründe ikinci kod bloğundan başlayın.

```powershell
git clone https://github.com/batuhancelenkk/ototahmin.git
Set-Location ototahmin
```

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/check_setup.py
.\.venv\Scripts\python.exe scripts/rebuild_final_model.py
.\OtoTahmin_web.bat
```

İlk kurulum iki modeli kayıtlı ayarlarla yeniden eğitir. CatBoost eğitimi birkaç dakika sürebilir. `models/december.joblib` ve `models/vehicle_v2.joblib` oluşturulur. Betik mevcut modellerin üzerine yazmaz.

Sonraki açılışlarda **OtoTahmin_web.bat** dosyasına çift tıklayın. [Yerel uygulama](http://127.0.0.1:8501) çalışırken terminal açık kalmalıdır. Durdurmak için Ctrl+C kullanın. Başka bir bilgisayarda çalıştırmak için o bilgisayarda da kurulum gerekir.

- Kaggle indirmesi engellenirse tablodaki CSV dosyalarını arşivlerden çıkarıp `data/raw/` altına yerleştirin ve indirme komutunu yeniden çalıştırın. Dosya sürümü değişmişse kayıtlı veri bölümü kullanılamaz.
- 8501 portu doluysa `.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502` komutunu kullanın.

## İlk deneme

1. **Fiyat tahmini** sekmesinde Renault → Clio → 2022 seçin. Donanım, renk ve şehir için Tümü seçeneğini koruyun.
2. 20.000–50.000 km girin ve **Fiyatı tahmin et** düğmesine basın. Çizginin noktaları ortalamayı, gölge senaryoların en düşük ve en yüksek fiyatlarını gösterir.
3. Tek araç için bir donanım seçin. Kayıtlı motor seçeneklerinden birinin hacmini ve gücünü iki sınıra da yazın. İki kilometre kutusuna 35000 girin. Birden fazla seçenek kalırsa ortalamaları gösterilir.
4. **Veriyi keşfet** sekmesinde marka ve yıl filtrelerini deneyin. **Model sonuçları** sekmesinde doğrulama ve test sonuçlarını, **Proje** sekmesinde kaynakları inceleyin.

## Model seçimi ve değerlendirme

Ridge, Extra Trees ve CatBoost için toplam altı ayar aynı 40.459 ilanlık doğrulama bölümünde karşılaştırıldı. En düşük genel MAE değerini Ridge (α = 5) verdi. Seçilen ayar 202.306 ilanla yeniden eğitildi.

| Aralık temel modeli | Test ilanı | MAE | MAPE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Tüm yıllar | 50.734 | 91.902 TL | %9,15 | 179.313 TL | 0,964 |
| 2021–2025 | 8.179 | 134.333 TL | %6,46 | 271.444 TL | 0,968 |

Bu ölçümler yalnızca 26 markalı temel modeli kapsar. 50 ek marka, teknik düzeltmeler ve kilometre eğrisi için aynı hata oranı varsayılamaz. Veri desteği yakın ilan sayısını özetler. [Hesaplama ve sınırlar](reports/birlesik_uygulama.md) · [Test kaydı](reports/december/evaluation.json)

## Testler ve yeniden üretim

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/check_mileage.py
```

Varsayılan kurulumda yalnızca geçmiş emsal deneyine ait üç test atlanır. Bu eski deneyi de çalıştırmak için [Ağustos verisini](https://www.kaggle.com/datasets/oguzarar/turkey-used-car-prices-august-2025) `scripts/download_data.py --historical` ile indirin, ardından `scripts/rebuild_final_model.py --historical` ile eski modelleri oluşturun. Normal uygulama bu adımları gerektirmez.

| Dosya | Görev |
|---|---|
| [app.py](app.py) | Streamlit giriş noktası |
| [src/december.py](src/december.py) | Temizlik, grup ayrımı ve model tanımları |
| [scripts/train_december.py](scripts/train_december.py) | Hiperparametre karşılaştırması ve test |
| [src/unified.py](src/unified.py) | Dönem uyarlaması ve kilometre düzeltmesi |
| [src/price_range.py](src/price_range.py) | Aralıklar ve veri desteği |
| [reports/december](reports/december) | Güncel deney kayıtları |
| [reports/aralik_2025.md](reports/aralik_2025.md) | Tam model aramasını ayrı çalışma kopyasında yeniden üretme |

`reports/v2` ve `reports/v3` Haziran modelinin önceki deneylerini içerir. Güncel sonuçların değerlendirilmesinde [proje raporunu](reports/proje_raporu.md) esas alın.
