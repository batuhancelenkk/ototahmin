# OtoTahmin

Türkiye'deki ikinci el otomobiller için **Aralık 2025 ilan fiyatı** tahmin eden makine öğrenmesi dönem projesi. Aynı ekranda bir aracı değerlendirebilir veya farklı kilometre ve motor seçeneklerini karşılaştırabilirsiniz.

[Proje raporu](reports/proje_raporu.md) · [Sunum dosyası](reports/sunum.html) · [Analiz defteri](notebooks/01_veri_analizi.ipynb) · [Model karşılaştırması](reports/december/cv_results.csv)

## Kapsam

- **76 marka**, 537 marka-seri çifti ve 15.506 marka-seri-yıl-donanım seçeneği. Model yılları 1980–2025 arasında değişir.
- **26 marka** için Aralık kaynağı mevcut. Doğrudan eşleşmeyen donanımlarda Haziran tahmini Aralık düzeyine uyarlanır. Yöntem ve veri desteği “Tüm fiyat tahminlerini incele” tablosunda ve indirilen CSV dosyasında yer alır.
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

İlk kurulum iki modeli kayıtlı ayarlarla yeniden eğitir. CatBoost eğitimi birkaç dakika sürebilir. `models/december_cv.joblib` ve `models/vehicle_v2.joblib` oluşturulur. Betik mevcut modellerin üzerine yazmaz.

Sonraki açılışlarda **OtoTahmin_web.bat** dosyasına çift tıklayın. [Yerel uygulama](http://127.0.0.1:8501) çalışırken terminal açık kalmalıdır. Durdurmak için Ctrl+C kullanın. Başka bir bilgisayarda çalıştırmak için o bilgisayarda da kurulum gerekir.

- Kaggle indirmesi engellenirse tablodaki CSV dosyalarını arşivlerden çıkarıp `data/raw/` altına yerleştirin ve indirme komutunu yeniden çalıştırın. Dosya sürümü değişmişse kayıtlı veri bölümü kullanılamaz.
- 8501 portu doluysa `.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502` komutunu kullanın.

## İlk deneme

1. **Fiyat tahmini** sekmesinde Renault → Clio → 2022 seçin. Donanım, renk ve şehir için Tümü seçeneğini koruyun.
2. 20.000–50.000 km girin ve **Fiyatı tahmin et** düğmesine basın. Çizginin noktaları ortalamayı, gölge senaryoların en düşük ve en yüksek fiyatlarını gösterir.
3. Tek araç için bir donanım seçin. Kayıtlı motor seçeneklerinden birinin hacmini ve gücünü iki sınıra da yazın. İki kilometre kutusuna 35000 girin. Birden fazla seçenek kalırsa ortalamaları gösterilir.
4. **Veriyi keşfet** sekmesinde marka ve yıl filtrelerini deneyin. **Model sonuçları** sekmesinde doğrulama ve test sonuçlarını, **Proje** sekmesinde kaynakları inceleyin.

## Model seçimi ve değerlendirme

202.306 eğitim ilanında üç katlı GroupKFold ile 15 ayar denendi. Ortalama doğrulama MAE değerine göre Ridge (α = 0,1) seçildi ve eğitim bölümünün tamamıyla yeniden eğitildi. Önceki α = 5 modelinin aynı test grubundaki MAE değeri 91.902 TL idi.

| Aralık temel modeli | İlan | MAE | MAPE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Tüm yıllar · ham | 50.734 | 90.225,55 TL | %9,04615 | 173.222,77 TL | 0,96673 |
| Tüm yıllar · km düzeltmeli | 50.734 | 90.220,23 TL | %9,04613 | 173.270,35 TL | 0,96672 |
| 2021–2025 · ham | 8.179 | 129.052 TL | %6,22 | 264.501 TL | 0,970 |
| 2021–2025 · km düzeltmeli | 8.179 | 129.019 TL | %6,22 | 264.694 TL | 0,970 |

Kilometre düzeltmesiyle MAE 5,32 TL düştü, RMSE 47,58 TL arttı. Düzeltmenin temel faydası kilometre tutarlılığıdır. Önceki deneyde de kullanılan test ilanları seçim sırasında dışarıda tutuldu. Bu tablo 26 markalı Aralık testini kapsar. Teknik ve hasar senaryoları ile 50 ek marka için bu oranlar genellenemez.

[Kat sonuçları](reports/december/cv_folds.csv) · [Önce ve sonra](reports/december/cv_evaluation.json) · [Dönem uyarlaması](reports/december/cv_unified.json) · [Yöntem](reports/birlesik_uygulama.md)

## Testler ve yeniden üretim

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/check_mileage.py
.\.venv\Scripts\python.exe scripts/check_brand_ui.py
.\.venv\Scripts\python.exe scripts/check_catalog.py
```

**Arama kontrolleri**

23 Aralık 2026 kontrolünde 537 marka-seri çifti ve 15.506 donanım seçeneği tarandı. 12.550 donanımda toplam 21.780 teknik seçenek bulundu. Kalan 2.956 donanımda motor filtresi kapalıyken fiyat alınabildi. Toplam 272.096 fiyatın tümü pozitif ve sonluydu. Aynı seçenekte kilometre arttıkça fiyat artışı görülmedi.

`check_brand_ui.py` tek bir Streamlit test oturumunda 76 markayı sırayla seçer. Her markada ilk açılan araç için renk ve şehir “Tümü” iken tek tıklamayla fiyatı, eski sonucun silinmesini ve kayıtlı motor sınırlarını kontrol eder.

`check_catalog.py` dört işlemle çalışır ve birkaç dakika sürebilir. Tüm seri, yıl ve donanımlar için uygulamanın hesaplama fonksiyonunu çağırır. Beyaz renk, İstanbul ve bilinmeyen parça durumu ile 20.000–50.000 km arasında 11 noktayı sınar. Her kayıtlı motor seçeneği için fiyatın pozitif ve sonlu kalmasını, kilometre arttıkça yükselmemesini kontrol eder. Birlikte kaydedilmiş motor bilgisi bulunmayan donanımları motor filtresi kapalı olarak dener. Bu kontrollerin amacı işlevselliği sınamaktır. Modelin tahmin hataları proje raporunda ayrıca ölçülmüştür.
Varsayılan kurulumda yalnızca geçmiş emsal deneyine ait üç test atlanır. Bu eski deneyi de çalıştırmak için [Ağustos verisini](https://www.kaggle.com/datasets/oguzarar/turkey-used-car-prices-august-2025) `scripts/download_data.py --historical` ile indirin, ardından `scripts/rebuild_final_model.py --historical` ile eski modelleri oluşturun. Normal uygulama bu adımları gerektirmez.

| Dosya | Görev |
|---|---|
| [app.py](app.py) | Streamlit giriş noktası |
| [src/december.py](src/december.py) | Temizlik, grup ayrımı ve model tanımları |
| [scripts/cross_validate.py](scripts/cross_validate.py) | Gruplu çapraz doğrulama ve ayar karşılaştırması |
| [scripts/finalize_cv.py](scripts/finalize_cv.py) | Son eğitim ve eşleştirilmiş hata ölçümü |
| [src/unified.py](src/unified.py) | Dönem uyarlaması ve kilometre düzeltmesi |
| [src/price_range.py](src/price_range.py) | Aralıklar ve veri desteği |
| [reports/december](reports/december) | Güncel deney kayıtları |
| [reports/aralik_2025.md](reports/aralik_2025.md) | İlk altı ayarlı deneyin arşivi |

`reports/v2` ve `reports/v3` Haziran modelinin önceki deneylerini içerir. Güncel sonuçların değerlendirilmesinde [proje raporunu](reports/proje_raporu.md) esas alın.

### Güncel deneyi tekrarlama

Aşağıdaki komutlar deney çıktılarını yeniler. Tekrar ölçüm için ayrı kurulumda çalıştırın. İlk iki komut yalnızca Aralık verisini kullanır. Son iki kontrol için teknik model ve geçmiş emsal denetiminde kullanılan Ağustos dosyası da gerekir. Günlük kullanımda bu adımlara gerek yoktur.

```powershell
.\.venv\Scripts\python.exe scripts/cross_validate.py
.\.venv\Scripts\python.exe scripts/finalize_cv.py
.\.venv\Scripts\python.exe scripts/download_data.py --historical
.\.venv\Scripts\python.exe scripts/audit_december.py
.\.venv\Scripts\python.exe scripts/audit_unified.py
```
