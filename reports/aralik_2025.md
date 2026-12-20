# Aralık 2025 · İkinci el otomobil ilan fiyatı

> İlk altı ayarlı deneyin arşivi. [Güncel çapraz doğrulama ve fiyat karşılaştırması](proje_raporu.md) yeni modelin sonuçlarını içerir.

## Kaynak seçimi

Kaggle’da Türkiye genelini kapsayan, dönemi doğrulanabilir çok markalı bir
2026 ikinci el dosyası bulunamadı. Sıfır araç listeleri ve tek markalı kaynaklar
kapsam dışı kaldı. [Nisan 2026](https://www.kaggle.com/datasets/oguzarar/turkey-used-car-prices-april-2026)
adayında ilan tarihi sütunu yok. 53.514 satırlık dosyada marka, seri, donanım,
yıl, km ve fiyat üzerinden 44.867 tekil kombinasyon [Ağustos 2025](https://www.kaggle.com/datasets/oguzarar/turkey-used-car-prices-august-2025)
dosyasında da görüldü. Dosya adı tek başına fiyat dönemini doğrulamıyor.

[eyupyilmazx · Turkey Used Cars Marketplace December 2025](https://www.kaggle.com/datasets/eyupyilmazx/turkish-used-cars-dataset-december-2025)
CC0 etiketiyle sunuluyor. Dönem, Kaggle veri kartına dayanıyor. Satır bazında
ilan tarihi yok. Tüm fiyatlar bu kaynaktaki TL tutarlarıdır. Haziran modeli [birleşik fiyat ekranında](birlesik_uygulama.md) teknik senaryo ve dönem uyarlaması için kullanılır. İki dönemin fiyatları bu eğitimde karıştırılmadı.

## Veri ve yöntem

- 253.344 ilanda sekiz sütun ve 26 marka var. Boş alan yok.
- 1980 öncesi 15 kayıt ve Türkiye dışında görünen bir Kardzhali kaydı çıkarıldı.
  Metinlerde boşluklar düzenlendi, 288 fazla tam tekrar silindi. 253.040 ilan kaldı.
- Aynı marka, seri, donanım, yıl ve km tek grupta tutuldu. İlanların fiziksel
  olarak farklı araçlar olduğu garanti edilemez. GroupShuffleSplit ile 50.734 ilan
  teste ayrıldı (tohum 42). Kalan bölümden 161.847 eğitim ve 40.459 doğrulama
  ilanı oluşturuldu (tohum 73). Kodlayıcı ve ölçekleyici eğitimde öğrenildi.
- Marka, seri, donanım, yıl, km, renk, şehir kullanıldı. Seri ve donanım marka ile
  birleştirildi. Yıllık km yaklaşımı km / (2026 − yıl). Hedef log1p fiyat,
  tahmin expm1 ile TL'ye çevrildi. Ridge için one-hot ve sayısal standartlaştırma,
  Extra Trees için sıra kodlama, CatBoost için yerleşik kategorik işleme uygulandı.
- Motorsal özellikler, şanzıman, hasar ve satıcı bilgisi kaynakta yer almıyor.
  Formda sadece eğitimde görülen marka-seri-yıl-donanım seçenekleri var.
  Eğitimdeki yakın km örnekleri bilgi amaçlı gösterilir.

## Seçim

| Model | Ayar | Genel doğrulama MAE | 2021–2025 MAE |
|---|---|---:|---:|
| Ridge | alpha 5 | 93.245 TL | 142.251 TL |
| Ridge | alpha 50 | 105.847 TL | 177.400 TL |
| Extra Trees | yaprak alt sınırı 8 | 104.341 TL | 151.464 TL |
| Extra Trees | yaprak alt sınırı 2 | 94.340 TL | 120.266 TL |
| CatBoost | 300 ağaç | 113.014 TL | 197.888 TL |
| CatBoost | 850 ağaç | 106.217 TL | 181.439 TL |

Önceden belirlenen ölçüt tüm yıllarda doğrulama MAE idi. Ridge seçildi ve
202.306 ilanda yeniden eğitildi. 2021–2025 grubunda doğrulama MAE değeri en
düşük seçenek Extra Trees oldu. Yalnızca seçilen Ridge testte değerlendirildi.

## Test sonuçları

| Kapsam | İlan | MAE | MAPE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Tüm yıllar | 50.734 | 91.902 TL | %9,15 | 179.313 TL | 0,964 |
| 2021–2025 | 8.179 | 134.333 TL | %6,46 | 271.444 TL | 0,968 |

2025 grubunda 631 ilan ve 181.591 TL ortalama mutlak hata bulunuyor.
Tüm testte ortanca mutlak hata 57.112 TL. R² tek bir tahminin doğruluk
olasılığını vermez. Sonuçlar bu dönemin ve bu marka dağılımının ölçümüdür.

Eski Haziran yönteminin Aralık emsallerinde aynı anahtarla yer almayan 43.793
test ilanında MAE 84.220 TL, MAPE %9,57. Bu alt kümenin farklı bileşimi nedeniyle
genel sonuç yerine kullanılamaz. Önceki dönemle doğrudan başarı karşılaştırması
yapılamaz. Aralık modelleri eski tahminleri veya ağırlıkları kullanmaz.

## Yeniden üretim

[scripts/train_december.py](../scripts/train_december.py) model karşılaştırmasını,
[selection.json](december/selection.json) seçilen ayarı ve eğitim indeks özetini,
[evaluation.json](december/evaluation.json) test ölçümlerini tutar.
[Kaynak dosya özetleri](extra_sources.json) indirmede doğrulanır.
Kurulumda --rebuild seçeneği dondurulmuş ayarı kullanır. Tam deneyi tekrar
üretmek için boş reports/december klasörü ve models/december.joblib bulunmayan
ayrı bir çalışma kopyasında betik parametresiz çalıştırılabilir.
[scripts/audit_december.py](../scripts/audit_december.py) eski havuzla kesişimi denetler.
