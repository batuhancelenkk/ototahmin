# OtoTahmin · Birleşik fiyat ekranı

## Tek formda fiyat tahmini

Kilometre, hacim ve güç için alt ve üst sınırlar aynıysa tek fiyat gösterilir.
Birden çok eşleşme varsa ortalamaları alınır. Kilometre sabitse her seçenek
tek fiyatla gösterilir. Kilometre sınırları farklıysa her uygun seçenek
için alt ve üst sınırlar dahil en fazla 11 kilometre değeri gösterilir.
Örneğin 20.000–50.000 km seçiminde adım 3.000 km olur.

Motor filtresi açıkken aynı kaynak ilanındaki hacim, güç, yakıt, vites ve gövde
birlikte alınır. Donanım içinde tekrarlanan teknik seçenekler bir kez sayılır.
Elektrikli araçlarda hacim aranmaz. Seçilen yıl için teknik kayıt yoksa aynı
donanımın en fazla iki yıl yakınındaki kaydı kullanılabilir. Filtre kapalıyken
her donanımın varsayılan özellikleri sabit tutulur.

Her seçenek ve kilometre çifti özette eşit ağırlık taşır. Bu nedenle daha çok
teknik seçeneği olan donanımlar ortalamayı daha fazla etkiler. Grafik her
kilometrede ortalamayı ve tahminlerin en düşük ve en yüksek değerlerini gösterir.
Sınırlar yalnızca örneklenen senaryoları kapsar. Modelin hata payını ölçmez.

## Kilometre düzeltmesi ve veri desteği

Her motor ve donanım seçeneğinde diğer girdiler sabitken 0–300.000 km arasında
10.000 km aralıkla 31 fiyat hesaplanır. Dönem, teknik özellik ve parça etkileri
dahil edildikten sonra log(1 + fiyat) üzerinde azalan izotonik regresyon uygulanır.
Ağırlık, aynı donanım ve yılın kaynak eğitim ilanlarından en yakın noktaya
düşenlerin sayısı artı 1/31 olur. Böylece boş noktaların da pozitif ağırlığı
vardır. Ara değerler logaritmik ölçekte doğrusal olarak hesaplanır.
İstenen sınırlar değişse de aynı kilometre için aynı eğri kullanılır.
Fiyat sabit kalabilir. CSV'de km_katsayisi, düzeltilmiş fiyatın ara değer
hesabıyla bulunan düzeltme öncesi fiyata oranıdır.

Her tahmin için marka, seri, yıl ve donanımı eşleşen ±25.000 km içindeki Aralık
eğitim ilanları sayılır. 0–4 sınırlı, 5–19 orta, 20 ve üzeri güçlü veri desteğidir.
Teknik, parça veya kilometre düzeltmesi varsa en fazla orta destek gösterilir.
Haziran uyarlamaları ayrıca belirtilir. Bunlar açıklama amaçlı eşiklerdir.
Bir tahminin doğru çıkma olasılığını veya beklenen hatasını ölçmez.

`python scripts/check_mileage.py` her markadan ilk katalog seçeneğini iki
aralıkta kontrol eder. 3.938 sonuç içinde artan adım görülmedi.
20.000–50.000 km örneklerinde önceki 19 artışın 17'si sabit, 2'si azalan
sonuca dönüştü. Bu kontrol fiyat doğruluğunu ölçmez. Aynı ilanlardaki hatalar [proje raporunda](proje_raporu.md) düzeltme öncesi ve sonrası için ayrı verilir.

## Kapsam

Tek formda 76 marka, 537 marka-seri çifti ve toplam 15.506 marka-seri-yıl-donanım
seçeneği sunuluyor. Para birimi TL, referans Aralık 2025 ilan fiyatıdır. Aralık
ve Haziran eğitim kayıtlarından katalog oluşturulur. Haziran test kayıtları ve
Aralık test kayıtları seçim listelerine veya fiyat katsayılarına girmez.

- [Aralık veri seti · eyupyilmazx](https://www.kaggle.com/datasets/eyupyilmazx/turkish-used-cars-dataset-december-2025)
  26 marka ile 10.959 doğrudan seçenek içerir. [Ridge testi](proje_raporu.md) bu temel modele aittir.
- [Haziran veri seti · Mehmet Tanrıverdi](https://www.kaggle.com/datasets/mehmettanriverdi/used-car-prices-dataset-turkey-arabam-com)
  teknik veriyi ve Aralık'ta karşılığı bulunmayan 4.547 seçeneği sağlar.
  Marka adları, BMW seri son eki, Fiat 500, boşluk ve harf farkları eşleştirilir.
  Artı işareti ayrı sürüm olarak korunur. Eşleşme ilan metninden gelir, üretici katalog doğrulaması yoktur.

## Fiyat hesabı

1. Aralık kaydı varsa marka, seri, donanım, yıl, km, renk ve şehir ile Ridge fiyatı
   hesaplanır. Tek başına marka yeterli değildir. Aynı markanın başka bir donanımı
   uyarlama gerektirebilir.
2. Aralık kaydı yoksa Haziran CatBoost modeline teknik bilgiler de girer.
   Satıcı bilinmiyor kabul edilir. Dönem katsayısı için iki eğitim kaynağında
   marka, seri, donanım, yıl ve 25.000 km dilimine göre ortanca fiyatlar eşleştirilir.
   Aralık/Haziran oranı 0,5–2 aralığında olan 11.517 grubun ortancası 1,0973.
   n eşleşmede marka oranı (n × marka ortancası + 30 × genel ortanca) / (n + 30).
   Eşleşmeyen markada genel oran kullanılır. Aralık Ridge modelindeki şehir
   katsayısının üstel değeri de çarpan olarak uygulanır. Bu yaklaşım markalar
   arasında fiyat değişiminin aktarılabileceğini varsayar. Özellikle nadir ve
   pahalı araçlarda hata büyük olabilir.
3. Aynı seri ve donanımda en yakın yılın en sık teknik birleşimi önerilir.
   En fazla iki yıl fark kullanılır. Eksik veriler sıfır kabul edilmez.
   Aralık eşleşmesinde teknik bilgi değişirse CatBoost'un değiştirilmiş ve
   önerilen araç tahminleri oranlanır. Düzeltme bir tasarım tercihi olarak ±%20
   ile sınırlanır. Referansı olmayan alanlar doğrudan fiyatı değiştirmez.
   Elektrikli araçta hacim kullanılmaz.
4. Parça düzeltmesi için Haziran eğitiminde aynı marka-seri-donanım-yıl
   grubunun ortalamaları çıkarılır. Log fiyat, log kilometre dönüşümü ve parça
   sayılarından Ridge ile ilişki tahmin edilir. Değişen katsayısı yaklaşık
   −0,03168, boyalı katsayısı −0,00718. Girilen sayının model yılı ortalamasından
   farkı katsayıyla çarpılıp toplamın üstel değeri fiyata uygulanır. Bilinmiyor
   seçilirse düzeltme yapılmaz. Hasarın türü, şiddeti ve onarım bedeli bilinmez.
   Bu ilişkiler nedensel değer kaybı ölçümü değildir.

## Kontrol ve sınırlar

[scripts/audit_unified.py](../scripts/audit_unified.py) her markadan bir araç
için pozitif sonlu tahmini doğrular. [Ölçüm kaydı](december/cv_unified.json)
aynı yıl ve donanımın her iki kaynakta da yer aldığı 24 markada 38.494 Aralık
test ilanı üzerinde ayrı bir uyarlama denemesini içerir. Birebir kilometre
eşleşmeleri hariç tutuldu. Bu denemede Aralık temel fiyatı yerine teknik
önerilerle Haziran fiyatı hesaplandı.

| Yaklaşım | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Ham Haziran tahmini | 111.300 TL | 296.715 TL | %11,01 |
| Genel dönem oranı ve şehir | 97.496 TL | 306.212 TL | %10,58 |
| Marka oranı ve şehir | 97.955 TL | 307.037 TL | %10,55 |
| Marka ve şehir + 31 noktadan ara değer | 97.770 TL | 306.044 TL | %10,52 |
| Marka ve şehir + izotonik eğri | 97.763 TL | 306.338 TL | %10,52 |

Ham Haziran tahminine kıyasla MAE düşerken RMSE arttı. Dönem ve şehir sabitken kilometre işleminin tamamı MAE değerini 192,02 TL düşürdü. Sadece izotonik kısıtın ara değer hesabına göre ek katkısı 7,28 TL oldu. Bu son adımda RMSE 293,33 TL yükseldi.
Bu deneme, doğrudan Aralık verisi bulunmayan 50 marka için başarı ölçümü
sağlamaz. Aralık kaynağında teknik alanlar ve hasar bilgisi bulunmadığı için
bu düzeltmeler Aralık testinde bağımsız olarak ölçülemez. Her iki döneme ait
testler önceki çalışmalarda da görüldü. Canlı piyasa fiyatı sunulmaz.

## Çalıştırma

README kurulumundan sonra OtoTahmin_web.bat tek ekranı açar.
Dönem seçimi yoktur. Form girdisi değişince eski fiyat ve indirme bağlantısı
temizlenir. CSV'de temel tutar, yöntem, katsayılar, tahmin ve fiyat dönemi yer alır.
