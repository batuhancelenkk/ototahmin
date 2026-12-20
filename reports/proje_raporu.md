# OtoTahmin | İkinci el otomobil ilan fiyatı tahmini

**Makine öğrenmesi dönem projesi · Otomotiv · Türkiye**

## 1. Problem ve amaç

İkinci el araç arayan bir kullanıcı aynı donanımın 20.000 ve 50.000 km'deki ilan fiyatlarını karşılaştırmak istiyor. Satışa araç koyan kullanıcı ise belirli bir kilometrede tek bir fiyat görmek istiyor. OtoTahmin her iki soruyu da aynı formda yanıtlar. Hedef değişken TL cinsinden ilan fiyatıdır. Sürekli sayısal bir değer tahmin edildiği için problem denetimli regresyondur.

Referans dönem Aralık 2025'tir. İlan bedeli ile pazarlık sonunda ödenen tutar farklı olabilir. Uygulama 2026'daki piyasa hareketlerini ölçmez.

## 2. Veri seçimi ve kapsam

| Kaggle kaynağı | Ham ilan | Kullanım |
|---|---:|---|
| [eyupyilmazx · Aralık 2025](https://www.kaggle.com/datasets/eyupyilmazx/turkish-used-cars-dataset-december-2025) | 253.344 | 26 markanın temel fiyat modeli ve değerlendirmesi |
| [Mehmet Tanrıverdi · Haziran 2025](https://www.kaggle.com/datasets/mehmettanriverdi/used-car-prices-dataset-turkey-arabam-com) | 50.755 | Motor, yakıt, vites, gövde, hasar bilgileri ve ek donanımlar |

Ana kaynak geniş bir fiyat örneklemi sunuyor. İkinci kaynakta ana dosyada bulunmayan teknik özellikler var. Fiyat düzeyleri dönemler arasında değişebileceği için iki dosyada ayrı modeller eğitildi. Eğitim kayıtlarından oluşturulan katalogda 76 marka, 537 marka-seri çifti ve 15.506 marka-seri-yıl-donanım seçeneği var. 10.959 seçenek doğrudan Aralık kaynağında, kalan 4.547 seçenek Haziran kaynağında bulunuyor. Markası Aralık verisinde yer alan bir aracın bazı donanımları da uyarlama gerektirebilir.

Dönemler Kaggle veri kartlarına dayanıyor. Aralık dosyasında ilan bazında tarih yok. [Kaynak seçimi ve dönem kontrolü](aralik_2025.md) bu kısıtı ve alternatif dosyaları ele alır.

## 3. Ön işleme ve veri ayrımı

Aralık kaynağında marka, seri, donanım, yıl, kilometre, renk, şehir ve fiyat alanları doluydu. Metinlerde gereksiz boşluklar temizlendi. 1980 öncesine ait 15 kayıt ve Türkiye dışındaki bir kayıt çıkarıldı. 288 tam tekrar silindi. Kalan 253.040 kayıtta kilometre 0–300.000 aralığındadır.

Marka ile seri, ardından marka, seri ve donanım birlikte kodlandı. Bu sayede iki farklı modelde geçen aynı donanım adı ayırt edilebilir. Yıllık kilometre yaklaşık olarak `km / (2026 - model yılı)` ile hesaplandı. İlk tescil tarihi bilinmediği için bu bir yaklaşımdır. Fiyat dağılımındaki yüksek uç değerlerin etkisini azaltmak için modeller `log(1 + fiyat)` hedefiyle eğitildi. Tahminler ters dönüşümle TL'ye çevrildi.

Haziran dosyasında temel alanları eksik veya kapsam dışı olan 244 kayıt ile 137 tekrar çıkarıldı. 40.304 eğitim ve 10.070 test ilanı kaldı. Kimlik alanı modele girmedi. Teknik alanlar cm³ ve hp birimleriyle işlendi. Geçersiz sayılar eksik olarak işaretlendi. CatBoost eksik sayısal girdileri kendi yöntemiyle işler, eksik kategoriler ayrı bir etiket alır. Bilinmeyen hasar sayısı sıfır sayılmaz.

### Aralık verisinin bölünmesi

| Aşama | İlan | Kullanım |
|---|---:|---|
| Model geliştirme | 161.847 | Her adayın parametrelerini öğrenme |
| Doğrulama | 40.459 | Altı ayarı aynı örneklerde karşılaştırma |
| Son eğitim | 202.306 | İlk iki bölüm birleştirilerek seçilen ayarla yeniden eğitim |
| Test | 50.734 | Seçilen temel modelin performansını ölçme |

Son eğitim satırı ilk iki satırın toplamıdır. Aynı marka, seri, donanım, yıl ve kilometreye sahip kayıtların farklı bölümlere düşmesi GroupShuffleSplit ile önlendi. Test ayrımı için 42, doğrulama ayrımı için 73 rastgelelik tohumu kullanıldı. Kodlayıcılar ve ölçekleyiciler her adayın eğitim bölümünde öğrenildi. Bu yöntem benzer kayıtların bölümler arasında tekrarlanma riskini azaltır. Araç kimliği bulunmadığından aynı aracın değişen kilometreyle yeniden ilan edildiğini her zaman belirleyemeyiz.

## 4. Algoritmalar ve hiperparametre seçimi

**Ridge** doğrusal regresyondaki büyük katsayıları cezalandırır. Kategoriler ayrı gösterge sütunlarına dönüştürüldü ve sayısal özellikler standartlaştırıldı. Alpha cezanın gücünü ayarlar.

**Extra Trees** farklı rastgele bölünmelerle oluşturulan 48 ağacın tahminlerini birleştirir. Kategoriler tamsayılarla kodlandı. Yaprak başına asgari örnek sayısı düşürüldüğünde model daha küçük araç gruplarına uyum sağlayabilir.

**CatBoost** kategorik alanları doğrudan kullanır ve ardışık ağaçlarla önceki hataları azaltmaya çalışır. Derinlik 8, öğrenme oranı 0,1 olarak sabit tutulup ağaç sayısı değiştirildi.

| Aday | Ayar | Doğrulama MAE | 2021–2025 MAE |
|---|---|---:|---:|
| **Ridge** | **alpha 5** | **93.245 TL** | 142.251 TL |
| Ridge | alpha 50 | 105.847 TL | 177.400 TL |
| Extra Trees | yaprakta en az 8 | 104.341 TL | 151.464 TL |
| Extra Trees | yaprakta en az 2 | 94.340 TL | **120.266 TL** |
| CatBoost | 300 ağaç | 113.014 TL | 197.888 TL |
| CatBoost | 850 ağaç | 106.217 TL | 181.439 TL |

Seçim ölçütü tüm yıllardaki ortalama mutlak hataydı. TL cinsinden ortalama sapma kullanıcıya doğrudan açıklanabilir. Ridge, en yakın aday Extra Trees'e göre yaklaşık 1.095 TL daha düşük hata verdi. Sadece 2021–2025 grubunda Extra Trees öne çıktı. Tüm yıllar için tek model hedeflendiğinden Ridge seçildi. İki ayar ve tek doğrulama bölümüyle yapılan arama sınırlıdır. Küçük performans farkının başka bir bölmede korunacağı garanti edilemez.

[Doğrulama tablosu](december/validation.csv) · [Eğitim kodu](../scripts/train_december.py) · [Seçim kaydı](december/selection.json)

## 5. Test sonuçları ve yorum

| Temel Ridge modeli | İlan | MAE | RMSE | MAPE | R² |
|---|---:|---:|---:|---:|---:|
| Tüm yıllar | 50.734 | 91.902 TL | 179.313 TL | %9,15 | 0,964 |
| 2021–2025 | 8.179 | 134.333 TL | 271.444 TL | %6,46 | 0,968 |

- **MAE** mutlak farkların ortalamasıdır. Ortanca mutlak hata 57.112 TL'dir. Ortalamanın daha büyük olması bazı yüksek hataların etkisini gösterir.
- **RMSE** büyük hatalara daha fazla ağırlık verir. MAE'den belirgin ölçüde yüksek çıkması, özellikle yüksek tutarlı sapmaların incelenmesi gerektiğini gösterir.
- **MAPE** her mutlak hatayı gerçek ilan fiyatına böler ve yüzdesel ortalamasını alır. Yeni araç grubunda TL sapması daha yüksekken oransal sapma daha düşüktür. Pahalı bir araçta yüksek TL hatası görece küçük bir yüzdeye karşılık gelebilir.
- **R²** fiyat değişkenliğinin model tarafından açıklanan payını ölçer. 0,964 değeri tek bir tahminin doğru çıkma olasılığını vermez.

[Ölçüm kaydı](december/evaluation.json) 26 markalık Aralık temel modeline aittir. Aynı dönemdeki gruplara ayrılmış test, gelecekteki fiyatları ölçmez. Aralık verisinin bir bölümü daha önce başka bir emsal deneyinde görülmüştü. Yeni temel modeller sıfırdan eğitildi. [Önceki deneyle kesişim](december/prior_audit.json) ayrıca kaydedildi.

## 6. Web uygulamasına aktarım

1. Streamlit formu marka, seri, yıl ve donanım seçimine göre kayıtlı teknik seçenekleri getirir. Hacim ve güç aynı ilandan gelir. Gerekirse aynı donanımın en fazla iki yıl yakınındaki kayıtları kullanılır.
2. Aralık eşleşmesinde temel fiyatı Ridge üretir. Karşılaştırılabilir teknik bilgi değişirse Haziran CatBoost oranının etkisi ±%20 ile sınırlanır. Hasar bilgisi girilmişse Haziran eğitimindeki benzer gruplardan hesaplanan katsayılar uygulanır.
3. Doğrudan Aralık eşleşmesi bulunmadığında Haziran tahmini, iki eğitim kaynağındaki 11.517 eşleşen grubun fiyat oranları ve şehir etkisiyle uyarlanır. Genel dönem çarpanı yaklaşık 1,0973'tür. Eşleşen markalarda marka oranı örnek sayısına göre genel orana yaklaştırılır.
4. Renk veya şehir için “Tümü” seçildiğinde Aralık eğitim ilanlarındaki görülme sıklıkları kullanılır. Farklı motor ve kilometre seçenekleri sonuç özetine eşit ağırlıkla katılır.
5. Her sabit araç için 0–300.000 km boyunca 31 noktada tahmin yapılır. Eğitimde gözlenen kilometrelerde daha yüksek ağırlıkla azalan izotonik regresyon uygulanır. Ara değerler logaritmik ölçekte hesaplanır. Fiyat sabit kalabilir. Ekran seçilen aralıktan en fazla 11 nokta gösterir.
6. Tek değer için iki sınıra aynı sayı yazılır. Aralıkta en düşük, ortalama ve en yüksek senaryo fiyatı gösterilir. Bu değerler istatistiksel bir güven aralığı oluşturmaz. Sonuçlar CSV olarak indirilebilir.

## 7. Doğrulama, kısıtlar ve sonuç

Eşleşen 24 markadaki 38.494 Aralık ilanıyla yapılan [ayrı deneyde](december/unified.json) ham Haziran MAE değeri 111.300 TL, marka ve şehir uyarlaması sonrası 98.091 TL oldu. RMSE ise 296.715 TL'den 307.452 TL'ye yükseldi. Ortalama sapma iyileşirken bazı büyük hatalar ağırlaştı. Bu deney kalan 50 markada başarı ölçümü sağlamaz.

Her markadan seçilen birer araçla iki kilometre aralığında 3.938 tahmin denetlendi. Önceden 19 örnekte görülen fiyat artışı düzeltmeden sonra gözlenmedi. Bu kontrol tutarlılığı sınar. Son işlem uygulanmış tüm fiyatların hata oranı ayrıca ölçülmedi.

Gösterilen veri desteği, aynı marka, seri, yıl ve donanımda ±25.000 km içindeki Aralık eğitim ilanlarına dayanır. 0–4 ilan sınırlı, 5–19 orta, 20 ve üzeri güçlü olarak gösterilir. Teknik, kilometre veya parça düzeltmesi varsa en fazla orta destek verilir. Dönem uyarlaması ayrı belirtilir. Eşikler uygulama tercihidir.

**Sonuç.** Aralık 2025 ilanları için en düşük genel doğrulama hatasını Ridge verdi. Kullanıcı tek araç veya aralık için tahmin alabilir ve veri desteğini inceleyebilir. Bir sonraki deneyde tarih bilgisi doğrulanmış yeni ilanlarla dönem dışı test ve teknik düzeltmeler dahil uçtan uca değerlendirme yapılmalıdır.

[Kurulum ve kullanım](../README.md) · [Birleşik fiyat hesabı](birlesik_uygulama.md) · [Analiz defteri](../notebooks/01_veri_analizi.ipynb)
