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

Önceki deneyle aynı 50.734 test ilanı GroupShuffleSplit (tohum 42) ile ayrıldı. 202.306 eğitim ilanı üzerinde GroupKFold (3 kat, karıştırma açık, tohum 73) uygulandı. Grup anahtarı marka, seri, donanım, model yılı ve kilometredir. Aynı anahtarlı ilanlar farklı bölümlere düşmedi. Bir aracın farklı kilometrelerle yeniden ilan edilmesi yine de mümkündür.

| Kat | Eğitim | Doğrulama | Ridge α = 0,1 MAE |
|---|---:|---:|---:|
| 1 | 134.815 | 67.491 | 92.050 TL |
| 2 | 134.677 | 67.629 | 92.529 TL |
| 3 | 135.120 | 67.186 | 92.408 TL |

Her ilan iki kez eğitimde, bir kez doğrulamada yer aldı. Kodlama ve ölçekleme her katta yalnız o katın eğitim bölümünden öğrenildi. Test ilanları ayar seçiminde kullanılmadı. Önceki deneyde test sonuçları zaten incelendiği için bu kontrol yeni, bağımsız bir dönem testi sayılmaz.

## 4. Algoritmalar ve hiperparametre seçimi

**Ridge** doğrusal regresyondaki büyük katsayıları cezalandırır. Kategoriler ayrı gösterge sütunlarına dönüştürüldü ve sayısal özellikler standartlaştırıldı. Alpha cezanın gücünü ayarlar.

**Extra Trees** farklı rastgele bölünmelerle oluşturulan 48 ağacın tahminlerini birleştirir. Kategoriler tamsayılarla kodlandı. Yaprak başına asgari örnek sayısı düşürüldüğünde model daha küçük araç gruplarına uyum sağlayabilir.

**CatBoost** kategorik alanları doğrudan kullanır ve ardışık ağaçlarla önceki hataları azaltmaya çalışır. Derinlik 8, öğrenme oranı 0,1 olarak sabit tutulup ağaç sayısı değiştirildi.

| Model | Denenen değerler | En iyi değer | Ortalama MAE | Katlar arası std. sapma | 2021–2025 MAE |
|---|---|---:|---:|---:|---:|
| Ridge | 0,1 / 0,5 / 1 / 2 / 5 / 10 / 50 | 0,1 | 92.329 TL | 249 TL | 138.527 TL |
| Extra Trees | 1 / 2 / 4 / 8 | 2 | 95.919 TL | 520 TL | 125.114 TL |
| CatBoost | 150 / 300 / 550 / 850 | 850 | 106.453 TL | 861 TL | 185.446 TL |

15 ayar ve üç kat toplam 45 doğrulama sonucu üretti. CatBoost her katta 850 ağaca kadar eğitildi, aynı modelin ilk 150, 300, 550 ve 850 ağacıyla ayrı puanlar hesaplandı. Bu sayede daha kısa eğitimleri tekrarlamadan aynı sıradaki ağaçlar karşılaştırıldı.

Seçim ölçütü üç katın eşit ağırlıklı MAE ortalamasıydı. α = 0,1 ile 0,5 arasındaki fark yalnızca 4,91 TL ve katlar arası değişimden küçük. Seçimi en düşük ortalamaya göre yaptık. Kesin bir üstünlük iddiası kurmuyoruz. Önceki ayar α = 5 aynı katlarda 94.258 TL verdi. En düşük 2021–2025 hatasını Extra Trees sağladı. Tüm yıllar hedeflendiği için seçilen Ridge 202.306 ilanla yeniden eğitildi.

[Kat kayıtları](december/cv_folds.csv) · [15 ayarın tamamı](december/cv_results.csv) · [Arama kodu](../scripts/cross_validate.py) · [Seçilen ayar](december/cv_selection.json)

## 5. Test sonuçları ve kilometre düzeltmesi

Aynı ilanlarda önce model ayarını, sonra sadece kilometre düzeltmesini değiştirdik. Marka, seri, renk, şehir ve diğer ilan bilgileri sabit kaldı. Opsiyonel motor ve hasar düzeltmeleri uygulanmadı.

| Model ve kapsam | İlan | MAE (TL) | RMSE (TL) | MAPE | R² |
|---|---:|---:|---:|---:|---:|
| Önceki α = 5 · ham | 50.734 | 91.902,13 | 179.313,07 | %9,14651 | 0,96435 |
| Önceki α = 5 · düzeltilmiş | 50.734 | 91.885,34 | 179.225,97 | %9,14647 | 0,96439 |
| Yeni α = 0,1 · ham | 50.734 | 90.225,55 | 173.222,77 | %9,04615 | 0,96673 |
| Yeni α = 0,1 · düzeltilmiş | 50.734 | 90.220,23 | 173.270,35 | %9,04613 | 0,96672 |
| 2021–2025 · yeni ham | 8.179 | 129.052,19 | 264.501,17 | %6,21611 | 0,97000 |
| 2021–2025 · yeni düzeltilmiş | 8.179 | 129.019,16 | 264.694,44 | %6,21601 | 0,96996 |

Yeni ayarın ham MAE kazancı 1.676,58 TL oldu. Yeni modelde kilometre düzeltmesi MAE'yi 5,32 TL düşürdü, RMSE'yi 47,58 TL artırdı. Mutlak hata 270 ilanda azaldı, 361 ilanda arttı ve 50.103 ilanda değişmedi. Değişen 631 ilanın tamamı 2025 modeldi. Bu grupta MAE 185.993,70 TL'den 185.565,57 TL'ye indi. Daha az sayıda araçta görülen iyileşmenin toplam büyüklüğü kötüleşmelerin toplamını geçti.

Ridge'de sabit araç için logaritmik fiyat kilometreye göre doğrusaldır. Azalan doğrularda düzeltme değeri değiştirmez. Artan doğrular için uygulamanın 31 noktalı ağırlıklı izotonik eğrisi kullanıldı. Eğitimde marka, seri, yıl ve donanımı eşleşen 50.165 ilanda MAE 89.003,50 TL'den 89.001,80 TL'ye indi. Kalan 569 ilanda ana modelin karşılaştırılabilmesi için eşit ağırlık kullanıldı. Bu son grup her zaman formda seçilemez.

- **MAE** mutlak farkların ortalamasıdır. Ortanca mutlak hata 56.130 TL (yeni ham model)'dir. Ortalamanın daha büyük olması bazı yüksek hataların etkisini gösterir.
- **RMSE** büyük hatalara daha fazla ağırlık verir. MAE'den belirgin ölçüde yüksek çıkması, özellikle yüksek tutarlı sapmaların incelenmesi gerektiğini gösterir.
- **MAPE** her mutlak hatayı gerçek ilan fiyatına böler ve yüzdesel ortalamasını alır. Yeni araç grubunda TL sapması daha yüksekken oransal sapma daha düşüktür. Pahalı bir araçta yüksek TL hatası görece küçük bir yüzdeye karşılık gelebilir.
- **R²** fiyat değişkenliğinin model tarafından açıklanan payını ölçer. 0,964 değeri tek bir tahminin doğru çıkma olasılığını vermez.

[Ölçüm kaydı](december/cv_evaluation.json) 26 markalık Aralık temel modeline aittir. Aynı dönemdeki gruplara ayrılmış test, gelecekteki fiyatları ölçmez. Aralık verisinin bir bölümü daha önce başka bir emsal deneyinde görülmüştü. Yeni temel modeller sıfırdan eğitildi. [Önceki deneyle kesişim](december/cv_prior_audit.json) ayrıca kaydedildi.

## 6. Web uygulamasına aktarım

1. Streamlit formu marka, seri, yıl ve donanım seçimine göre kayıtlı teknik seçenekleri getirir. Hacim ve güç aynı ilandan gelir. Gerekirse aynı donanımın en fazla iki yıl yakınındaki kayıtları kullanılır.
2. Aralık eşleşmesinde temel fiyatı Ridge üretir. Karşılaştırılabilir teknik bilgi değişirse Haziran CatBoost oranının etkisi ±%20 ile sınırlanır. Hasar bilgisi girilmişse Haziran eğitimindeki benzer gruplardan hesaplanan katsayılar uygulanır.
3. Doğrudan Aralık eşleşmesi bulunmadığında Haziran tahmini, iki eğitim kaynağındaki 11.517 eşleşen grubun fiyat oranları ve şehir etkisiyle uyarlanır. Genel dönem çarpanı yaklaşık 1,0973'tür. Eşleşen markalarda marka oranı örnek sayısına göre genel orana yaklaştırılır.
4. Renk veya şehir için “Tümü” seçildiğinde Aralık eğitim ilanlarındaki görülme sıklıkları kullanılır. Farklı motor ve kilometre seçenekleri sonuç özetine eşit ağırlıkla katılır.
5. Her sabit araç için 0–300.000 km boyunca 31 noktada tahmin yapılır. Eğitimde gözlenen kilometrelerde daha yüksek ağırlıkla azalan izotonik regresyon uygulanır. Ara değerler logaritmik ölçekte hesaplanır. Fiyat sabit kalabilir. Ekran seçilen aralıktan en fazla 11 nokta gösterir.
6. Tek değer için iki sınıra aynı sayı yazılır. Aralıkta en düşük, ortalama ve en yüksek senaryo fiyatı gösterilir. Bu değerler istatistiksel bir güven aralığı oluşturmaz. Sonuçlar CSV olarak indirilebilir.

## 7. Doğrulama, kısıtlar ve sonuç

Eşleşen 24 markadaki 38.494 Aralık ilanıyla yapılan [ayrı deneyde](december/cv_unified.json) ham Haziran MAE değeri 111.300 TL, marka ve şehir uyarlaması sonrası 97.955 TL oldu. RMSE ise 296.715 TL'den 307.037 TL'ye yükseldi. Ortalama sapma iyileşirken bazı büyük hatalar ağırlaştı. Kilometre işlemi de uygulandığında aynı 38.494 ilanda MAE 97.763 TL, RMSE 306.338 TL ve MAPE %10,5240 oldu. 192 TL MAE kazancının yaklaşık 185 TL'si ara değer hesabından, 7 TL'si izotonik kısıttan geldi. Bu deney kalan 50 markada başarı ölçümü sağlamaz.

Her markadan seçilen birer araçla iki kilometre aralığında 3.938 tahmin denetlendi. Önceden 19 örnekte görülen fiyat artışı düzeltmeden sonra gözlenmedi. Bu kontrol tutarlılığı sınar. Kilometre düzeltmesi yukarıda ayrıca ölçüldü. Teknik ve hasar senaryolarının tamamı için doğrulanmış fiyat bulunmuyor.

### Tüm katalogda fiyat ve kilometre tutarlılığı

23 Aralık 2026 tarihinde [katalog testini](../scripts/check_catalog.py) uygulamanın fiyat hesaplama fonksiyonuyla çalıştırdık. Test, 76 markadaki 537 marka-seri çiftini ve 15.506 farklı marka, seri, model yılı ve donanım birleşimini kapsadı.

Rengi beyaz, ilan şehrini İstanbul, değişen ve boyalı parça sayılarını bilinmiyor olarak sabitledik. Her senaryoda 20.000 km’den 50.000 km’ye kadar 3.000 km aralıklarla, iki uç dahil 11 noktada fiyat hesapladık.

| Motor bilgisi | Donanım sayısı | Denenen senaryo | Fiyat tahmini |
|---|---:|---:|---:|
| Kayıtlı teknik seçeneklerin her biri ayrı denendi | 12.550 | 21.780 | 239.580 |
| Yeterli motor kaydı bulunmadığı için motor filtresi kapatıldı | 2.956 | 2.956 | 32.516 |
| **Toplam** | **15.506** | **24.736** | **272.096** |

**Tüm donanımlarda fiyat üretildi.** 272.096 tahminin tamamı pozitif ve sonluydu. Diğer özellikler sabitken hiçbir senaryoda kilometre arttıkça fiyat yükselmedi. Bu test, seçilen koşullarda fiyat üretimini ve kilometreye göre tutarlılığı doğruladı. İlan fiyatlarına göre tahmin hatası 5. bölümde ayrı bir test kümesiyle ölçüldü.

### Veri desteği ve sonuç

Gösterilen veri desteği, aynı marka, seri, yıl ve donanımda ±25.000 km içindeki Aralık eğitim ilanlarına dayanır. 0–4 ilan sınırlı, 5–19 orta, 20 ve üzeri güçlü olarak gösterilir. Teknik, kilometre veya parça düzeltmesi varsa en fazla orta destek verilir. Dönem uyarlaması ayrı belirtilir. Eşikler uygulama tercihidir.

**Sonuç.** Aralık 2025 ilanları için en düşük genel doğrulama hatasını Ridge verdi. Kullanıcı tek araç veya aralık için tahmin alabilir ve veri desteğini inceleyebilir. Bir sonraki deneyde tarih bilgisi doğrulanmış yeni ilanlarla dönem dışı test ve teknik düzeltmeler dahil uçtan uca değerlendirme yapılmalıdır.

[Kurulum ve kullanım](../README.md) · [Birleşik fiyat hesabı](birlesik_uygulama.md) · [Analiz defteri](../notebooks/01_veri_analizi.ipynb)
