"""Build an executed notebook of current Turkey analysis and frozen results."""
import os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]


def main():
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    notebook=nbf.v4.new_notebook(cells=[
        md("# OtoTahmin · Aralık 2025\n[Kaggle · eyupyilmazx](https://www.kaggle.com/datasets/eyupyilmazx/turkish-used-cars-dataset-december-2025) · İkinci el araç ilanlarında TL fiyat tahmini. Temel fiyat modeli yalnız Aralık ile eğitildi. 76 marka için tek formda Haziran teknik verileri ve dönem uyarlaması kullanılıyor. Yedi girdiye yıllık kilometre yaklaşımı eklendi. Aynı marka, seri, donanım, yıl ve kilometreye sahip ilanlar aynı grupta tutuldu."),
        code("from pathlib import Path\nimport json, pandas as pd\nfrom IPython.display import display\nROOT=Path.cwd()\nif not (ROOT/'reports').exists(): ROOT=ROOT.parent\nr=ROOT/'reports/december'\nselection=json.loads((r/'cv_selection.json').read_text())\nprint(selection)\ndisplay(pd.read_csv(r/'cv_results.csv').sort_values('mae'))"),
        md("## Seçim ve değerlendirme\n15 ayar üçlü GroupKFold ile aynı gruplarda karşılaştırıldı. Ortalama MAE ile seçilen Ridge 202.306 ilanda yeniden eğitildi. Test grubu önceki deneyde de kullanıldı. Aralık fiyatları 2026 piyasa fiyatlarını göstermez."),
        code("scores=json.loads((r/'cv_evaluation.json').read_text())\ndisplay(pd.DataFrame({(k,stage):scores[k][stage] for k in ['overall','recent','year_2025','seen'] for stage in ['before','after']}).T)\nprint('Önceki emsal anahtarlarıyla çakışmayan alt gruplar')\ndisplay(pd.DataFrame(json.loads((r/'cv_prior_audit.json').read_text())).T)"),
        md("## Birleşik fiyat ekranı · 76 marka\n26 markanın görülen Aralık seçeneklerinde Ridge kullanılır. Diğer araçlarda Haziran CatBoost tahmini dönem ve şehir farkıyla uyarlanır. Aşağıdaki ek denetim yalnız iki dosyada da eşleşen araçları kapsar. Aralık ilanı olmayan 50 marka için doğruluk bilinmiyor."),
        code("audit=json.loads((r/'cv_unified.json').read_text())\nprint(audit['brands'],audit['series'],audit['combinations'],audit['period']['global_ratio'])\ndisplay(pd.DataFrame({k:audit[k] for k in ['raw','general','brand_adjusted']}).T)\ndisplay(pd.DataFrame({k:audit['km_pair'][k] for k in ['before','after']}).T)"),
        md("## Haziran 2025 arşivi\nAşağıdaki bölüm eski fiyat dönemi ve ayrı deneyler içindir. [Kaggle · Mehmet Tanrıverdi](https://www.kaggle.com/datasets/mehmettanriverdi/used-car-prices-dataset-turkey-arabam-com)."),
        code("from pathlib import Path\nimport json,pandas as pd\nfrom IPython.display import display,Image\nROOT=Path.cwd()\nif not (ROOT/'reports').exists(): ROOT=ROOT.parent\nsummary=json.loads((ROOT/'reports/eda_summary.json').read_text(encoding='utf-8'))\nprint({k:summary[k] for k in ['raw_rows','unique_rows','train_rows','test_rows','newer_than_2020_raw']})"),
        md('## Sütunlar ve eksikler\nKimlik girdi değildir; hedef eksikleri doldurulmaz. Boyasız/parça değişmemiş (0) ile bilinmiyor ayrıdır. Motor hacmi cm³ ve güç hp olarak zaten sayısaldır.'),
        code("display(pd.read_csv(ROOT/'reports/data_dictionary.csv'))\nfor name in ['01_missing_values.png','02_duplicates.png']:\n    display(Image(filename=str(ROOT/'reports/figures'/name)))"),
        md('## Kapsam ve eğitim/test\nKapsam bölmeden önce sabitlendi: 1980–2025; 0–1 milyon km; pozitif ve en fazla 100 milyon TL. Kapsam dışında kalan her ilanın yanlış olduğunu söylemiyoruz. Fiyat grafikleri yalnızca eğitimden; aynı ham girdi grupları ayrık. Model/seri kategorileri testten öğrenilmez.'),
        code("for name in ['03_price_distribution.png','04_categories.png','05_price_relationships.png','06_correlations.png']:\n    display(Image(filename=str(ROOT/'reports/figures'/name)))"),
        md('## İlk sürüm · Modeller ve ayar araması\nRidge, Random Forest ve Gradient Boosting. Hedefte log1p/ters dönüşüm sabit; raporlanan hatalar TL. Tüm eğitim kayıtları kullanıldı. Üç grup duyarlı kat; 18 ayar, 54 CV eğitimi. Ön işleme her katta yeniden öğrenilir. Nadir kategoriler eğitimde gruplanır. Seçim yalnızca CV MAE ile, test görülmeden yapılır.'),
        code("display(pd.read_csv(ROOT/'reports/tuning_comparison.csv')[['model','stage','cv_mae','cv_rmse','cv_r2']])\nselection=json.loads((ROOT/'reports/model_selection.json').read_text(encoding='utf-8'))\nprint('Seçilen:',selection['winner']['model'],selection['winner']['stage'])"),
        md('## İlk sürüm · Son test ve 2020 sonrası hata\nAşağıda kayıtlı son değerlendirme okunur; tekrar ayar araması veya test puanlama yapılmaz. R² doğruluk yüzdesi değildir; aynı dönem rastgele grup testi gelecekteki fiyat başarısını garanti etmez.'),
        code("evaluation=json.loads((ROOT/'reports/final_evaluation.json').read_text(encoding='utf-8'))\nprint(evaluation['test_metrics'])\ndisplay(Image(filename=str(ROOT/'reports/figures/08_final_test.png')))\ndisplay(pd.read_csv(ROOT/'reports/test_error_segments.csv'))"),
        md("## İkinci sürüm · CatBoost\nMarka ve seri ile tam donanım adı birlikte kodlanır. Sayısal eksikler CatBoost’a bırakılır. İki aday aynı üç doğrulama bölümünde ortalama mutlak hata ile karşılaştırıldı. Önceki modelde incelenmiş test kümesi tekrar kullanıldı. Yeni bir bağımsız sınama için farklı ilanlar gerekir."),
        code("v2=ROOT/'reports/v2'\ndisplay(pd.read_csv(v2/'tuning_comparison.csv').sort_values('cv_mae'))\nprint(json.loads((v2/'final_evaluation.json').read_text(encoding='utf-8'))['test_metrics'])\ndisplay(pd.read_csv(v2/'test_error_segments.csv'))"),
        md("## Haziran arşivi · Emsallerle birleşim\n2021–2025 için aynı Haziran ilanlarında karşılaştırma. Fiyatlar Haziran düzeyinde. 2025 için yalnızca 11 test ilanı var. Ek dönemleri kullanan geriye dönük analiz yeni ve bağımsız bir test değildir."),
        code("v3=ROOT/'reports/v3'\nprint(json.loads((v3/'selection.json').read_text())['pool_counts'])\nr=json.loads((v3/'final_evaluation.json').read_text())\ndisplay(pd.DataFrame([r['before'],r['after']],index=['CatBoost','Birleşim']))\nprint(r['test_metrics'])"),
        md('## Sınırlılıklar\nHaziran 2025 ilanları, gerçekleşmiş satışlar veya bugünkü piyasa değildir. 2025 örnek sayısı azdır; nadir/çok pahalı araçlar daha yüksek hata verebilir. Kaynakta CC0 etiketi ve non-commercial use notu birlikte bulunur; eğitim amaçlı kullanılır, ham CSV yeniden dağıtılmaz. Yeni sonuçlar farklı pazar/birimdeki eski deneyle başarı artışı olarak karşılaştırılmaz.'),
    ])
    notebook.metadata={'kernelspec':{'display_name':'Python (OtoTahmin)','name':'python3','language':'python'},'language_info':{'name':'python'}}
    for key in ['IPYTHONDIR','JUPYTER_CONFIG_DIR','JUPYTER_DATA_DIR','JUPYTER_RUNTIME_DIR']:
        directory=ROOT/'.venv/notebook_runtime'/key.lower();directory.mkdir(parents=True,exist_ok=True);os.environ[key]=str(directory)
    NotebookClient(notebook,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    (ROOT/'notebooks/01_veri_analizi.ipynb').write_text(nbf.writes(notebook)+'\n', encoding='utf8',newline='\n')
    print('Executed Turkey notebook saved.')


if __name__=='__main__':main()
