# YSA ile Uyduların Yakın Geçiş Riskinin Tahmini

Uygulamalı Sinir Ağları dersi için, ESA'nın açık **Collision Avoidance Challenge** CDM verisi üzerinde eğitilen küçük bir MLP regresyon modeli ve Streamlit arayüzü.

> **Kapsam:** Model gerçekleşmiş çarpışma / çarpışmama tahmini yapmaz. ESA verisindeki son CDM risk skorunu (log₁₀ ölçeğinde) tahmin eder. Bu skor da gerçek bir çarpışma olasılığının garantisi değildir. Uygulama ders projesidir; uydu operatörlerinin kullandığı operasyonel çarpışma önleme sisteminin yerine geçmez.

## Veri ve problem tanımı

- Kaynak: [ESA Kelvins Collision Avoidance Challenge](https://kelvins.esa.int/collision-avoidance-challenge/)
- Eğitim verisi, 2015–2019 dönemindeki gerçek yakın geçişlere ait zaman içinde güncellenen CDM kayıtlarından oluşur. Her `event_id` bir olayı, her satır o olayın bir CDM güncellemesini temsil eder.
- Girdi: TCA'ya en az 2 gün kalmış kayıtlardan TCA'ya en yakın olan son CDM.
- Hedef: Aynı olayın son CDM'sinde yer alan `risk` değeri (log₁₀ ölçeği).
- Bir olayın CDM'leri eğitim ve test kümelerine bölünmez; `event_id` gruplu %80/%20 ayrım kullanılır.
- Model: 64 ve 32 nöronlu iki gizli katmanlı MLP Regressor, ReLU, Adam, girdi standardizasyonu ve eksik değerler için medyan doldurma.

ESA yarışması, gerçek CDM kayıtlarını ve olayın final risk değerini kullanarak erken risk tahmini üzerine kuruludur. Ancak risk etiketi gerçekleşmiş çarpışma bilgisi değildir. NASA CARA da çarpışmaların seyrekliği nedeniyle güvenilir “gerçek çarpışma” etiketli büyük bir veri kümesinin bulunmadığını belirtir. Bu yüzden rapor ve sunumda “çarpışmayı tahmin ediyoruz” değil, “CDM risk skorunu tahmin ediyoruz” denmelidir.

## Kurulum

Python 3.10 veya üzeri önerilir. PowerShell'de proje klasöründe:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python prepare_data.py
python train_model.py
streamlit run app.py
```

`prepare_data.py`, ESA Kelvins'in herkese açık eğitim arşivini `data/` içine indirir (yaklaşık 220 MB) ve `train_data.csv` dosyasını çıkarır. Modeli yeniden eğitmek istemezseniz, eğitilmiş `models/risk_mlp.joblib` dosyasını repo içinde tutup dağıtım sırasında `train_model.py` çalıştırmanız gerekmez.

Streamlit ekranında ESA Kelvins biçiminde bir CSV yüklenir. Tek olay için `event_id` sütunu isteğe bağlıdır; birden çok olay içeren dosyada `event_id` ve `time_to_tca` bulunmalıdır. Uygulama her olayın uygun son erken CDM kaydını seçer, tahmini gösterir ve CSV olarak indirmeye izin verir.

Arayüzü denemek için kökteki `ornek_cdm.csv` ve `ornek_cdm_2.csv`–`ornek_cdm_6.csv` dosyalarından birini yükleyin. Bunlar ESA veri kümesinden alınmış, modelin eğitim/test ayrımında test tarafında kalan farklı olaylardır. Her dosyada 21 veya 22 CDM satırı bulunur; uygulama TCA'ya en az 2 gün kalan en son kaydı kendisi seçer.

## Streamlit'te yayınlama

1. Proje dosyalarını GitHub'daki kendi deponuza yükleyin. `models/risk_mlp.joblib` dosyası küçük ve uygulama için gereklidir; `data/` klasöründeki ham eğitim verisini depoya eklemeyin.
2. Streamlit Community Cloud'da **Create app** ile GitHub deponuzu ve `app.py` giriş dosyasını seçin.
3. Gelişmiş ayarlardan Python 3.12'yi seçin. `requirements.txt` modelin eğitildiği paket sürümlerini sabitler.
4. Dağıtım tamamlanınca uygulama adresini açın ve Kelvins biçimindeki CDM CSV dosyanızı yükleyin.

Community Cloud kodu GitHub deposundan alır; bu nedenle model dosyası da repo içinde bulunmalıdır. Python bağımlılıkları kökteki `requirements.txt` üzerinden kurulur.

## Model çıktısı ve eşikler

Model sürekli bir log₁₀ risk skoru tahmin eder. Ekrandaki düşük/orta/yüksek renkleri yalnızca okunabilirlik için seçilmiştir: düşük `< -10`, orta `-10` ile `-6`, yüksek `>= -6`. Eşikler eğitim sürecinde öğrenilmemiştir; ESA'nın manevra talimatı veya resmi karar eşiği olarak yorumlanmamalıdır. Uygulama çıktıyı eğitim hedeflerinin aralığında tutar.

Model performansı `models/metrics.json` içinde test MAE, RMSE ve R² değerleriyle saklanır; aynı dosyada eğitim medyanını döndüren basit taban çizgisinin MAE/RMSE değerleri de bulunur. MAE/RMSE log₁₀ risk ölçeğindedir; yüksek riskli olaylar az olduğu için sadece accuracy raporlamak yanıltıcı olur. Sunumda MLP'nin taban çizgisini geçip geçmediğini belirtin.

Bu veriyle alınan ilk eğitim sonucunda 11.942 olay kullanılabildi. Test kümesinde MAE 4,240 log₁₀, RMSE 6,243 ve R² 0,582; medyan taban çizgisinin MAE'si 7,090 oldu. `risk >= -6` gösterge sınıfında precision 0,308 ve recall 0,241 elde edildi. Buna karşılık `risk >= -4` olan yalnızca 11 olay bulunduğu için bu seyrek ve daha kritik aralıkta modelin başarısı güvenilir biçimde ölçülemiyor. Bu sonuçları sunarken, modelin risk skoruna ilişkin orta düzeyde öğrenme sağladığını ve kritik azınlık sınıfta zayıf kaldığını açıkça söyleyin.

## 20 dakikalık sunum planı

| Süre | Slayt | İçerik |
|---|---|---|
| 1 dk | 1. Problem | Alçak Dünya yörüngesinde yakın geçişler ve neden erken değerlendirme istendiği |
| 2 dk | 2. Amaç ve kapsam | Çarpışma gerçeği değil, CDM final risk skorunu tahmin ettiğimizi açıklayın |
| 2 dk | 3. CDM ve veri | Olay, CDM güncellemesi, TCA, risk skoru; ESA Kelvins veri kaynağı |
| 2 dk | 4. Veri hazırlama | Olay bazında gruplama; TCA'dan en az 2 gün önceki son kayıt; eksik değerler ve ölçekleme |
| 2 dk | 5. YSA mimarisi | Girdi özellikleri → 64 ReLU → 32 ReLU → log₁₀ risk; geri yayılım ve Adam |
| 2 dk | 6. Eğitim düzeni | Olay bazlı %80/%20 ayırma, hiperparametreler, erken durdurma |
| 2 dk | 7. Sonuçlar | Test MAE/RMSE/R² ve medyan taban çizgisi; gerçek `metrics.json` değerlerini kullanın |
| 4 dk | 8. Streamlit uygulaması | CSV yükleme, olay seçimi, tahmin çıktısı, indirilebilir sonuç; canlı uygulama akışı |
| 2 dk | 9. Sınırlılıklar ve sonuç | 2015–2019 verisi, risk etiketi ≠ çarpışma etiketi, tahminin güncellemelerle değişmesi |
| 1 dk | 10. Soru | Gelecek adım: daha yeni CDM verileri ve olay sıralı modeller |

### Sunumda özellikle vurgulayın

1. NASA'nın teknik değerlendirmesi de etiketli gerçek çarpışma verisinin bulunmadığını ve CDM risk değerlendirmesinin tek başına yeterli olmadığını belirtiyor.
2. Veri sızıntısını azaltmak için aynı yakın geçiş olayının CDM satırları farklı kümelere dağıtılmıyor.
3. Başarı ölçüsü, modelin final CDM skoruna ne kadar yaklaştığıdır; gerçek dünyadaki çarpışma olasılığı değildir.

## Kaynaklar

- ESA, [Collision Avoidance Challenge](https://kelvins.esa.int/collision-avoidance-challenge/)
- ESA, [veri tanımı ve sütun açıklamaları](https://kelvins.esa.int/collision-avoidance-challenge/data/)
- Streamlit, [uygulamayı Community Cloud'a dağıtma](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) ve [bağımlılıkları belirtme](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- NASA CARA, [AI/ML for Satellite Collision Avoidance (2025)](https://ntrs.nasa.gov/citations/20250002065)
- P. L. Pinto et al., [Towards Automated Satellite Conjunction Management](https://arxiv.org/abs/2008.03069)

## Proje dosyaları

- `prepare_data.py`: ESA eğitim verisini indirir ve açar.
- `train_model.py`: olay tablosunu üretir, MLP'yi eğitir, metrikleri ve modeli kaydeder.
- `app.py`: eğitilmiş modeli Streamlit ile çalıştırır.
- `ornek_cdm.csv`: arayüzde denemek için gerçek CDM kayıtlarından küçük bir olay örneği.
- `models/metrics.json`: yeniden eğitimden sonra oluşan performans özeti.
