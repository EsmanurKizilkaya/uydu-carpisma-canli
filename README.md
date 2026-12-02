# Uydu Yakın Geçiş Risk Analizi

## Türkçe

### Proje Hakkında

Uydu Yakın Geçiş Risk Analizi, ESA'nın Collision Avoidance Challenge kapsamında yayımladığı Çarpışma Verisi Mesajı (CDM) kayıtlarını kullanarak yakın geçiş olaylarının risk skorunu tahmin eden bir Streamlit uygulamasıdır. Uygulama, TCA'ya (en yakın yaklaşım zamanı) en az iki gün kalan son CDM kaydını girdi olarak alır ve olayın son CDM'sinde raporlanan risk skorunu tahmin eder.

### Özellikler

- ESA Kelvins biçimindeki CDM CSV dosyalarını yükleme
- Tek veya birden fazla yakın geçiş olayı için tahmin üretme
- Her olay için uygun erken CDM kaydını otomatik seçme
- Tahmin edilen log₁₀ risk skorunu ve görsel risk seviyesini gösterme
- Sonuçları CSV dosyası olarak indirme
- ESA eğitim verisiyle modeli yeniden eğitme

### Veri ve Model

Model, [ESA Kelvins Collision Avoidance Challenge](https://kelvins.esa.int/collision-avoidance-challenge/) kapsamında yayımlanan 2015–2019 CDM verileriyle eğitilir. Aynı olaya ait CDM kayıtlarının farklı veri kümelerine dağılmasını önlemek için eğitim ve test ayrımı olay kimliğine göre yapılır.

Tahmin modeli, eksik değerleri medyanla tamamlayan ve girdileri standartlaştıran bir işlem hattı içindeki iki gizli katmanlı (64 ve 32 nöron) MLP regresyon modelidir.

> **Önemli:** Uygulama gerçekleşmiş bir çarpışmayı veya çarpışma olasılığını tahmin etmez. Tahmin edilen değer, CDM verisinde raporlanan log₁₀ risk skorudur; operasyonel çarpışma önleme kararlarında tek başına kullanılmamalıdır.

### Gereksinimler

- Python 3.10 veya üzeri
- Bağımlılıklar için `requirements.txt`

### Kurulum ve Çalıştırma

PowerShell'de depo klasörüne gidip aşağıdaki komutları çalıştırın:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Depoda bulunan `models/risk_mlp.joblib` eğitilmiş modeli kullanmak için yeterlidir. Modeli yeniden eğitmek isterseniz önce eğitim verisini indirin ve ardından eğitim betiğini çalıştırın:

```powershell
python prepare_data.py
python train_model.py
```

`prepare_data.py`, ESA Kelvins eğitim arşivini (yaklaşık 220 MB) `data/` klasörüne indirip `train_data.csv` dosyasını çıkarır. `train_model.py` modeli `models/risk_mlp.joblib` konumuna kaydeder.

### Kullanım

1. Uygulamayı başlatın ve ESA Kelvins biçimindeki CDM CSV dosyanızı yükleyin.
2. CSV'de `time_to_tca` sütunu bulunmalıdır. Birden fazla olay içeren dosyalar için `event_id` sütunu da gereklidir; tek olay içeren dosyada bu sütun isteğe bağlıdır.
3. Uygulama, TCA'ya en az iki gün kalan en son CDM kaydını her olay için seçer ve tahmin sonuçlarını gösterir.
4. Sonuçları **Sonuçları CSV indir** düğmesiyle dışa aktarabilirsiniz.

Arayüzü denemek için depodaki `ornek_cdm.csv` ve `ornek_cdm_2.csv`–`ornek_cdm_6.csv` dosyalarını kullanabilirsiniz.

### Proje Dosyaları

- `app.py` — Streamlit uygulaması ve tahmin arayüzü
- `prepare_data.py` — ESA eğitim verisini indirme ve çıkarma betiği
- `train_model.py` — Veri hazırlama, model eğitimi ve değerlendirme betiği
- `models/risk_mlp.joblib` — Eğitilmiş model ve model bilgileri
- `ornek_cdm*.csv` — Uygulamada kullanılabilecek örnek CDM kayıtları
- `requirements.txt` — Python bağımlılıkları

### Veri Kaynağı

- [ESA Kelvins — Collision Avoidance Challenge](https://kelvins.esa.int/collision-avoidance-challenge/)

EsmanurKizilkaya

---

## English

### About

Satellite Close-Approach Risk Analysis is a Streamlit application that estimates the risk score of satellite close-approach events using Collision Data Message (CDM) records published for the ESA Collision Avoidance Challenge. It uses the latest CDM available at least two days before the time of closest approach (TCA) and estimates the risk score reported in the event's final CDM.

### Features

- Upload CDM CSV files in the ESA Kelvins format
- Generate estimates for one or multiple close-approach events
- Automatically select an eligible early CDM record for each event
- Display the estimated log₁₀ risk score and a visual risk level
- Download results as a CSV file
- Retrain the model using ESA training data

### Data and Model

The model is trained on 2015–2019 CDM data published for the [ESA Kelvins Collision Avoidance Challenge](https://kelvins.esa.int/collision-avoidance-challenge/). Training and test sets are split by event ID to keep records from the same event together.

The estimator is an MLP regressor with two hidden layers (64 and 32 neurons), in a pipeline that imputes missing values with the median and standardizes input features.

> **Important:** The application does not predict whether a collision will occur or estimate a guaranteed collision probability. It estimates the log₁₀ risk score reported in CDM data and should not be used on its own for operational collision-avoidance decisions.

### Requirements

- Python 3.10 or later
- Dependencies listed in `requirements.txt`

### Setup and Run

From the repository directory, run the following commands in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The bundled `models/risk_mlp.joblib` file contains the trained model required to run the application. To retrain the model, first download the training data and then run the training script:

```powershell
python prepare_data.py
python train_model.py
```

`prepare_data.py` downloads the ESA Kelvins training archive (approximately 220 MB) into the `data/` directory and extracts `train_data.csv`. `train_model.py` saves the model to `models/risk_mlp.joblib`.

### Usage

1. Start the application and upload a CDM CSV file in the ESA Kelvins format.
2. The CSV must include a `time_to_tca` column. Files containing multiple events also require an `event_id` column; it is optional for a single event.
3. For each event, the application selects the latest CDM with at least two days remaining until TCA and displays the estimate.
4. Export the results using the **Download results as CSV** button.

Use `ornek_cdm.csv` or `ornek_cdm_2.csv`–`ornek_cdm_6.csv` in the repository to try the interface.

### Project Files

- `app.py` — Streamlit application and prediction interface
- `prepare_data.py` — Script to download and extract ESA training data
- `train_model.py` — Data preparation, model training, and evaluation script
- `models/risk_mlp.joblib` — Trained model and model metadata
- `ornek_cdm*.csv` — Sample CDM records for the application
- `requirements.txt` — Python dependencies

### Data Source

- [ESA Kelvins — Collision Avoidance Challenge](https://kelvins.esa.int/collision-avoidance-challenge/)

EsmanurKizilkaya
