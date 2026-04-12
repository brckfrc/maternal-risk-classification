# Maternal Health Risk Classification Using Five Machine Learning Algorithms

## 1. Amaç
Bu projenin amacı, gebelik sürecindeki yaş, kan basıncı, kan şekeri gibi klinik ölçümleri kullanarak anne sağlığı risk seviyesini (low risk, mid risk, high risk) sınıflandıran makine öğrenmesi modelleri geliştirmek ve karşılaştırmaktır.

## 2. Veri Seti Tanımı ve Keşifsel Analiz (EDA)
Çalışmada UCI Machine Learning Repository'den alınan "Maternal Health Risk" veri seti kullanılmıştır. Veri setinde 1014 hastaya ait 6 klinik özellik (Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate) ve hedef değişken olarak `RiskLevel` bulunmaktadır.

Keşifsel veri analizi aşamasında, hasta özelliklerinin birbiriyle olan ilişkisi incelenmiştir. Özellikle **SystolicBP ve DiastolicBP arasında belirgin düzeyde yüksek (%79)** pozitif bir korelasyon saptanmıştır. Ayrıca kan şekeri (BS) seviyesinin artmasının, hastalık riskini yüksek kategoriye taşıyan en belirgin klinik sinyallerden biri olduğu gözlemlenmiştir.

![Sınıf Dağılımı](../outputs/class_distribution.png)  
![Korelasyon Matrisi](../outputs/correlation_matrix.png)

## 3. Metodoloji
Veri hazırlama aşamasında hedef değişken `LabelEncoder` ile sayısal formata çevrilmiş ve veriler %80 eğitim, %20 test olacak şekilde katmanlı (stratified) olarak ayrılmıştır. 

**Model Kurulumunda Veri Sızıntısının (Data Leakage) Önlenmesi:**  
Değişkenlerin ölçeklendirilmesi sırasında en sık yapılan hatalardan biri olan veri sızıntısını sıfıra indirmek adına, Scikit-Learn `Pipeline` yapısı kullanılmıştır. `StandardScaler` nesnesi **sadece eğitim setine (fit)** uyarlanmış, test setine sadece dönüşüm (transform) işlemi uygulanmıştır. Çalışmada 5 farklı algoritma değerlendirilmiştir:
- Doğrusal ve Mesafe Tabanlı Modeller: Logistic Regression (LR), K-Nearest Neighbors (KNN), Support Vector Machine (SVM)
- Ağaç Tabanlı Modeller: Decision Tree (DT), Random Forest (RF)

## 4. Değerlendirme Metrikleri
Model performansları Accuracy, Precision, Recall ve F1-Score metrikleriyle değerlendirilmiştir. Sınıf dengesizliğini dikkate almak için birincil metrik olarak "Macro F1-Score" kullanılmıştır.

## 5. Results and Discussion (Sonuçlar ve Tartışma)

### 5.1. Overall model comparison (Genel Model Karşılaştırması)
Aşağıdaki tabloda her bir modelin varsayılan (default) hiperparametrelerle test seti üzerinde gösterdiği performans metrikleri detaylı olarak sunulmuştur. Tüm algoritmalar Macro F1 skoruna göre büyükten küçüğe doğru sıralanmıştır:

| Rank | Model | Accuracy | Precision | Recall | F1 (Macro) |
|---|---|---|---|---|---|
| 1 | **Random Forest** | 0.8621 | 0.8729 | 0.8711 | **0.8698** |
| 2 | Decision Tree | 0.8424 | 0.8611 | 0.8536 | 0.8518 |
| 3 | Support Vector Machine | 0.7241 | 0.7640 | 0.7206 | 0.7185 |
| 4 | K-Nearest Neighbors | 0.6700 | 0.6925 | 0.6695 | 0.6775 |
| 5 | Logistic Regression | 0.6207 | 0.6202 | 0.6202 | 0.6101 |

En yüksek başarıyı **Random Forest** elde ederken, en düşük performans **Logistic Regression** modelinde görülmüştür.

### 5.2. Tree-based vs. linear/non-linear interpretation
Ağaç tabanlı modellerin doğrusal modellere göre büyük bir farkla (%25'e varan F1 farkı) üstünlük kurması, risk seviyesi ile klinik değişkenler arasındaki ilişkinin tam doğrusal değil, daha çok doğrusal olmayan ve eşik benzeri (threshold-like) bir yapıya sahip olabileceğini düşündürmektedir. Random Forest modelinin hem test hem de cross-validation sonuçlarında en iyi performansı vermesi, bu veri setinde doğrusal olmayan karar sınırlarının daha uygun olabileceğini desteklemektedir.

### 5.3. Confusion matrix analysis
![Confusion Matrix](../outputs/confusion_matrix.png)
En iyi model olan Random Forest'ın karmaşıklık matrisine (confusion matrix) bakıldığında; "high risk" grubunun özellik uzayında daha ayırt edici bir örüntü sergileyebildiği; buna karşılık "low risk" ve "mid risk" gruplarının birbirleriyle daha fazla örtüştüğü gözlemlenmiştir. Ortaya çıkan karışıklıkların (örneğin 16 adet low risk hastasının mid risk olarak tahmin edilmesi), ağırlıklı olarak klinik sınır vakalarında gerçekleştiği düşünülmektedir.

### 5.4. Cross-validation stability
Çapraz doğrulama (cross-validation) sonuçları, test kümesi sonuçlarıyla tutarlı bulunmuştur. Random Forest modeli en yüksek ortalama macro F1 skorunu (0.829) elde ederken, üst düzey modeller arasında en düşük değişkenlik (standart sapma: 0.013) değerlerinden birini göstermiştir. Bu da modelin yalnızca yüksek performanslı değil, aynı zamanda istikrarlı olduğunu göstermektedir.

### 5.5. Hyperparameter tuning as an additional experiment
Ek bir analiz (additional experiment) olarak `GridSearchCV` kullanılarak hiperparametre optimizasyonu incelenmiştir. Tüm modeller arasında parametre ayarından en çok KNN modeli fayda sağlamış ve Macro F1 puanında 0.161'lik güçlü bir yükseliş (0.6775 -> 0.8382) gözlemlenmiştir. Ağaç tabanlı modeller ise optimizasyondan önemli bir fayda sağlamamıştır, bu durum varsayılan ayarların bu veri seti için zaten oldukça uygun olduğunu göstermektedir.

![Model Karşılaştırması](../outputs/model_comparison.png)

### 5.6. Limitations and duplicate-based robustness check
Ek bir sağlamlık kontrolü (robustness check) olarak, veri setindeki exact duplicate kayıtlar kaldırılarak modeller yeniden değerlendirilmiştir. Özellikle ağaç tabanlı algoritmaların performansında belirgin bir düşüş gözlemlenmiştir. Bu durum, tekrar eden gözlemlerin rastgele eğitim-test ayrımında performansı olduğundan daha yüksek (overly optimistic estimation) gösterebileceğini ve gerçek dünyadaki genelleme başarısının daha sınırlı olabileceğini düşündürmektedir. Çalışmada uygulanan 5 farklı yaklaşım sınıflandırma başarısı verse de, sınırlı ve tekrarlı gözlem barındıran klinik verilerin yorumlanmasında daha temkinli olmak gerektiği sonucuna varılmıştır.

### 5.7. Feature importance analysis (Özellik Önemi)
![Feature Importance](../outputs/feature_importance.png)
En başarılı model olan Random Forest'ın risk seviyesini belirlerken klinik özelliklere ne kadar ağırlık verdiği (feature importance) analiz edilmiştir. Elde edilen grafiğe göre, anne sağlığı riskini belirlemede açık ara **en önemli faktörün Kan Şekeri (BS)** olduğu saptanmıştır. Bunu sırasıyla Sistolik Tansiyon (SystolicBP) ve Yaş (Age) faktörleri takip etmektedir. Bu bulgu, diyabetik veya pre-diyabetik göstergelerin gebelik risk profillemesindeki kritik rolünü doğrulamaktadır.

## 6. Sonuç
Bu çalışmada Maternal Health Risk veri setinde uygulanan 5 farklı algoritmanın performansı karşılaştırılmıştır. Makine öğrenmesi pipeline'ları özenle inşa edilerek "data leakage" senaryolarından kaçınılmıştır. Sonuçlar, doğrusal olmayan karar ağaçlarının (Random Forest) klinik veride üstün ve istikrarlı performans gösterdiğini kanıtlamaktadır. Bununla birlikte, toplanan hasta verilerinin bağımsız seanslık ziyaretlerden mi yoksa IoT tabanlı sürekli izleme cihazlarından mı geldiği gibi bağlamsal gerçeklikler, modelin gerçek dünyadaki genellenebilirliğini doğrudan etkileyecektir. Optimizasyon bulguları ve duplicate analizleriyle birleştiğinde çalışma; salt performans maksimizasyonunu aşarak, makine öğrenmesi algoritmalarının veri karakteristiğine karşı gösterdiği hassasiyetleri sergileyen kapsamlı bir klinik modelleme deneyimi sunmaktadır.
