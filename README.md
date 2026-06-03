# PSO Tabanlı Kalp Hastalığı Tahmini

Bu proje, Optimizasyon Dersi kapsamında hazırlanmıştır. Çalışmada kalp hastalığı tahmini için Parçacık Sürü Optimizasyonu (PSO) tabanlı özellik seçimi yöntemi uygulanmıştır.

## Projenin Amacı

Bu çalışmanın amacı, UCI Heart Disease veri seti kullanılarak kalp hastalığı var/yok tahmini yapmak ve PSO algoritması ile en uygun özellik alt kümesini belirlemektir. Seçilen özellikler SVM sınıflandırıcısı ile test edilmiştir.

## Kullanılan Yöntemler

* Parçacık Sürü Optimizasyonu (PSO)
* Özellik seçimi
* Destek Vektör Makineleri (SVM)
* Sınıflandırma performans analizi

## Kullanılan Kütüphaneler

* pandas
* numpy
* matplotlib
* scikit-learn

## Dosya Yapısı

```text
PSO-Heart-Disease-Prediction/
│
├── pso_kalp_hastaligi_tahmini.py
├── requirements_pso_kalp.txt
├── heart.csv
├── README.md
```

## Çalıştırma

Gerekli kütüphaneleri kurmak için:

```bash
pip install -r requirements_pso_kalp.txt
```

Programı çalıştırmak için:

```bash
python pso_kalp_hastaligi_tahmini.py
```

## Çıktılar

Kod çalıştırıldığında aşağıdaki çıktılar oluşturulur:

* PSO yakınsama grafiği
* Doğruluk karşılaştırma grafiği
* Seçilen özellik sayısı grafiği
* Confusion matrix
* Sonuç özeti

## Sonuç

PSO algoritması, kalp hastalığı tahmini için kullanılan özellikler arasından en uygun alt kümeyi seçmek amacıyla uygulanmıştır. Böylece modelin daha sade hale getirilmesi ve sınıflandırma performansının incelenmesi hedeflenmiştir.

## Yazar

Mustafa Samet Kara
Elektrik-Elektronik Mühendisliği
Kırıkkale Üniversitesi
