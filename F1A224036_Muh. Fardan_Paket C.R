library(rpart)
library(cluster)
# 1. DATA COLLECTION
# Mengambil data langsung dari GitHub
profil <- read.csv("https://raw.githubusercontent.com/irzal/dataset-kuliah/refs/heads/main/profil_belajar_siswa.csv")
nilai <- read.csv("https://raw.githubusercontent.com/irzal/dataset-kuliah/refs/heads/main/nilai_siswa.csv")
advertising <- read.csv("https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Advertising.csv")

head(profil)
head(nilai)
head(advertising)

dim(profil)
names(profil)
str(profil)
summary(profil)

dim(nilai)
names(nilai)
str(nilai)
summary(nilai)

dim(advertising)
names(advertising)
str(advertising)
summary(advertising)


# 2. DATA CLEANING DAN FEATURE ENGINEERING
colSums(is.na(profil))
colSums(is.na(nilai))
colSums(is.na(advertising))

sum(duplicated(profil))
sum(duplicated(nilai))
sum(duplicated(advertising))

profil <- profil[!duplicated(profil), ]
nilai <- nilai[!duplicated(nilai), ]
advertising <- advertising[!duplicated(advertising), ]

profil$Kehadiran_Persen[
  profil$Kehadiran_Persen < 0 |
  profil$Kehadiran_Persen > 100
] <- NA

profil$Jam_Belajar_Per_Minggu[
  profil$Jam_Belajar_Per_Minggu < 0 |
  profil$Jam_Belajar_Per_Minggu > 168
] <- NA

profil <- na.omit(profil)
nilai <- na.omit(nilai)
advertising <- na.omit(advertising)

profil$Jenis_Kelamin <- as.factor(profil$Jenis_Kelamin)
profil$Kelas <- as.factor(profil$Kelas)
profil$Ikut_Bimbel <- as.factor(profil$Ikut_Bimbel)
profil$Akses_Internet_Rumah <- as.factor(profil$Akses_Internet_Rumah)
profil$Status_Smt2 <- as.factor(profil$Status_Smt2)

profil$Kategori_Jam_Belajar <- ifelse(
  profil$Jam_Belajar_Per_Minggu >= 8,
  "Tinggi", "Rendah"
)

profil$Kategori_Kehadiran <- ifelse(
  profil$Kehadiran_Persen >= 85,
  "Tinggi", "Rendah"
)

profil$Kategori_Jam_Belajar <- as.factor(profil$Kategori_Jam_Belajar)
profil$Kategori_Kehadiran <- as.factor(profil$Kategori_Kehadiran)

# Memeriksa outlier menggunakan boxplot
boxplot(profil$Jam_Belajar_Per_Minggu,
        main = "Outlier Jam Belajar")
boxplot(profil$Kehadiran_Persen,
        main = "Outlier Kehadiran")
boxplot(advertising$Sales,
        main = "Outlier Sales")

# 3. MENGGABUNGKAN DATA PROFIL DAN NILAI
# Mengambil data nilai semester 1
nilai_smt1 <- subset(nilai, Semester == 1)

# Menghitung rata-rata nilai berdasarkan NIS
nilai_rata <- aggregate(
  Nilai_Akhir ~ NIS,
  data = nilai_smt1,
  FUN = mean
)

# Mengubah nama kolom
names(nilai_rata)[2] <- "Rata_Nilai_Smt1"

# Menggabungkan data menggunakan NIS
student_integrated <- merge(
  profil,
  nilai_rata,
  by = "NIS"
)

head(student_integrated)
str(student_integrated)

# Menyimpan data hasil cleaning dan integrasi
if (!dir.exists("Output_UPRAK")) {
  dir.create("Output_UPRAK")
}

write.csv(student_integrated,
          "Output_UPRAK/student_integrated.csv",
          row.names = FALSE)

write.csv(advertising,
          "Output_UPRAK/advertising_cleaned.csv",
          row.names = FALSE)


# 4. SUPERVISED LEARNING - KLASIFIKASI
# Memilih variabel yang digunakan
data_model <- student_integrated[, c(
  "Jenis_Kelamin",
  "Kelas",
  "Kehadiran_Persen",
  "Jam_Belajar_Per_Minggu",
  "Ikut_Bimbel",
  "Akses_Internet_Rumah",
  "Rata_Tugas_Smt1",
  "Rata_UTS_Smt1",
  "Rata_Akhir_Smt1",
  "Rata_Nilai_Smt1",
  "Kategori_Jam_Belajar",
  "Kategori_Kehadiran",
  "Status_Smt2"
)]

# Membagi data training dan testing 80:20
set.seed(123)

jumlah_data <- nrow(data_model)
indeks_train <- sample(
  1:jumlah_data,
  size = 0.8 * jumlah_data
)

data_train <- data_model[indeks_train, ]
data_test <- data_model[-indeks_train, ]

nrow(data_train)
nrow(data_test)

# Menggunakan Decision Tree
model_klasifikasi <- rpart(
  Status_Smt2 ~ .,
  data = data_train,
  method = "class"
)
print(model_klasifikasi)

prediksi <- predict(
  model_klasifikasi,
  data_test,
  type = "class"
)

conf_matrix <- table(
  Aktual = data_test$Status_Smt2,
  Prediksi = prediksi
)

print(conf_matrix)

accuracy <- sum(diag(conf_matrix)) / sum(conf_matrix)

precision <- c()
recall <- c()
f1 <- c()

for (i in 1:nrow(conf_matrix)) {

  TP <- conf_matrix[i, i]
  FP <- sum(conf_matrix[, i]) - TP
  FN <- sum(conf_matrix[i, ]) - TP

  p <- TP / (TP + FP)
  r <- TP / (TP + FN)

  if (is.na(p)) p <- 0
  if (is.na(r)) r <- 0

  f <- 2 * p * r / (p + r)
  if (is.na(f)) f <- 0

  precision[i] <- p
  recall[i] <- r
  f1[i] <- f
}

precision_rata <- mean(precision)
recall_rata <- mean(recall)
f1_rata <- mean(f1)

hasil_klasifikasi <- data.frame(
  Accuracy = accuracy,
  Precision = precision_rata,
  Recall = recall_rata,
  F1_Score = f1_rata
)

print(hasil_klasifikasi)

hasil_prediksi <- data.frame(
  Aktual = data_test$Status_Smt2,
  Prediksi = prediksi
)

write.csv(hasil_prediksi,
          "Output_UPRAK/hasil_prediksi.csv",
          row.names = FALSE)

write.csv(hasil_klasifikasi,
          "Output_UPRAK/hasil_klasifikasi.csv",
          row.names = FALSE)

write.csv(as.data.frame.matrix(conf_matrix),
          "Output_UPRAK/Matriks_klasifikasi.csv")


# 5. SUPERVISED LEARNING - REGRESI
set.seed(123)

jumlah_regresi <- nrow(advertising)
indeks_regresi <- sample(
  1:jumlah_regresi,
  size = 0.8 * jumlah_regresi
)

train_regresi <- advertising[indeks_regresi, ]
test_regresi <- advertising[-indeks_regresi, ]

# Membuat model regresi linear berganda
model_regresi <- lm(
  Sales ~ TV + Radio + Newspaper,
  data = train_regresi
)
summary(model_regresi)

prediksi_sales <- predict(
  model_regresi,
  newdata = test_regresi
)

MAE <- mean(abs(test_regresi$Sales - prediksi_sales))
RMSE <- sqrt(mean((test_regresi$Sales - prediksi_sales)^2))
SS_res <- sum((test_regresi$Sales - prediksi_sales)^2)
SS_tot <- sum((test_regresi$Sales - mean(test_regresi$Sales))^2)
R2 <- 1 - (SS_res / SS_tot)

hasil_regresi <- data.frame(
  MAE = MAE,
  RMSE = RMSE,
  R_Squared = R2
)

print(hasil_regresi)

write.csv(hasil_regresi,
          "Output_UPRAK/hasil_regresi.csv",
          row.names = FALSE)

png("Output_UPRAK/Plot_regresi.png")
plot(
  test_regresi$Sales,
  prediksi_sales,
  main = "Aktual dan Prediksi Sales",
  xlab = "Sales Aktual",
  ylab = "Sales Prediksi",
  pch = 19
)
abline(0, 1, col = "red")
dev.off()

# 6. UNSUPERVISED LEARNING - CLUSTERING
# Memilih variabel numerik untuk clustering
data_cluster <- student_integrated[, c(
  "Kehadiran_Persen",
  "Jam_Belajar_Per_Minggu",
  "Rata_Tugas_Smt1",
  "Rata_UTS_Smt1",
  "Rata_Akhir_Smt1",
  "Rata_Nilai_Smt1"
)]

# Membagi data 80:20
set.seed(123)

jumlah_cluster <- nrow(data_cluster)
indeks_cluster <- sample(
  1:jumlah_cluster,
  size = 0.8 * jumlah_cluster
)

train_cluster <- data_cluster[indeks_cluster, ]
test_cluster <- data_cluster[-indeks_cluster, ]

# Standardisasi data
train_scaled <- scale(train_cluster)
head(train_scaled)

# Menghitung jarak Euclidean
jarak_euclidean <- dist(
  train_scaled,
  method = "euclidean"
)

# Menentukan jumlah cluster dengan Elbow Method
wss <- c()

for (k in 1:10) {

  model <- kmeans(
    train_scaled,
    centers = k,
    nstart = 25
  )

  wss[k] <- model$tot.withinss
}

# Membuat grafik Elbow
png("Output_UPRAK/grafik_elbow.png")
plot(
  1:10,
  wss,
  type = "b",
  main = "Elbow Method",
  xlab = "Jumlah Cluster",
  ylab = "WSS"
)
dev.off()

# Membuat model K-Means dengan 3 cluster
set.seed(123)

model_kmeans <- kmeans(
  train_scaled,
  centers = 3,
  nstart = 25
)
print(model_kmeans)

# Menghitung WSS
model_kmeans$tot.withinss

sil_kmeans <- silhouette(
  model_kmeans$cluster,
  jarak_euclidean
)

mean(sil_kmeans[, "sil_width"])

# Menambahkan hasil cluster ke data
hasil_kmeans <- train_cluster
hasil_kmeans$Cluster_KMeans <- model_kmeans$cluster


# 7. HIERARCHICAL CLUSTERING

# Membuat model Hierarchical Clustering
model_hc <- hclust(
  jarak_euclidean,
  method = "complete"
)

# Membuat dendrogram
plot(
  model_hc,
  main = "Dendrogram Hierarchical Clustering",
  xlab = "Data",
  ylab = "Jarak",
  sub = "",
  hang = -1
)

# Membentuk 3 cluster
cluster_hc <- cutree(
  model_hc,
  k = 3
)

# Menghitung Silhouette Score
sil_hc <- silhouette(
  cluster_hc,
  jarak_euclidean
)

mean(sil_hc[, "sil_width"])

# Menambahkan hasil cluster ke data
hasil_hc <- train_cluster
hasil_hc$Cluster_Hierarchical <- cluster_hc


# 8. MEMBANDINGKAN HASIL CLUSTERING
perbandingan <- data.frame(
  Metode = c("K-Means", "Hierarchical"),
  Silhouette = c(
    mean(sil_kmeans[, "sil_width"]),
    mean(sil_hc[, "sil_width"])
  )
)

print(perbandingan)

# Menggabungkan hasil kedua metode
student_clustered <- data.frame(
  student_integrated[indeks_cluster, c("NIS", "Status_Smt2")],
  Cluster_KMeans = model_kmeans$cluster,
  Cluster_Hierarchical = cluster_hc
)

head(student_clustered)

# Menyimpan hasil clustering
write.csv(student_clustered,
          "Output_Uprak/Klasifikasi Siswa.csv",
          row.names = FALSE)

write.csv(perbandingan,
          "Output_Uprak/Perbandingan_Kluster.csv",
          row.names = FALSE)
