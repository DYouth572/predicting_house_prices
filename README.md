# Dự đoán giá bất động sản Việt Nam bằng Machine Learning

Dự án xây dựng và so sánh nhiều mô hình học máy để dự đoán giá bất động sản nhà ở tại Việt Nam, tập trung vào dữ liệu nhà đất tại Hà Nội. Bộ mã nguồn bao gồm các notebook tiền xử lý dữ liệu, huấn luyện mô hình hồi quy và đánh giá sai số theo phân khúc bất động sản, khu vực và quận/phường.

## Mục tiêu dự án

- Làm sạch dữ liệu bất động sản từ bộ dữ liệu thô.
- Chuẩn hóa các biến định lượng như diện tích, số tầng, số phòng ngủ và giá theo mét vuông.
- Tạo biến mục tiêu `Total_Price_Billion`, thể hiện tổng giá trị bất động sản theo đơn vị tỷ đồng.
- Huấn luyện và đánh giá các mô hình hồi quy:
  - Linear Regression
  - Random Forest
  - XGBoost
  - CatBoost
- So sánh hiệu quả dự đoán bằng các chỉ số MAE, RMSE, R2 và MAPE.
- Phân tích sai số theo loại hình nhà ở, khu vực nội thành/ngoại thành và quận.

## Cấu trúc thư mục

```text
mlineconomicfinance/
├── Codes/
│   ├── Catboost.ipynb
│   ├── Linear_Regression.ipynb
│   ├── Random_Forest.ipynb
│   └── XGBoost.ipynb
├── Datasets/
│   ├── VN_housing_dataset.csv
│   └── final.csv
├── Slide/
│   └── Nhóm 1 - Dự đoán giá BĐS.pdf
└── README.md
```

## Dữ liệu

### `Datasets/VN_housing_dataset.csv`

Đây là bộ dữ liệu gốc, gồm 82.496 bản ghi. Một số cột chính:

| Cột | Ý nghĩa |
| --- | --- |
| `Ngày` | Ngày đăng tin |
| `Địa chỉ` | Địa chỉ bất động sản |
| `Quận` | Quận/huyện |
| `Huyện` | Phường/xã trong dữ liệu gốc |
| `Loại hình nhà ở` | Nhà ngõ, nhà mặt phố, nhà riêng... |
| `Giấy tờ pháp lý` | Tình trạng pháp lý |
| `Số tầng` | Số tầng của bất động sản |
| `Số phòng ngủ` | Số phòng ngủ |
| `Diện tích` | Diện tích, ban đầu ở dạng chuỗi có đơn vị |
| `Dài`, `Rộng` | Kích thước chiều dài/rộng nếu có |
| `Giá/m2` | Giá theo mét vuông, ban đầu ở dạng chuỗi |

### `Datasets/final.csv`

Đây là bộ dữ liệu đã xử lý, gồm 66.533 bản ghi. File này được dùng trực tiếp trong notebook XGBoost và có thể dùng làm đầu vào chuẩn cho các mô hình khác.

Các cột chính:

| Cột | Ý nghĩa |
| --- | --- |
| `Địa chỉ` | Địa chỉ đã chuẩn hóa |
| `Quận` | Quận |
| `Phường` | Phường |
| `Loại hình nhà ở` | Phân khúc bất động sản |
| `Giấy tờ pháp lý` | Tình trạng pháp lý, có xử lý giá trị thiếu |
| `Số tầng` | Số tầng dạng số |
| `Số phòng ngủ` | Số phòng ngủ dạng số |
| `Diện tích` | Diện tích dạng số, đơn vị m2 |
| `Giá (tỷ đồng/m2)` | Giá theo m2, quy đổi sang tỷ đồng/m2 |
| `Thành phố` | Thành phố |
| `Total_Price_Billion` | Tổng giá trị bất động sản, đơn vị tỷ đồng |

Biến mục tiêu chính của bài toán là:

```text
Total_Price_Billion = Diện tích * Giá (tỷ đồng/m2)
```

## Quy trình xử lý

Các notebook triển khai quy trình tổng quát như sau:

1. Đọc dữ liệu bất động sản.
2. Loại bỏ các cột ít dùng hoặc không phù hợp cho mô hình như ngày đăng, chiều dài, chiều rộng và chỉ mục thừa.
3. Xóa bản ghi trùng lặp.
4. Làm sạch dữ liệu dạng chuỗi có đơn vị, ví dụ `46 m²`, `5 phòng`, `86,96 triệu/m²`.
5. Chuẩn hóa dữ liệu số và dữ liệu phân loại.
6. Xử lý giá trị thiếu, ví dụ điền `Không rõ` cho tình trạng pháp lý.
7. Tạo biến tổng giá trị bất động sản theo tỷ đồng.
8. Chia tập train/test với tỷ lệ phổ biến 80/20 và `random_state=42`.
9. Huấn luyện mô hình hồi quy.
10. Đánh giá mô hình bằng MAE, RMSE, R2, MAPE.
11. Trực quan hóa kết quả dự đoán, feature importance và sai số theo từng nhóm.

## Mô hình

### Linear Regression

Notebook: `Codes/Linear_Regression.ipynb`

Mô hình tuyến tính được dùng làm baseline để đánh giá mức độ giải thích của các biến đầu vào. Notebook sử dụng pipeline tiền xử lý kết hợp với `LinearRegression` của scikit-learn.

Vai trò:

- Tạo mô hình nền để so sánh với các mô hình phi tuyến.
- Kiểm tra quan hệ tuyến tính giữa đặc trưng và tổng giá trị bất động sản.
- Đánh giá bằng MAE, RMSE và R2 trên tập train/test.

### Random Forest

Notebook: `Codes/Random_Forest.ipynb`

Random Forest được dùng để học các quan hệ phi tuyến giữa vị trí, diện tích, loại hình nhà ở và giá trị bất động sản. Notebook sử dụng `RandomForestRegressor` với pipeline tiền xử lý và one-hot encoding cho biến phân loại.

Các điểm chính:

- Sử dụng nhiều cây quyết định để giảm phương sai.
- Có đánh giá overfitting bằng cách so sánh train/test.
- Có phân tích sai số theo loại hình bất động sản và khu vực.

### XGBoost

Notebook: `Codes/XGBoost.ipynb`

XGBoost sử dụng `XGBRegressor` với objective `reg:squarederror`. Notebook làm việc với `final.csv`, one-hot encoding cho biến phân loại và có thử nghiệm thêm bộ tham số như `gamma`, `max_depth`, `min_child_weight` và `subsample`.

Các điểm chính:

- Dùng boosting để cải thiện năng lực dự đoán.
- Có tính R2, adjusted R2, MSE, RMSE, MAE và cross-validation R2.
- Có phân tích feature importance và sai số theo phân khúc/khu vực.

### CatBoost

Notebook: `Codes/Catboost.ipynb`

CatBoost được dùng vì phù hợp với dữ liệu có nhiều biến phân loại như quận, phường, loại hình nhà ở và giấy tờ pháp lý. Notebook dùng `CatBoostRegressor` và truyền trực tiếp danh sách categorical features.

Cấu hình chính trong notebook:

```text
iterations=600
learning_rate=0.05
depth=8
loss_function='RMSE'
eval_metric='RMSE'
random_seed=42
```

Các điểm chính:

- Không cần one-hot encoding thủ công cho biến phân loại.
- Có learning curve train/validation theo RMSE.
- Có phân tích feature importance.
- Có đánh giá sai số theo quận, khu vực và loại hình bất động sản.

## Tinh chỉnh mô hình

Việc tinh chỉnh được thực hiện theo hướng so sánh mô hình trên cùng tập train/test, ưu tiên giảm sai số dự đoán trên tập test và kiểm soát overfitting. Các chỉ số chính dùng để chọn mô hình là MAE, RMSE và R2, trong đó MAE/RMSE phản ánh trực tiếp mức lệch giá theo đơn vị tỷ đồng.

### Phương pháp tinh chỉnh chung

Quy trình tinh chỉnh khuyến nghị:

1. Giữ cố định cách chia dữ liệu với `test_size=0.2` và `random_state=42`.
2. Tiền xử lý dữ liệu nhất quán cho tất cả mô hình.
3. Huấn luyện mô hình baseline với bộ tham số mặc định hoặc tham số đơn giản.
4. Thử nhiều bộ siêu tham số theo từng nhóm.
5. So sánh kết quả train/test để phát hiện overfitting hoặc underfitting.
6. Chọn mô hình có MAE/RMSE thấp trên tập test, R2 cao và chênh lệch train/test không quá lớn.
7. Phân tích sai số theo phân khúc bất động sản và khu vực để đánh giá tính ổn định của mô hình.

Các phương pháp tinh chỉnh có thể áp dụng:

| Phương pháp | Cách dùng | Ưu điểm | Hạn chế |
| --- | --- | --- | --- |
| Manual tuning | Thử thủ công từng nhóm tham số dựa trên kết quả train/test | Dễ hiểu, phù hợp khi dữ liệu và số mô hình chưa quá lớn | Tốn thời gian, dễ bỏ sót tổ hợp tốt |
| Grid Search | Thử toàn bộ tổ hợp tham số trong một lưới định nghĩa trước | Có hệ thống, dễ tái lập | Chậm nếu lưới tham số lớn |
| Random Search | Lấy mẫu ngẫu nhiên các tổ hợp tham số | Nhanh hơn Grid Search khi không gian tham số lớn | Không đảm bảo thử hết tổ hợp |
| Cross-validation | Đánh giá mô hình trên nhiều fold | Kết quả ổn định hơn một lần chia train/test | Tốn thời gian hơn |
| Early stopping | Dừng huấn luyện khi validation score không cải thiện | Giảm overfitting, tiết kiệm thời gian | Cần tập validation hoặc eval set |

### Tinh chỉnh Linear Regression

Linear Regression chủ yếu đóng vai trò baseline, nên bản thân mô hình `LinearRegression` có ít siêu tham số quan trọng. Tinh chỉnh tập trung vào tiền xử lý dữ liệu và biến đầu vào.

Phương pháp tinh chỉnh:

- Chuẩn hóa biến số bằng `StandardScaler` nếu so sánh với các mô hình tuyến tính có regularization.
- Mã hóa biến phân loại bằng `OneHotEncoder`.
- Loại bỏ hoặc xử lý outlier trong giá, diện tích và tổng giá trị.
- Thử biến đổi log cho biến mục tiêu, ví dụ `log1p(Total_Price_Billion)`, nếu phân phối giá bị lệch mạnh.
- So sánh với các biến thể có regularization như Ridge, Lasso hoặc ElasticNet nếu muốn giảm ảnh hưởng của đa cộng tuyến.

Tham số/thiết lập nên thử:

| Nhóm | Giá trị gợi ý |
| --- | --- |
| Xử lý outlier | lọc theo quantile 0.5%-99.5% hoặc 1%-99% |
| Encoding | one-hot encoding cho quận, phường, loại hình nhà ở, pháp lý |
| Target transform | dùng hoặc không dùng `np.log1p(y)` |
| Regularization mở rộng | Ridge/Lasso với `alpha` từ 0.01 đến 100 |

Tiêu chí chọn:

- Dùng Linear Regression làm mốc so sánh.
- Nếu R2 thấp và MAE/RMSE cao, điều này cho thấy quan hệ trong dữ liệu không tuyến tính và cần mô hình mạnh hơn.

### Tinh chỉnh Random Forest

Random Forest có khả năng học quan hệ phi tuyến tốt hơn Linear Regression nhưng dễ overfit nếu cây quá sâu hoặc số mẫu ở lá quá nhỏ.

Notebook hiện sử dụng `RandomForestRegressor` với pipeline tiền xử lý, trong đó có các tham số như:

```text
n_estimators=300
max_depth=20
```

Phương pháp tinh chỉnh:

- Dùng manual tuning hoặc `GridSearchCV`/`RandomizedSearchCV`.
- Theo dõi chênh lệch R2 train và R2 test để phát hiện overfitting.
- Tăng `min_samples_leaf` và `min_samples_split` nếu mô hình học quá sát tập train.
- Giảm `max_depth` nếu R2 train rất cao nhưng R2 test thấp.
- Tăng `n_estimators` để kết quả ổn định hơn, nhưng cần cân bằng với thời gian chạy.

Lưới tham số gợi ý:

```python
param_grid = {
    "rf__n_estimators": [100, 300, 500],
    "rf__max_depth": [10, 15, 20, None],
    "rf__min_samples_split": [2, 5, 10],
    "rf__min_samples_leaf": [1, 2, 5],
    "rf__max_features": ["sqrt", "log2", None]
}
```

Tiêu chí chọn:

- MAE/RMSE trên test thấp.
- R2 test cao.
- Khoảng cách train/test không quá lớn.
- Sai số theo từng phân khúc không bị lệch mạnh ở một nhóm cụ thể.

### Tinh chỉnh XGBoost

XGBoost là mô hình boosting mạnh, phù hợp với dữ liệu bảng và thường cho kết quả tốt nếu được tinh chỉnh đúng. Notebook hiện đã có thử nghiệm bộ tham số:

```text
gamma=0.5
max_depth=4
min_child_weight=10
subsample=0.6
objective="reg:squarederror"
random_state=42
```

Phương pháp tinh chỉnh:

- Bắt đầu với mô hình mặc định để lấy baseline.
- Giảm `max_depth` và tăng `min_child_weight` để hạn chế overfitting.
- Dùng `subsample` và `colsample_bytree` để tăng tính tổng quát.
- Tinh chỉnh `learning_rate` đi kèm với `n_estimators`: learning rate thấp thường cần nhiều cây hơn.
- Dùng cross-validation hoặc validation set để chọn bộ tham số ổn định.

Lưới tham số gợi ý:

```python
param_grid = {
    "n_estimators": [300, 500, 800],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [3, 4, 5, 6],
    "min_child_weight": [1, 5, 10],
    "gamma": [0, 0.1, 0.5, 1],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_alpha": [0, 0.1, 1],
    "reg_lambda": [1, 5, 10]
}
```

Tiêu chí chọn:

- Ưu tiên bộ tham số có RMSE test thấp và R2 test cao.
- Nếu train score cao nhưng test score giảm mạnh, cần giảm độ phức tạp bằng `max_depth`, `gamma`, `min_child_weight`, `subsample` hoặc regularization.
- Có thể dùng `cross_val_score(..., scoring="r2", cv=5)` để kiểm tra độ ổn định.

### Tinh chỉnh CatBoost

CatBoost phù hợp nhất khi dữ liệu có nhiều biến phân loại vì mô hình xử lý categorical features trực tiếp. Notebook hiện sử dụng cấu hình:

```text
iterations=600
learning_rate=0.05
depth=8
l2_leaf_reg=5
loss_function='RMSE'
eval_metric='RMSE'
random_seed=42
```

Phương pháp tinh chỉnh:

- Truyền đúng danh sách categorical features thay vì one-hot encoding thủ công.
- Dùng validation set và theo dõi learning curve RMSE.
- Tăng `iterations` khi `learning_rate` thấp.
- Giảm `depth` hoặc tăng `l2_leaf_reg` nếu mô hình overfit.
- Dùng early stopping để dừng khi validation RMSE không còn cải thiện.

Lưới tham số gợi ý:

```python
param_grid = {
    "iterations": [300, 600, 1000],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "depth": [4, 6, 8, 10],
    "l2_leaf_reg": [1, 3, 5, 10],
    "bagging_temperature": [0, 0.5, 1],
    "random_strength": [0, 1, 5]
}
```

Ví dụ dùng early stopping:

```python
cat_model = CatBoostRegressor(
    iterations=1000,
    learning_rate=0.05,
    depth=8,
    l2_leaf_reg=5,
    loss_function="RMSE",
    eval_metric="RMSE",
    random_seed=42,
    verbose=False
)

cat_model.fit(
    X_train,
    y_train,
    cat_features=cat_features_idx,
    eval_set=(X_test, y_test),
    early_stopping_rounds=50
)
```

Tiêu chí chọn:

- Validation RMSE giảm ổn định và không tăng lại rõ rệt.
- R2 test cao, MAE/RMSE test thấp.
- Feature importance hợp lý, không phụ thuộc bất thường vào một biến duy nhất.
- Sai số theo quận, khu vực và loại hình nhà ở ở mức ổn định.

### So sánh sau tinh chỉnh

Sau khi tinh chỉnh, nên tổng hợp kết quả vào một bảng:

| Mô hình | MAE Test | RMSE Test | R2 Test | Nhận xét |
| --- | --- | --- | --- | --- |
| Linear Regression | | | | Baseline tuyến tính |
| Random Forest | | | | Mạnh với quan hệ phi tuyến, cần kiểm soát overfitting |
| XGBoost | | | | Tốt cho dữ liệu bảng, cần tune regularization |
| CatBoost | | | | Phù hợp dữ liệu nhiều biến phân loại |

Mô hình cuối cùng nên được chọn không chỉ theo R2 cao nhất mà còn theo sai số thực tế, độ ổn định giữa train/test và khả năng giải thích theo từng phân khúc bất động sản.

## Cài đặt môi trường

Khuyến nghị sử dụng Python 3.10 trở lên.

Tạo môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt môi trường trên Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Cài đặt các thư viện cần thiết:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy xgboost catboost notebook jupyter
```

Nếu chạy bằng JupyterLab:

```bash
pip install jupyterlab
jupyter lab
```

## Cách chạy

### Chạy bằng Jupyter Notebook hoặc JupyterLab

Từ thư mục gốc dự án:

```bash
jupyter notebook
```

hoặc:

```bash
jupyter lab
```

Sau đó mở từng notebook trong thư mục `Codes/`.

### Lưu ý về đường dẫn dữ liệu

Một số notebook hiện đang dùng đường dẫn Google Colab, ví dụ:

```python
df = pd.read_csv("/content/drive/MyDrive/VN_housing_dataset.csv")
```

Khi chạy trên máy local, cần đổi thành đường dẫn tương đối:

```python
df = pd.read_csv("../Datasets/VN_housing_dataset.csv")
```

Với file đã xử lý:

```python
df = pd.read_csv("../Datasets/final.csv")
```

Nếu chạy trong Google Colab, hãy upload dữ liệu hoặc mount Google Drive và chỉnh đường dẫn cho đúng vị trí file.

## Đặc trưng và biến mục tiêu

Các mô hình thường sử dụng nhóm đặc trưng sau:

```text
Đặc trưng số:
- Diện tích
- Số phòng ngủ
- Số tầng

Đặc trưng phân loại:
- Quận
- Phường
- Loại hình nhà ở
- Giấy tờ pháp lý

Biến mục tiêu:
- Total_Price_Billion
```

## Chỉ số đánh giá

| Chỉ số | Ý nghĩa |
| --- | --- |
| MAE | Sai số tuyệt đối trung bình, dễ diễn giải theo đơn vị tỷ đồng |
| RMSE | Căn bậc hai sai số bình phương trung bình, nhạy hơn với sai số lớn |
| R2 | Mức độ mô hình giải thích được phương sai của biến mục tiêu |
| MAPE | Sai số phần trăm tuyệt đối trung bình |
| Adjusted R2 | Phiên bản R2 có điều chỉnh theo số lượng biến đầu vào |

Trong bài toán giá bất động sản, MAE và RMSE đặc biệt quan trọng vì cho biết mô hình dự đoán lệch trung bình bao nhiêu tỷ đồng so với giá thực tế.

## Phân tích kết quả

Các notebook không chỉ đánh giá chỉ số tổng thể mà còn phân tích sâu hơn:

- So sánh dự đoán và giá thực tế bằng scatter plot.
- Kiểm tra overfitting/underfitting thông qua chênh lệch train/test.
- Vẽ feature importance để xác định biến ảnh hưởng mạnh đến giá nhà.
- Tính sai số theo loại hình nhà ở.
- Tính sai số theo khu vực nội thành và ngoại thành.
- Tính sai số theo quận để xác định khu vực mô hình dự đoán tốt hoặc kém hơn.

## Slide thuyết trình

File `Slide/Nhóm 1 - Dự đoán giá BĐS.pdf` là tài liệu trình bày kết quả dự án, phù hợp để tham khảo khi báo cáo hoặc bảo vệ đồ án.

## Hạn chế hiện tại

- Notebook còn chứa một số đường dẫn tuyệt đối của Google Colab, cần chỉnh lại nếu chạy local.
- Một số notebook có hiện tượng lỗi mã hóa tiếng Việt trong tên cột khi hiển thị trong notebook, trong khi file CSV hiện tại vẫn lưu tên cột tiếng Việt đúng.
- Dự án chưa có script Python độc lập để chạy toàn bộ pipeline từ dòng lệnh.
- Chưa có file `requirements.txt` cố định phiên bản thư viện.
- Chưa có mô hình đã lưu sẵn để phục vụ suy luận nhanh.

## Gợi ý phát triển tiếp

- Chuẩn hóa toàn bộ notebook về đường dẫn tương đối.
- Tách tiền xử lý dữ liệu thành script riêng, ví dụ `src/preprocess.py`.
- Tạo file `requirements.txt` hoặc `environment.yml`.
- Lưu mô hình tốt nhất bằng `joblib`, `pickle` hoặc định dạng riêng của CatBoost/XGBoost.
- Xây dựng API dự đoán giá bằng FastAPI hoặc Flask.
- Xây dựng giao diện nhập thông tin bất động sản và trả về giá dự đoán.
- Bổ sung kiểm định chéo thống nhất cho tất cả mô hình.
- So sánh mô hình bằng cùng một tập train/test và cùng một bộ metric.

## Tác giả và bối cảnh

Dự án thuộc chủ đề ứng dụng Machine Learning trong kinh tế - tài chính, cụ thể là dự đoán giá bất động sản dựa trên dữ liệu nhà ở tại Việt Nam.
