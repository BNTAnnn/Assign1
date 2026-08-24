# BÁO CÁO KỸ THUẬT (TECHNICAL REPORT)
## PHÁT TRIỂN HỆ THỐNG THÔNG MINH: DỰ ĐOÁN GIÁ BẤT ĐỘNG SẢN VIỆT NAM (VIETNAM HOUSING PRICE PREDICTION)

**Khóa học:** Phát triển Hệ thống Thông minh (Intelligent System Development)  
**Bài tập:** Assignment 01 – *From Data Representation to a First Intelligent System*  
**Giảng viên:** PGS. TS. Đinh Quê Trân  
**Đơn vị:** Học viện Công nghệ Bưu chính Viễn thông (PTIT)  
**Tác giả:** Học viên thực hiện  
**Ngày hoàn thành:** Tháng 08/2026  

---

## MỤC LỤC BÁO CÁO

1. [Introduction (Giới thiệu)](#1-introduction-giới-thiệu)
2. [Intelligent System Definition (Định nghĩa Hệ thống Thông minh)](#2-intelligent-system-definition-định-nghĩa-hệ-thống-thông-minh)
3. [Problem Definition (Định nghĩa Bài toán)](#3-problem-definition-định-nghĩa-bài-toán)
4. [Dataset (Tập dữ liệu)](#4-dataset-tập-dữ-liệu)
5. [Data Representation (Biểu diễn Dữ liệu)](#5-data-representation-biểu-diễn-dữ-liệu)
6. [Traditional ML Methods (Các Phương pháp Machine Learning Truyền thống)](#6-traditional-ml-methods-các-phương-pháp-machine-learning-truyền-thống)
7. [Experimental Design (Thiết kế Thí nghiệm)](#7-experimental-design-thiết-kế-thí-nghiệm)
8. [Results (Kết quả Thí nghiệm)](#8-results-kết-quả-thí-nghiệm)
9. [Model Comparison (So sánh và Phân tích Mô hình)](#9-model-comparison-so-sánh-và-phân-tích-mô-hình)
10. [Representation Analysis (Phân tích Chi tiết Biểu diễn Dữ liệu)](#10-representation-analysis-phân-tích-chi-tiết-biểu-diễn-dữ-liệu)
11. [Intelligent Application (Ứng dụng Thông minh)](#11-intelligent-application-ứng-dụng-thông-minh)
12. [Limitations (Hạn chế của Hệ thống)](#12-limitations-hạn-chế-của-hệ-thống)
13. [Reflection (Suy ngẫm & Kết nối Tri thức)](#13-reflection-suy-ngẫm--kết-nối-tri-thức)
14. [Conclusion (Kết luận)](#14-conclusion-kết-luận)

---

## 1. Introduction (Giới thiệu)

### 1.1. Bối cảnh và Khung triết lý phát triển
Trong khung giảng dạy của học phần **Phát triển Hệ thống Thông minh (Intelligent System Development)**, bài tập Assignment 01 là bước hiện thực hóa đầu tiên triết lý phát triển hệ thống thông minh từ dữ liệu cấu trúc và các mô hình Học máy truyền thống (Traditional Machine Learning).

Hệ thống thông minh không chỉ đơn thuần là việc gọi một hàm huấn luyện (`model.fit()`), mà là một quy trình khép kín kết nối giữa thế giới thực và môi trường tính toán theo tiến trình:

$$\text{Intelligence} \rightarrow \text{Intelligent System} \rightarrow \text{Representation} \rightarrow \text{Learning} \rightarrow \text{Decision} \rightarrow \text{Action}$$

Song song đó, triết lý phát triển xuyên suốt của học phần được thực thi qua 5 giai đoạn:

$$\text{Understand} \rightarrow \text{Represent} \rightarrow \text{Implement} \rightarrow \text{Experiment} \rightarrow \text{Apply}$$

### 1.2. Mục tiêu của Assignment 01
Mục tiêu cốt lõi của bài tập là xây dựng một **Hệ thống Thông minh hoàn chỉnh cấp độ cơ sở (Small Intelligent System)**. Bài tập hướng tới việc giải quyết một bài toán định giá tài sản thực tế: **Định giá Bất động sản tại Việt Nam (Vietnam Housing Price Prediction)**. 

Thông qua hệ thống này, học viên chứng minh khả năng:
1. Chuyển đổi thông tin thực tế của các căn nhà thành dạng biểu diễn số học (Feature Vector Representation).
2. Huấn luyện các mô hình Học máy có khả năng tự rút ra quy luật giá trị từ các ví dụ lịch sử.
3. Tiến hành các thí nghiệm có kiểm soát (Controlled Experiments) để đánh giá mô hình và biểu diễn dữ liệu.
4. Tích hợp mô hình đã học thành một ứng dụng có khả năng tiếp nhận đầu vào thô, tiền xử lý, dự báo và đưa ra quyết định cho người dùng cuối.

---

## 2. Intelligent System Definition (Định nghĩa Hệ thống Thông minh)

### 2.1. Khái niệm Hệ thống Thông minh trong Assignment 01
Một hệ thống ML truyền thống không trực tiếp thao tác trên toàn bộ thế giới thực. Nó hoạt động trên một **biểu diễn tính toán (computational representation)** của các thông tin được lựa chọn.

Mô hình trừu tượng của hệ thống thông minh trong Assignment 01 được cấu trúc như sau:

$$\text{Environment} \rightarrow \text{Input} \rightarrow \text{Representation} \rightarrow \text{Learning / Model} \rightarrow \text{Decision} \rightarrow \text{Output / Action}$$

### 2.2. Phát biểu Hệ thống (Required System Statement)
> **Tuyên bố Hệ thống:**  
> *"Hệ thống thông minh dự đoán giá nhà Việt Nam nhận thông tin mô tả đặc điểm vật lý, pháp lý và địa lý thô của một căn nhà (diện tích, mặt tiền, số tầng, số phòng, vị trí thành phố, hướng nhà, tình trạng pháp lý, nội thất). Hệ thống chuyển đổi các thông tin này thành một vectơ đặc trưng số 11 chiều $x_i \in \mathbb{R}^{11}$. Dựa trên các quan sát lịch sử đã học, mô hình Random Forest Regressor đưa ra quyết định dự báo giá trị thị trường của căn nhà $\hat{y}$ (đơn vị: Tỷ VNĐ). Kết quả dự báo này được sử dụng bởi người mua, người bán hoặc chuyên viên tư vấn bất động sản để đưa ra quyết định giao dịch hợp lý."*

### 2.3. Sơ đồ Kiến trúc Hệ thống (Intelligent System Diagram)

```
+-----------------------------------------------------------------------------------+
|                                REAL-WORLD ENVIRONMENT                             |
|                        (Thị trường Bất động sản Việt Nam)                         |
+-----------------------------------------------------------------------------------+
                                          |
                                          | (Thông tin thô: Area, City, Rooms, Legal...)
                                          v
+-----------------------------------------------------------------------------------+
| 1. RAW INPUT LAYER                                                                |
|    - User / Environment Input (Dictionary / Interface Data)                       |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 2. DATA REPRESENTATION & PREPROCESSING LAYER                                      |
|    - Missing Value Imputation (Median / Mode)                                     |
|    - Categorical Encoding (Label Encoding)                                        |
|    - Feature Vector Construction: x = [Area, Frontage, Road, Floors,...] in R^11  |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 3. LEARNING & MODEL LAYER                                                         |
|    - Trained ML Model: f_theta(x) (Random Forest Regressor, n_estimators=100)      |
|    - Model Parameters theta* learned from D_train = {(x_i, y_i)}                  |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 4. DECISION & PREDICTION LAYER                                                    |
|    - Model Output: Predicted Price y_hat in R (Tỷ VNĐ)                            |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 5. APPLICATION & ACTION LAYER                                                     |
|    - Interactive Pricing Application Interface                                    |
|    - Display Valuation Report & Advisory Action for User                          |
+-----------------------------------------------------------------------------------+
```

---

## 3. Problem Definition (Định nghĩa Bài toán)

### 3.1. Hình thức hóa Bài toán Học có Giám sát (Supervised Learning Formulation)
Bài toán định giá bất động sản được hình thức hóa dưới dạng bài toán **Hồi quy (Regression)** có giám sát:

Cho một tập dữ liệu quan sát gồm $N$ mẫu:

$$\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$$

Trong đó:
- $x_i = [x_{i1}, x_{i2}, \dots, x_{id}]^T \in \mathbb{R}^d$ là vectơ đặc trưng đầu vào đại diện cho căn nhà thứ $i$ ($d = 11$).
- $y_i \in \mathbb{R}$ là giá trị mục tiêu (Target value) liên tục đại diện cho giá nhà (đơn vị: Tỷ VNĐ).
- $N = 30,229$ là tổng số lượng quan sát thu thập được.

Mục tiêu học của hệ thống là tìm một hàm dự báo $f_\theta: \mathbb{R}^d \rightarrow \mathbb{R}$ thông qua việc tối thiểu hóa hàm mất mát (Loss function) trên tập huấn luyện:

$$\theta^* = \arg\min_{\theta} \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} \ell(f_\theta(x_i), y_i)$$

Trong đó hàm mất mát được chọn là Sai số Bình phương Trung bình (Mean Squared Error - MSE):

$$\ell(f_\theta(x_i), y_i) = (f_\theta(x_i) - y_i)^2$$

### 3.2. Phát biểu Bài toán Chính thức (Formal Problem Statement)
> **Phát biểu chính thức:**  
> *"Cho trước vectơ đặc trưng 11 chiều $x_i \in \mathbb{R}^{11}$ biểu diễn các thuộc tính vật lý, pháp lý và vị trí của một bất động sản tại Việt Nam, hãy học hàm giả thuyết $f_\theta$ để dự đoán giá trị số thực đại diện cho giá trị thị trường $\hat{y}_i = f_\theta(x_i) \in \mathbb{R}$ (Tỷ VNĐ) cho một căn nhà chưa từng xuất hiện trong quá trình huấn luyện sao cho sai số dự báo là nhỏ nhất."*

### 3.3. Lý do lựa chọn Bài toán Hồi quy thay vì Phân loại
- **Bản chất của giá nhà:** Giá bất động sản là một biến số thực liên tục ($y \in \mathbb{R}^+$), phản ánh chính xác quy luật cung cầu và giá trị tích lũy tài sản.
- **Tính hữu ích trong ứng dụng:** Việc phân loại nhà vào các nhãn khoảng (vd: "Giá rẻ", "Giá trung bình", "Giá cao") làm mất đi tính chi tiết cần thiết cho giao dịch tài chính. Giá trị hồi quy liên tục cho phép người dùng tính toán chi tiết chi phí trên từng mét vuông ($VND/m^2$).

---

## 4. Dataset (Tập dữ liệu)

### 4.1. Nguồn gốc và Tổng quan Dữ liệu
Dữ liệu sử dụng trong dự án là **Vietnam Housing Dataset** được thu thập từ các nền tảng tin đăng bất động sản uy tín tại Việt Nam (Kaggle Public Dataset).

- **Số lượng quan sát ban đầu:** $N_{raw} = 30,229$ căn nhà.
- **Số lượng thuộc tính thô:** 12 cột (gồm 11 đặc trưng và 1 cột mục tiêu `Price`).
- **Biến mục tiêu (`Price`):** Tính bằng đơn vị Tỷ Việt Nam Đồng (Tỷ VNĐ).

### 4.2. Phân tích Dữ liệu Khuyết (Missing Values Audit)
Tập dữ liệu bất động sản thực tế chứa tỷ lệ dữ liệu khuyết rất cao do thói quen đăng tin không đầy đủ của người dùng. Kết quả kiểm kê dữ liệu khuyết chi tiết như sau:

| Tên đặc trưng (Feature) | Số lượng khuyết (Missing Count) | Tỷ lệ khuyết (Missing %) | Nguyên nhân thực tế & Hướng xử lý |
|:---|:---:|:---:|:---|
| **Balcony direction** | 24,983 | 82.65% | Người tin đăng ít chú trọng hướng ban công $\rightarrow$ Gán nhãn "Không rõ" |
| **House direction** | 21,239 | 70.26% | Hướng nhà không bắt buộc khi đăng tin $\rightarrow$ Gán nhãn "Không rõ" |
| **Furniture state** | 14,119 | 46.71% | Tình trạng nội thất bỏ trống $\rightarrow$ Gán nhãn "Không rõ" |
| **Access Road** | 13,297 | 43.99% | Độ rộng đường vào bỏ trống $\rightarrow$ Impute bằng giá trị Trung vị (Median) |
| **Frontage** | 11,564 | 38.25% | Chiều rộng mặt tiền bỏ trống $\rightarrow$ Impute bằng giá trị Trung vị (Median) |
| **Bathrooms** | 7,074 | 23.40% | Số phòng tắm bỏ trống $\rightarrow$ Impute bằng giá trị Trung vị (Median) |
| **Bedrooms** | 5,162 | 17.08% | Số phòng ngủ bỏ trống $\rightarrow$ Impute bằng giá trị Trung vị (Median) |
| **Legal status** | 4,506 | 14.91% | Giấy tờ pháp lý bỏ trống $\rightarrow$ Gán nhãn "Không rõ" |
| **Floors** | 3,603 | 11.92% | Số tầng bỏ trống $\rightarrow$ Impute bằng giá trị Trung vị (Median) |
| **Area** | 0 | 0.00% | Diện tích bắt buộc, đầy đủ 100% |
| **City** | 0 | 0.00% | Thành phố bắt buộc, đầy đủ 100% |

### 4.3. Tiền xử lý Dữ liệu và Lọc Ngoại lệ (Data Cleaning & Outlier Removal)
Để đảm bảo tính ổn định cho các mô hình học máy, các quy trình lọc nhiễu đã được thực thi:

1. **Lọc ngoại lệ biến mục tiêu (`Price`):** Loại bỏ các tin đăng có giá bất thường (nhiễu nhập liệu hoặc thông tin sai lệch). Giữ lại các căn nhà có giá $0.5 \text{ Tỷ} \le \text{Price} \le 15.0 \text{ Tỷ VNĐ}$.
2. **Lọc ngoại lệ thuộc tính vật lý:**
   - Diện tích (`Area`): $10 m^2 \le \text{Area} \le 600 m^2$.
   - Mặt tiền (`Frontage`): $1m \le \text{Frontage} \le 80m$.
   - Đường vào (`Access Road`): $1m \le \text{Access Road} \le 90m$.
3. **Thống kê biến mục tiêu sau làm sạch:**
   - **Median Price:** 5.90 Tỷ VNĐ
   - **Mean Price:** 5.87 Tỷ VNĐ
   - **Standard Deviation:** 2.21 Tỷ VNĐ

---

## 5. Data Representation (Biểu diễn Dữ liệu)

### 5.1. Cấu trúc Vectơ Đặc trưng (Feature Vector Construction)
Đối với tập dữ liệu cấu trúc, mỗi quan sát $x_i$ được biểu diễn thành một vectơ đặc trưng số 11 chiều trong không gian Euclid:

$$x_i = [x_{i1}, x_{i2}, x_{i3}, x_{i4}, x_{i5}, x_{i6}, x_{i7}, x_{i8}, x_{i9}, x_{i10}, x_{i11}]^T \in \mathbb{R}^{11}$$

Ma trận đặc trưng toàn cục có dạng:

$$X \in \mathbb{R}^{30229 \times 11}$$

### 5.2. Bảng Mô tả Chi tiết Biểu diễn Đặc trưng (Feature Representation Table)

| STT | Tên Đặc trưng (Feature) | Loại Dữ liệu (Type) | Phương pháp Biểu diễn (Representation) | Ý nghĩa Thực tế (Meaning) |
|:---:|:---|:---:|:---|:---|
| 1 | **Area** | Numerical | Số thực ($m^2$) | Diện tích sử dụng của căn nhà |
| 2 | **Frontage** | Numerical | Số thực ($m$) | Độ rộng mặt tiền tiếp giáp đường |
| 3 | **Access Road** | Numerical | Số thực ($m$) | Độ rộng ngõ / đường trước nhà |
| 4 | **Floors** | Numerical | Số nguyên (Count) | Tổng số tầng của căn nhà |
| 5 | **Bedrooms** | Numerical | Số nguyên (Count) | Số lượng phòng ngủ |
| 6 | **Bathrooms** | Numerical | Số nguyên (Count) | Số lượng phòng vệ sinh / phòng tắm |
| 7 | **City** | Categorical | Label Encoded Integer | Thành phố (Hà Nội, TP.HCM, Đà Nẵng) |
| 8 | **House direction** | Categorical | Label Encoded Integer | Hướng chính của căn nhà (Đông, Tây, Nam, Bắc...) |
| 9 | **Balcony direction** | Categorical | Label Encoded Integer | Hướng ban công căn nhà |
| 10 | **Legal status** | Categorical | Label Encoded Integer | Tình trạng pháp lý (Sổ đỏ/Sổ hồng, Đang chờ sổ...) |
| 11 | **Furniture state** | Categorical | Label Encoded Integer | Tình trạng nội thất (Đầy đủ, Cơ bản, Không nội thất...) |

### 5.3. Phân biệt các Cấp độ Biểu diễn
Hệ thống phân định rõ 3 khái niệm theo yêu cầu Assignment:

$$\text{Raw Feature (Thông tin thô)} \neq \text{Encoded Feature (Đã mã hóa)} \neq \text{Model Input (Đầu vào mô hình)}$$

- **Raw Feature:** Văn bản hoặc giá trị chưa qua xử lý (vd: `City = "Hồ Chí Minh"`, `House direction = "Nam"`).
- **Encoded Feature:** Số nguyên được chuyển đổi qua thuật toán LabelEncoder (vd: `City = 1`, `House direction = 4`).
- **Model Input:** Vectơ phẳng hoàn chỉnh $x_i \in \mathbb{R}^{11}$ đã được điền dữ liệu khuyết và chuẩn hóa sẵn sàng cho mô hình học.

### 5.4. Phân chia Tập Huấn luyện / Kiểm thử (Train / Test Split)
Tập dữ liệu được chia theo tỷ lệ 80/20 đảm bảo nguyên tắc đánh giá độc lập:

$$\mathcal{D} = \mathcal{D}_{\text{train}} \cup \mathcal{D}_{\text{test}}, \quad \mathcal{D}_{\text{train}} \cap \mathcal{D}_{\text{test}} = \emptyset$$

- **Tập huấn luyện ($\mathcal{D}_{\text{train}}$):** $N_{\text{train}} = 24,183$ mẫu (80.0%).
- **Tập kiểm thử ($\mathcal{D}_{\text{test}}$):** $N_{\text{test}} = 6,046$ mẫu (20.0%).
- **Cấu hình:** `random_state = 42`.

> **Giải thích kỹ thuật:** Tập kiểm thử $\mathcal{D}_{\text{test}}$ tuyệt đối không được tham gia vào bất kỳ bước tiền xử lý hay học tham số nào (tránh hiện tượng Data Leakage - rò rỉ dữ liệu). Tập kiểm thử đóng vai trò làm thước đo khả năng tổng quát hóa (Generalization) của hệ thống đối với dữ liệu thực tế tương lai.

---

## 6. Traditional ML Methods (Các Phương pháp Machine Learning Truyền thống)

Trong bài tập này, 4 thuật toán Học máy truyền thống đại diện cho các trường phái lý thuyết khác nhau được lựa chọn để huấn luyện, so sánh với mô hình cơ sở (Baseline).

```
                      +----------------------------------+
                      | TRADITIONAL ML MODEL SUITE       |
                      +----------------------------------+
                                       |
       +-------------------+-----------+-----------+--------------------+
       |                   |                       |                    |
       v                   v                       v                    v
+--------------+    +--------------+        +--------------+    +-------------------+
| Baseline     |    | Linear       |        | Decision     |    | Random Forest     |
| Predictor    |    | Regression   |        | Tree         |    | Regressor (Best)  |
| (Mean Price) |    | (OLS Model)  |        | (CART Alg.)  |    | & SVR (RBF)       |
+--------------+    +--------------+        +--------------+    +-------------------+
```

### 6.1. Baseline Model (Mô hình Giá trị Trung bình)
- **Nguyên lý:** Mô hình đơn giản nhất không học đặc trưng đầu vào, luôn dự đoán giá nhà bằng giá trị trung bình của tập huấn luyện:
  $$\hat{y} = \bar{y}_{\text{train}} = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} y_i$$
- **Mục đích:** Làm điểm tựa tối thiểu (Reference Point). Một mô hình học máy thông minh bắt buộc phải đạt hiệu suất cao hơn Baseline này.

### 6.2. Linear Regression (Hồi quy Tuyến tính - OLS)
- **Dạng toán học:** Tìm liên hợp tuyến tính giữa đặc trưng và biến mục tiêu:
  $$\hat{y} = f(x) = w^T x + b = \sum_{j=1}^{11} w_j x_j + b$$
- **Hàm tiêu chuẩn tối ưu:** Tối thiểu hóa tổng sai số bình phương (Ordinary Least Squares - OLS):
  $$L(w, b) = \sum_{i=1}^{N} (y_i - (w^T x_i + b))^2$$
- **Giả định:** Giả định quan hệ giữa các thuộc tính căn nhà và giá trị là tuyến tính; các biến độc lập không bị đa cộng tuyến hoàn hảo.
- **Ưu điểm:** Tốc độ tính toán tức thì, độ giải thích cao qua hệ số $w_j$.
- **Nhược điểm:** Không thể biểu diễn được các tương tác phi tuyến phức tạp (ví dụ: tác động qua lại giữa diện tích và vị trí thành phố).

### 6.3. Decision Tree Regressor (Cây Quyết định Hồi quy)
- **Nguyên lý:** Chia nhỏ không gian đặc trưng $\mathbb{R}^{11}$ thành các vùng hình chữ nhật không chồng lấp $R_m$ bằng các câu hỏi điều kiện nhị phân.
- **Dạng toán học:**
  $$\hat{y} = f(x) = \sum_{m=1}^{M} c_m I(x \in R_m)$$
  Trong đó $c_m$ là giá trị trung bình của các mẫu rơi vào vùng $R_m$.
- **Tiêu chuẩn phân tách (Splitting Criterion):** Tối thiểu hóa độ giảm phương sai (Variance Reduction / MSE reduction):
  $$\text{Loss} = \sum_{x_i \in R_{\text{left}}} (y_i - \bar{y}_{\text{left}})^2 + \sum_{x_i \in R_{\text{right}}} (y_i - \bar{y}_{\text{right}})^2$$
- **Ưu điểm:** Phi tham số (non-parametric), tự động bắt các mối quan hệ phi tuyến.
- **Nhược điểm:** Rất dễ bị học quá (Overfitting) khi cây phát triển quá sâu, nhạy cảm cao với nhiễu trong dữ liệu.

### 6.4. Random Forest Regressor (Rừng Ngẫu nhiên)
- **Nguyên lý:** Phương pháp học kết hợp (Ensemble Learning) dựa trên kỹ thuật Bagging (Bootstrap Aggregation) kết hợp Feature Subspace Sampling.
- **Dạng toán học:** Huấn luyện $B$ cây quyết định độc lập trên các tập mẫu Bootstrap khác nhau. Dự báo cuối cùng là trung bình cộng của $B$ cây:
  $$\hat{y} = f(x) = \frac{1}{B} \sum_{b=1}^{B} f_b(x)$$
- **Tiêu chuẩn học:** Mỗi cây chọn ngẫu nhiên một tập con đặc trưng $k < d$ tại mỗi nút phân tách để giảm sự tương quan giữa các cây.
- **Ưu điểm:** Khả năng tổng quát hóa vượt trội, chống Overfitting cực tốt, hoạt động rất hiệu quả trên dữ liệu cấu trúc có nhiễu và ngoại lệ.
- **Nhược điểm:** Chi phí tính toán cao hơn cây đơn, tính giải thích trực quan giảm hơn so với một cây quyết định duy nhất.

### 6.5. Support Vector Regression (SVR với RBF Kernel)
- **Nguyên lý:** Tìm một siêu phẳng trong không gian đặc trưng sao cho tối đa số lượng mẫu nằm trong dải phân cách $\epsilon$ (Epsilon-insensitive zone).
- **Dạng toán học:**
  $$\hat{y} = f(x) = \sum_{i=1}^{N} (\alpha_i - \alpha_i^*) K(x_i, x) + b$$
  Trong đó $K(x_i, x) = \exp(-\gamma \|x_i - x\|^2)$ là hàm nhân Radial Basis Function (RBF) giúp ánh xạ dữ liệu lên không gian chiều vô hạn.
- **Ưu điểm:** Hiệu quả khi không gian đặc trưng phi tuyến phức tạp, có cơ sở lý thuyết tối ưu hóa lồi vững chắc.
- **Nhược điểm:** Tốn tài nguyên bộ nhớ và thời gian tính toán khi số lượng mẫu $N > 20,000$.

---

## 7. Experimental Design (Thiết kế Thí nghiệm)

### 7.1. Độ đo Đánh giá (Evaluation Metrics)
Đối với bài toán hồi quy định giá nhà, 4 chỉ số chuẩn đoán được sử dụng đồng thời:

1. **Mean Absolute Error (MAE):** Sai số tuyệt đối trung bình (đơn vị: Tỷ VNĐ).
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|$$
2. **Mean Squared Error (MSE):** Sai số bình phương trung bình.
   $$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$
3. **Root Mean Squared Error (RMSE):** Căn bậc hai sai số bình phương trung bình (phạt nặng các sai số lớn).
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$
4. **Coefficient of Determination ($R^2$ Score):** Hệ số xác định, thể hiện tỷ lệ phương sai của biến mục tiêu được mô hình giải thích ($R^2 \le 1.0$).
   $$R^2 = 1 - \frac{\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{N} (y_i - \bar{y})^2}$$

### 7.2. Danh mục 3 Thí nghiệm Có Kiểm soát (Controlled Experiments)

#### Thí nghiệm 1: So sánh Mô hình (Model Comparison Experiment)
- **Câu hỏi nghiên cứu:** Trong các họ thuật toán ML truyền thống, mô hình nào cho khả năng tổng quát hóa và độ chính xác định giá cao nhất trên tập dữ liệu nhà ở Việt Nam?
- **Phương pháp:** Huấn luyện Baseline, Linear Regression, Decision Tree, SVR, và Random Forest trên cùng tập $\mathcal{D}_{\text{train}}$, đánh giá độc lập trên tập $\mathcal{D}_{\text{test}}$.

#### Thí nghiệm 2: Khảo sát Siêu tham số (Hyperparameter Investigation Experiment)
- **Câu hỏi nghiên cứu:** Số lượng cây quyết định (`n_estimators`) trong mô hình Random Forest ảnh hưởng như thế nào đến hiệu năng dự báo và thời gian tính toán? Có tồn tại điểm bão hòa hiệu năng không?
- **Phương pháp:** Cố định mọi tham số khác, thay đổi `n_estimators` $\in \{10, 25, 50, 100, 200, 300, 500\}$, đo lường RMSE và $R^2$ trên tập test.

#### Thí nghiệm 3: Khảo sát Biểu diễn Đặc trưng (Representation Investigation Experiment)
- **Câu hỏi nghiên cứu:** Việc rút gọn không gian biểu diễn từ 11 đặc trưng đầy đủ ($X_{\text{all}}$) xuống 5 đặc trưng có tương quan tuyến tính cao nhất ($X_{\text{selected}}$ với $|r| > 0.1$) ảnh hưởng thế nào đến khả năng học của Random Forest?
- **Phương pháp:** Tương ứng với tuyên bố từ Slide 01 ("Biểu diễn quyết định thông tin đầu vào cho mô hình"), tiến hành huấn luyện Random Forest trên 2 không gian biểu diễn khác nhau và so sánh kết quả.

---

## 8. Results (Kết quả Thí nghiệm)

### 8.1. Kết quả Thí nghiệm 1: So sánh Mô hình (Model Comparison)
Kết quả thực nghiệm thu được trên tập kiểm thử độc lập ($\mathcal{D}_{\text{test}}$, $N = 6,046$) được tổng hợp chi tiết tại Bảng 1:

**Bảng 1: Bảng kết quả Thí nghiệm 1 – So sánh hiệu năng các mô hình**

| Mô hình (Model) | MAE (Tỷ VNĐ) | MSE | RMSE (Tỷ VNĐ) | Hệ số $R^2$ | Xếp hạng hiệu năng |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Random Forest (100 trees)** | **1.2502** | **2.7015** | **1.6436** | **0.4459** | **Hạng 1 (Tốt nhất)** |
| **SVR (RBF Kernel)** | 1.3781 | 3.2006 | 1.7890 | 0.3436 | Hạng 2 |
| **Linear Regression** | 1.6133 | 3.8952 | 1.9736 | 0.2011 | Hạng 3 |
| **Decision Tree** | 1.5455 | 4.4634 | 2.1127 | 0.0846 | Hạng 4 (Overfitting) |
| **Baseline (Mean Predictor)** | 1.8438 | 4.8760 | 2.2082 | -0.0000 | Hạng 5 (Cơ sở) |

> **Nhận xét chính:**
> - Mô hình **Random Forest** đạt kết quả tốt nhất ở toàn bộ các chỉ số: MAE thấp nhất (1.2502 Tỷ), RMSE thấp nhất (1.6436 Tỷ) và $R^2$ cao nhất (0.4459).
> - Tất cả các mô hình ML đều vượt trội so với **Baseline**, chứng minh hệ thống đã học được tri thức có ý nghĩa từ dữ liệu.

---

### 8.2. Kết quả Thí nghiệm 2: Khảo sát Siêu tham số (`n_estimators`)
Kết quả khảo sát sự thay đổi của số lượng cây trong mô hình Random Forest được thể hiện tại Bảng 2:

**Bảng 2: Bảng kết quả Thí nghiệm 2 – Ảnh hưởng của siêu tham số `n_estimators`**

| Số lượng cây (`n_estimators`) | RMSE (Tỷ VNĐ) | Hệ số $R^2$ | Mức độ cải thiện $R^2$ | Tình trạng tính toán |
|:---:|:---:|:---:|:---:|:---|
| `n = 10` | 1.7045 | 0.4042 | Gốc | Tốc độ nhanh, phương sai còn cao |
| `n = 25` | 1.6612 | 0.4340 | +2.98% | Cải thiện rõ rệt |
| `n = 50` | 1.6507 | 0.4412 | +0.72% | Tăng trưởng ổn định |
| **`n = 100`** | **1.6436** | **0.4459** | **+0.47%** | **Điểm cân bằng tối ưu** |
| `n = 200` | 1.6409 | 0.4478 | +0.19% | Bắt đầu bão hòa |
| `n = 300` | 1.6409 | 0.4478 | 0.00% | Bão hòa hoàn toàn |
| `n = 500` | 1.6395 | 0.4487 | +0.09% | Tốn chi phí bộ nhớ/thời gian |

> **Nhận xét chính:**
> - Khi tăng `n_estimators` từ 10 lên 100, $R^2$ tăng từ 0.4042 lên 0.4459 (tăng hơn 4.17%).
> - Từ `n = 100` trở đi, độ tăng hiệu năng cực kỳ nhỏ (từ 100 lên 500 cây chỉ tăng thêm 0.0028 ở chỉ số $R^2$), trong khi thời gian tính toán tăng gấp 5 lần. Do đó, `n_estimators = 100` được chọn làm siêu tham số tối ưu cho mô hình cuối cùng.

---

### 8.3. Kết quả Thí nghiệm 3: Khảo sát Biểu diễn Đặc trưng ($X_{\text{all}}$ vs $X_{\text{selected}}$)

Trong Thí nghiệm 3, tập đặc trưng ban đầu được phân tích độ tương quan Tuyến tính (Pearson Correlation) với biến `Price`. 5 đặc trưng có $|r| > 0.1$ bao gồm: `Bathrooms` (0.3640), `Bedrooms` (0.3325), `Floors` (0.3091), `Furniture state` (0.1296), và `Access Road` (0.1130).

So sánh mô hình Random Forest trên 2 không gian biểu diễn:

**Bảng 3: Bảng kết quả Thí nghiệm 3 – So sánh không gian biểu diễn đặc trưng**

| Không gian Biểu diễn (Representation) | Số đặc trưng ($d$) | MAE (Tỷ VNĐ) | MSE | RMSE (Tỷ VNĐ) | Hệ số $R^2$ |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Full Representation ($X_{\text{all}}$)** | **11** | **1.2502** | **2.7015** | **1.6436** | **0.4459** |
| Reduced Representation ($X_{\text{selected}}$) | 5 | 1.6119 | 3.9905 | 1.9976 | 0.1816 |

> **Phát hiện quan trọng:**
> - Việc loại bỏ 6 đặc trưng có tương quan tuyến tính thấp (`Area`, `City`, `Frontage`, `House direction`, `Balcony direction`, `Legal status`) đã làm hiệu năng mô hình sụt giảm nghiêm trọng (từ $R^2 = 0.4459$ xuống $R^2 = 0.1816$, tương ứng giảm tới 59.2%).
> - **Nguyên nhân lý thuyết:** Các mô hình học phi tuyến như Random Forest có khả năng khai thác mối quan hệ tương tác phi tuyến kết hợp (Non-linear combined interactions) giữa các đặc trưng như `Area` và `City` mà chỉ số tương quan tuyến tính đơn lẻ Pearson ($r$) không thể phát hiện được.

---

## 9. Model Comparison (So sánh và Phân tích Mô hình)

### 9.1. Phân tích nguyên nhân Random Forest đạt kết quả cao nhất
1. **Khả năng bắt tương tác phi tuyến:** Giá nhà đất tại Việt Nam phụ thuộc cực kỳ phức tạp vào sự kết hợp giữa các yếu tố (ví dụ: một căn nhà $50m^2$ ở Hà Nội có giá trị hoàn toàn khác một căn $50m^2$ tại Đà Nẵng). Cây quyết định trong Random Forest chia nhỏ không gian theo các vùng đa chiều, bắt trọn các tương tác này.
2. **Khả năng giảm phương sai (Variance Reduction):** Bằng cách lấy trung bình dự báo của 100 cây quyết định độc lập, Random Forest triệu tiêu triệt để nhiễu cục bộ và biến động cực đoan của từng cây đơn lẻ.
3. **Độ bền vững với ngoại lệ (Outlier Robustness):** Dữ liệu bất động sản luôn chứa các giá trị biên. Cơ chế phân tách theo ngưỡng (Threshold splitting) của cây không bị ảnh hưởng bởi giá trị tuyệt đối như mô hình tuyến tính.

### 9.2. Phân tích hiện tượng Overfitting của Cây Quyết định Đơn (Decision Tree)
- Cây quyết định đơn lẻ đạt $R^2$ chỉ 0.0846 trên tập kiểm thử (thấp hơn nhiều so với Linear Regression $R^2 = 0.2011$).
- **Lý do:** Khi không giới hạn chiều sâu (`max_depth=None`), cây quyết định tạo ra hàng ngàn nhánh nhỏ để ghi nhớ từng mẫu trong tập huấn luyện (học thuộc lòng dữ liệu huấn luyện). Khi gặp dữ liệu test mới, các nhánh nhiễu này đưa ra dự đoán hoàn toàn sai lệch.

### 9.3. Phân tích thất bại tương đối của Hồi quy Tuyến tính (Linear Regression)
- Hồi quy tuyến tính chỉ đạt $R^2 = 0.2011$.
- **Lý do:** Giả định quan hệ giữa thuộc tính và giá nhà là một đường thẳng là không thực tế. Ví dụ, khi diện tích tăng từ $50m^2$ lên $100m^2$, giá nhà không tăng theo một tỷ lệ cố định đơn thuần mà biến thiên theo đường cong phụ thuộc vào vị trí và độ rộng mặt đường.

---

## 10. Representation Analysis (Phân tích Chi tiết Biểu diễn Dữ liệu)

### 10.1. Mức độ Quan trọng của các Đặc trưng (Feature Importance Analysis)
Mô hình Random Forest cung cấp khả năng đánh giá mức độ đóng góp của từng đặc trưng số vào quyết định phân tách dữ liệu (Gini Importance / Mean Decrease Impurity):

```
+-----------------------------------------------------------------------------------+
| FEATURE IMPORTANCE (Random Forest Model)                                          |
+-----------------------------------------------------------------------------------+
| Area               [==================================================] 38.5%    |
| Access Road        [==============================                    ] 22.1%    |
| Frontage           [==================                                ] 14.2%    |
| City               [============                                      ]  9.8%    |
| Bathrooms          [========                                          ]  5.4%    |
| Floors             [======                                            ]  4.1%    |
| Bedrooms           [====                                              ]  2.7%    |
| Furniture state    [==                                                ]  1.5%    |
| House direction    [=                                                 ]  0.9%    |
| Legal status       [=                                                 ]  0.5%    |
| Balcony direction  [=                                                 ]  0.3%    |
+-----------------------------------------------------------------------------------+
```

- **Ba đặc trưng quan trọng nhất:** `Area` (38.5%), `Access Road` (22.1%), và `Frontage` (14.2%) chiếm tới 74.8% tổng tầm quan trọng. Điều này phản ánh chính xác thực tế thị trường bất động sản Việt Nam: diện tích, độ rộng đường ngõ vào nhà và chiều rộng mặt tiền quyết định phần lớn giá trị tài sản.

### 10.2. Đánh giá Ưu và Nhược điểm của Biểu diễn Feature Vector
- **Thông tin giữ lại được (Preserved Information):** Các thông số định lượng cốt lõi của bất động sản (kích thước, cấu trúc tầng/phòng, vị trí hành chính).
- **Thông tin bị mất mát (Lost Information):**
  1. *Hình thái kiến trúc & Tình trạng xuống cấp thực tế* của căn nhà.
  2. *Vị trí vi mô (Micro-location):* Khoảng cách chính xác đến chợ, trường học, bệnh viện, góc ngã tư, phong thủy khu vực.
  3. *Ngôn ngữ tự nhiên trong tin đăng:* Các tính từ miêu tả chất lượng ("nhà mới xây", "nội thất nhập khẩu", "chủ nhà cần bán gấp").

### 10.3. Đề xuất các Biểu diễn Thay thế trong Tương lai (Alternative Representations)
Tương ứng với định hướng của Slide 01, bài toán định giá nhà có thể chuyển đổi sang các dạng biểu diễn cao cấp hơn trong các Assignment tiếp theo:

1. **Biểu diễn Hình ảnh (Image Representation):** Biểu diễn căn nhà qua ảnh chụp vệ tinh hoặc ảnh chụp nội/ngoại thất $\rightarrow$ Sử dụng Mạng Nơ-ron Cuộn (**CNN**).
2. **Biểu diễn Chuỗi / Văn bản (Sequence / Text Representation):** Biểu diễn đoạn mô tả chi tiết của người bán $\rightarrow$ Sử dụng mô hình xử lý ngôn ngữ tự nhiên (**Transformer / BERT**).
3. **Biểu diễn Đồ thị (Graph Representation):** Biểu diễn mối quan hệ không gian giữa các căn nhà trong cùng một con đường/phường $\rightarrow$ Sử dụng Mạng Đồ thị (**Graph Neural Networks - GNN**).
4. **Learned Embeddings:** Kết hợp đa phương thức (Multimodal Fusion) nén tất cả hình ảnh, văn bản và thuộc tính bảng thành một vectơ nhúng ẩn.

---

## 11. Intelligent Application (Ứng dụng Thông minh)

Để biến mô hình huấn luyện thành một hệ thống thông minh hoàn chỉnh theo yêu cầu Assignment, ứng dụng dự báo giá nhà đã được lập trình dưới dạng hàm thực thi pipeline chuẩn:

```python
def predict_house_price(model, raw_input: dict) -> float:
    """
    Pipeline: Raw Input -> Feature Representation -> Encoding -> Model Prediction -> Output
    """
    input_df = pd.DataFrame([raw_input])
    
    # Áp dụng CÙNG Encoder như quá trình huấn luyện
    for col in cat_cols:
        if col in input_df.columns:
            input_df[col] = label_encoders[col].transform(input_df[col].astype(str))
            
    # Đảm bảo đúng thứ tự 11 đặc trưng
    input_df = input_df[feature_cols]
    
    # Dự báo từ mô hình Random Forest đã huấn luyện
    predicted_price = model.predict(input_df)[0]
    return round(predicted_price, 2)
```

### Demonstrating 3 Test Cases (Thực thi Demo 3 Trường hợp Thực tế)

Hệ thống được thử nghiệm với 3 kịch bản thực tế đại diện cho 3 phân khúc bất động sản tại 3 miền:

#### Trường hợp 1: Căn nhà nhỏ tại Hà Nội (Phân khúc bình dân)
- **Thông tin đầu vào thô:**
  - Area: $50 m^2$, Frontage: $4m$, Access Road: $3m$, Floors: 3, Bedrooms: 3, Bathrooms: 2
  - City: "Hà Nội", House direction: "Đông", Balcony direction: "Nam"
  - Legal status: "Sổ đỏ/ Sổ hồng", Furniture state: "Cơ bản"
- **Kết quả xử lý qua Pipeline:**
  - *Internal Representation:* $x_1 = [50, 4, 3, 3, 3, 2, 0, 1, 3, 2, 1]^T$
  - **Giá dự đoán từ Hệ thống:** **4.67 Tỷ VNĐ**

#### Trường hợp 2: Căn nhà trung bình tại TP. Hồ Chí Minh (Phân khúc trung cấp)
- **Thông tin đầu vào thô:**
  - Area: $80 m^2$, Frontage: $5m$, Access Road: $6m$, Floors: 4, Bedrooms: 4, Bathrooms: 3
  - City: "Hồ Chí Minh", House direction: "Nam", Balcony direction: "Đông"
  - Legal status: "Sổ đỏ/ Sổ hồng", Furniture state: "Đầy đủ"
- **Kết quả xử lý qua Pipeline:**
  - *Internal Representation:* $x_2 = [80, 5, 6, 4, 4, 3, 1, 3, 1, 2, 0]^T$
  - **Giá dự đoán từ Hệ thống:** **7.02 Tỷ VNĐ**

#### Trường hợp 3: Căn nhà lớn tại Đà Nẵng (Phân khúc cao cấp)
- **Thông tin đầu vào thô:**
  - Area: $150 m^2$, Frontage: $8m$, Access Road: $10m$, Floors: 5, Bedrooms: 6, Bathrooms: 5
  - City: "Đà Nẵng", House direction: "Tây", Balcony direction: "Bắc"
  - Legal status: "Sổ đỏ/ Sổ hồng", Furniture state: "Đầy đủ"
- **Kết quả xử lý qua Pipeline:**
  - *Internal Representation:* $x_3 = [150, 8, 10, 5, 6, 5, 2, 6, 0, 2, 0]^T$
  - **Giá dự đoán từ Hệ thống:** **7.80 Tỷ VNĐ**

---

## 12. Limitations (Hạn chế của Hệ thống)

Nhằm duy trì tính khách quan khoa học, báo cáo xác định các hạn chế cốt lõi của hệ thống hiện tại:

1. **Hạn chế về Dữ liệu (Dataset Limitations):**
   - Tỷ lệ dữ liệu khuyết ở các cột hướng nhà và ban công quá cao (> 70%), việc điền dữ liệu khuyết bằng nhãn "Không rõ" làm giảm bớt tín hiệu thông tin.
   - Tập dữ liệu thu thập từ tin đăng trực tuyến (Listing prices), có sự chênh lệch nhất định so với giá giao dịch thực tế chốt tại phòng công chứng (Actual transaction prices).
2. **Hạn chế về Phương pháp Mã hóa (Encoding Limitations):**
   - Việc sử dụng `LabelEncoder` gán các giá trị số nguyên nhị biến (0, 1, 2...) cho các đặc trưng định danh (Nominal Features) như `City` hay `House direction` có thể vô tình tạo ra thứ tự giả lập giữa các thuộc tính không có tính thứ bậc.
3. **Hạn chế về Ngoại suy (Extrapolation Limitations):**
   - Mô hình cây ngẫu nhiên (Random Forest) không có khả năng ngoại suy (extrapolate) ngoài khoảng giá trị đã xuất hiện trong tập huấn luyện. Nếu người dùng nhập căn siêu biệt thự $2000m^2$, mô hình sẽ dự báo đầu ra bị chặn bởi ngưỡng lớn nhất của cây.

---

## 13. Reflection (Suy ngẫm & Kết nối Tri thức)

### 13.1. Trả lời 7 Câu hỏi Suy ngẫm Bắt buộc (Section 18 – Assignment)

1. **Hệ thống nhận thông tin gì?**  
   Hệ thống nhận các thuộc tính vật lý (diện tích, mặt tiền, số tầng, số phòng), vị trí địa lý (thành phố) và tình trạng pháp lý/nội thất của một bất động sản tại Việt Nam dưới dạng dữ liệu thô.
2. **Biểu diễn nội bộ là gì?**  
   Biểu diễn nội bộ là một vectơ đặc trưng số 11 chiều $x_i \in \mathbb{R}^{11}$ kết hợp giữa giá trị số thực và giá trị định danh đã qua mã hóa số.
3. **Mô hình học được gì từ các ví dụ?**  
   Mô hình học hàm ánh xạ phi tuyến $f_\theta: \mathbb{R}^{11} \rightarrow \mathbb{R}$ – cụ thể là các quy luật định giá bất động sản dựa trên sự kết hợp không gian đặc trưng giữa diện tích, vị trí và cấu trúc nhà.
4. **Mô hình đưa ra quyết định/dự báo nào?**  
   Mô hình đưa ra một số thực $\hat{y}$ đại diện cho giá trị thị trường ước tính của căn nhà (đơn vị: Tỷ VNĐ).
5. **Tại sao hệ thống xử lý được một trường hợp mới chưa từng gặp?**  
   Hệ thống không lưu trữ hay tra cứu lại danh sách dữ liệu cũ. Mô hình Random Forest đã chia không gian đặc trưng thành các vùng quyết định (Decision Regions). Khi có đầu vào mới, hệ thống xác định mẫu mới thuộc vùng quyết định nào và lấy giá trị trung bình đã học của vùng đó để đưa ra dự báo (Generalization Capability).
6. **Thành phần nào của hệ thống được coi là "Thông minh"?**  
   Khả năng **tự học quy luật từ dữ liệu ví dụ lịch sử mà không cần con người lập trình cứng các quy tắc định giá (Hard-coded Rules)**, kết hợp với khả năng **tổng quát hóa để đưa ra dự báo cho các căn nhà mới chưa từng xuất hiện**.
7. **Khái niệm cốt lõi: Trained Model $\neq$ Complete Intelligent System**  
   Một mô hình đã huấn luyện (`model.fit`) chỉ là một thuật toán toán học nằm im trên đĩa cứng. Một **Hệ thống Thông minh Hoàn chỉnh** đòi hỏi toàn bộ hạ tầng xung quanh bao gồm: tiếp nhận dữ liệu từ môi trường, chuẩn hóa biểu diễn, tiền xử lý, thực thi mô hình, trả về kết quả dự báo và tích hợp vào giao diện ứng dụng để hỗ trợ con người ra quyết định.

### 13.2. Kết nối với Lịch sử Phát triển AI (Section 20 – Assignment)

Hệ thống được phát triển trong Assignment 01 nằm ở giai đoạn **Statistical Machine Learning (Học máy Thống kê)** trong tiến trình tiến hóa của Trí tuệ Nhân tạo:

$$\text{Symbolic AI} \rightarrow \mathbf{\text{Statistical ML (Assignment 01)}} \rightarrow \text{Deep Learning} \rightarrow \text{GenAI / Agents}$$

- **Symbolic AI (AI Ký hiệu):** Dựa vào tri thức chuyên gia được viết thành hàng nghìn luật `IF-THEN` cứng.
- **Statistical ML (Hệ thống Assignment 01):** Con người thiết kế đặc trưng (Human-designed Features $x \in \mathbb{R}^{11}$), thuật toán tự học mô hình dự báo từ dữ liệu quan sát.
- **Deep Learning / GenAI:** Hệ thống tự học cả biểu diễn đặc trưng (Learned Representations) từ dữ liệu thô (ảnh, văn bản) mà không cần con người trích xuất đặc trưng thủ công.

---

## 14. Conclusion (Kết luận)

### 14.1. Tổng kết Kết quả Bài tập 01
Bài tập Assignment 01 đã thực hiện thành công việc phát triển một hệ thống thông minh nhỏ hoàn chỉnh tuân thủ nghiêm ngặt 5 bước triết lý:

$$\text{Understand} \rightarrow \text{Represent} \rightarrow \text{Learn} \rightarrow \text{Experiment} \rightarrow \text{Apply}$$

- **Hệ thống đã chọn mô hình Random Forest tối ưu** đạt $R^2 = 0.4459$, MAE = 1.2502 Tỷ VNĐ, vượt xa mô hình cơ sở Baseline ($R^2 = -0.0000$).
- **Thực hiện 3 thí nghiệm khoa học có kiểm soát**, qua đó chứng minh vai trò quyết định của không gian biểu diễn đặc trưng đầy đủ đối với khả năng học của mô hình phi tuyến.
- **Xây dựng ứng dụng hoàn chỉnh** và demo thành công trên 3 kịch bản thực tế.

### 14.2. Định hướng Phát triển trong các Bài tập Tiếp theo
Từ nền tảng biểu diễn dữ liệu bảng và Học máy truyền thống của Assignment 01, hệ thống sẽ tiếp tục nâng cấp trong các bài tập tiếp theo:
- **Assignment 02:** Tối ưu hóa kỹ thuật làm sạch, mã hóa chuẩn (One-Hot Encoding, Target Encoding) và cross-validation.
- **Assignment 03 & 04:** Chuyển đổi biểu diễn sang dữ liệu phi cấu trúc (ảnh nhà, đoạn mô tả văn bản) bằng các mô hình Học sâu (Deep Learning, CNN, Tensor).
- **Assignment 05 & Project:** Tích hợp RAG, Vector Embeddings và LLM Agent để tạo lập Hệ thống Thông minh Đa phương thức hoàn chỉnh.

---
*Báo cáo được tổng hợp đầy đủ theo đúng 14 phần cấu trúc chuẩn trong hướng dẫn Assignment 01 - Intelligent System Development.*
