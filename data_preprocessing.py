"""
Script tiền xử lý dữ liệu phim
Thực hiện các tác vụ:
1. Xử lý Missing values
2. Loại bỏ Duplicates
3. Chuẩn hóa dữ liệu
4. Xử lý Outliers
5. Vector hóa text (TF-IDF)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class MovieDataPreprocessor:
    def __init__(self, input_file='movies_raw_data.csv'):
        """
        Khởi tạo preprocessor
        
        Args:
            input_file: File dữ liệu raw cần xử lý
        """
        self.input_file = input_file
        self.df = None
        self.df_cleaned = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """
        Load dữ liệu từ CSV
        """
        print("=" * 70)
        print("BƯỚC 1: LOAD DỮ LIỆU")
        print("=" * 70)
        
        try:
            self.df = pd.read_csv(self.input_file, encoding='utf-8-sig')
            print(f"Đã load {len(self.df)} phim từ {self.input_file}")
            print(f"Số features: {len(self.df.columns)}")
            print(f"Features: {', '.join(self.df.columns.tolist())}")
            
            # Hiển thị thông tin cơ bản
            print(f"\nThông tin dữ liệu:")
            print(self.df.info())
            
            return self.df
            
        except FileNotFoundError:
            print(f"Lỗi: Không tìm thấy file {self.input_file}")
            print("Hãy chạy crawl_movie_data.py trước!")
            return None
    
    def handle_missing_values(self):
        """
        TÁC VỤ 1: Xử lý Missing Values
        """
        print("\n" + "=" * 70)
        print("TÁC VỤ 1: XỬ LÝ MISSING VALUES")
        print("=" * 70)
        
        # Kiểm tra missing values
        missing_before = self.df.isnull().sum()
        print("\nMissing values trước khi xử lý:")
        print(missing_before[missing_before > 0])
        
        # Tạo bản copy để xử lý
        df_temp = self.df.copy()
        
        # Xử lý từng loại column
        
        # 1. Text columns - Fill với empty string
        text_columns = ['overview', 'tagline', 'homepage', 'genres']
        for col in text_columns:
            if col in df_temp.columns:
                df_temp[col].fillna('', inplace=True)
                print(f"{col}: Điền giá trị rỗng bằng ''")
        
        # 2. Numeric columns - Fill với 0 hoặc median
        numeric_fill_zero = ['budget', 'revenue', 'runtime']
        for col in numeric_fill_zero:
            if col in df_temp.columns:
                df_temp[col].fillna(0, inplace=True)
                print(f"{col}: Điền giá trị rỗng bằng 0")
        
        # 3. Rating columns - Fill với median
        rating_columns = ['vote_average', 'vote_count', 'popularity']
        for col in rating_columns:
            if col in df_temp.columns:
                median_val = df_temp[col].median()
                df_temp[col].fillna(median_val, inplace=True)
                print(f"{col}: Điền giá trị rỗng bằng median ({median_val:.2f})")
        
        # 4. Date columns - Xóa rows nếu thiếu
        if 'release_date' in df_temp.columns:
            before_count = len(df_temp)
            df_temp = df_temp.dropna(subset=['release_date'])
            dropped = before_count - len(df_temp)
            print(f"release_date: Xóa {dropped} phim không có ngày phát hành")
        
        # 5. Xóa các rows còn missing values quan trọng
        critical_columns = ['title', 'id']
        df_temp = df_temp.dropna(subset=critical_columns)
        
        # Kiểm tra sau khi xử lý
        missing_after = df_temp.isnull().sum()
        print(f"\nKết quả: Còn {missing_after.sum()} missing values")
        print(f"Số phim sau xử lý: {len(df_temp)} (mất {len(self.df) - len(df_temp)} phim)")
        
        self.df_cleaned = df_temp
        return df_temp
    
    def remove_duplicates(self):
        """
        TÁC VỤ 2: Loại bỏ Duplicates
        """
        print("\n" + "=" * 70)
        print("TÁC VỤ 2: LOẠI BỎ DUPLICATES")
        print("=" * 70)
        
        before_count = len(self.df_cleaned)
        
        # 1. Loại bỏ duplicate dựa trên movie ID (key chính)
        self.df_cleaned = self.df_cleaned.drop_duplicates(subset=['id'], keep='first')
        duplicates_id = before_count - len(self.df_cleaned)
        print(f"Loại bỏ {duplicates_id} phim duplicate theo ID")
        
        # 2. Loại bỏ duplicate dựa trên title + release_date
        before_count2 = len(self.df_cleaned)
        self.df_cleaned = self.df_cleaned.drop_duplicates(
            subset=['title', 'release_date'], 
            keep='first'
        )
        duplicates_title = before_count2 - len(self.df_cleaned)
        print(f"Loại bỏ {duplicates_title} phim duplicate theo title + release_date")
        
        print(f"\nTổng số phim sau khi loại bỏ duplicates: {len(self.df_cleaned)}")
        print(f"Đã loại bỏ {before_count - len(self.df_cleaned)} duplicates")
        
        return self.df_cleaned
    
    def normalize_data(self):
        """
        TÁC VỤ 3: Chuẩn hóa dữ liệu
        """
        print("\n" + "=" * 70)
        print("TÁC VỤ 3: CHUẨN HÓA DỮ LIỆU")
        print("=" * 70)
        
        # Các cột số cần chuẩn hóa
        numeric_columns = ['vote_average', 'vote_count', 'popularity', 
                          'runtime', 'budget', 'revenue']
        
        # Lọc các cột tồn tại
        existing_columns = [col for col in numeric_columns if col in self.df_cleaned.columns]
        
        print(f"\nChuẩn hóa {len(existing_columns)} cột số:")
        
        # Tạo các cột normalized mới (giữ nguyên cột gốc)
        for col in existing_columns:
            # Min-Max Scaling (0-1) cho dễ hiểu
            scaler = MinMaxScaler()
            self.df_cleaned[f'{col}_normalized'] = scaler.fit_transform(
                self.df_cleaned[[col]]
            )
            
            print(f"{col}:")
            print(f"  - Min: {self.df_cleaned[col].min():.2f} -> 0.00")
            print(f"  - Max: {self.df_cleaned[col].max():.2f} -> 1.00")
            print(f"  - Lưu vào: {col}_normalized")
        
        print(f"\nĐã tạo {len(existing_columns)} cột normalized")
        
        return self.df_cleaned
    
    def handle_outliers(self):
        """
        TÁC VỤ 4: Xử lý Outliers (sử dụng IQR method)
        """
        print("\n" + "=" * 70)
        print("TÁC VỤ 4: XỬ LÝ OUTLIERS")
        print("=" * 70)
        
        # Các cột cần xử lý outliers
        outlier_columns = ['vote_count', 'popularity', 'runtime', 'budget', 'revenue']
        outlier_columns = [col for col in outlier_columns if col in self.df_cleaned.columns]
        
        print(f"\nPhát hiện outliers cho {len(outlier_columns)} cột:\n")
        
        outlier_stats = {}
        
        for col in outlier_columns:
            # Tính IQR
            Q1 = self.df_cleaned[col].quantile(0.25)
            Q3 = self.df_cleaned[col].quantile(0.75)
            IQR = Q3 - Q1
            
            # Xác định boundaries
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Đếm outliers
            outliers = self.df_cleaned[
                (self.df_cleaned[col] < lower_bound) | 
                (self.df_cleaned[col] > upper_bound)
            ]
            
            outlier_count = len(outliers)
            outlier_percentage = (outlier_count / len(self.df_cleaned)) * 100
            
            print(f"{col}:")
            print(f"  - Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
            print(f"  - Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
            print(f"  - Outliers: {outlier_count} ({outlier_percentage:.2f}%)")
            
            # Tạo cột đánh dấu outliers (không xóa, chỉ đánh dấu)
            self.df_cleaned[f'{col}_is_outlier'] = (
                (self.df_cleaned[col] < lower_bound) | 
                (self.df_cleaned[col] > upper_bound)
            )
            
            # Cap outliers (thay thế bằng boundary values)
            self.df_cleaned[f'{col}_capped'] = self.df_cleaned[col].clip(
                lower=lower_bound, 
                upper=upper_bound
            )
            
            outlier_stats[col] = {
                'count': outlier_count,
                'percentage': outlier_percentage,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
        
        print(f"\nĐã xử lý outliers cho {len(outlier_columns)} cột")
        print(f"Tạo cột '_is_outlier' (đánh dấu) và '_capped' (giá trị đã cap)")
        
        return self.df_cleaned
    
    def vectorize_text(self):
        """
        TÁC VỤ 5: Vector hóa text (TF-IDF)
        """
        print("\n" + "=" * 70)
        print("TÁC VỤ 5: VECTOR HÓA TEXT (TF-IDF)")
        print("=" * 70)
        
        # 1. Vector hóa Overview (mô tả phim)
        print("\nVector hóa OVERVIEW:")
        
        # Xử lý overview: lấy các overview không rỗng
        overview_texts = self.df_cleaned['overview'].fillna('').tolist()
        
        # TF-IDF cho overview
        tfidf_overview = TfidfVectorizer(
            max_features=100,  # Top 100 từ quan trọng nhất
            stop_words='english',
            ngram_range=(1, 2),  # unigrams và bigrams
            min_df=2  # Từ xuất hiện ít nhất 2 lần
        )
        
        overview_vectors = tfidf_overview.fit_transform(overview_texts)
        
        print(f"Shape: {overview_vectors.shape}")
        print(f"Top 20 features: {tfidf_overview.get_feature_names_out()[:20].tolist()}")
        
        # Lưu ma trận sparse thành DataFrame
        overview_df = pd.DataFrame(
            overview_vectors.toarray(),
            columns=[f'overview_tfidf_{i}' for i in range(overview_vectors.shape[1])]
        )
        
        # 2. Vector hóa Genres
        print("\nVector hóa GENRES:")
        
        genre_texts = self.df_cleaned['genres'].fillna('').tolist()
        
        tfidf_genres = TfidfVectorizer(
            max_features=50,
            stop_words=None,
            ngram_range=(1, 1)
        )
        
        genre_vectors = tfidf_genres.fit_transform(genre_texts)
        
        print(f"Shape: {genre_vectors.shape}")
        print(f"Genres features: {tfidf_genres.get_feature_names_out()[:20].tolist()}")
        
        # Lưu genres vectors
        genres_df = pd.DataFrame(
            genre_vectors.toarray(),
            columns=[f'genre_tfidf_{i}' for i in range(genre_vectors.shape[1])]
        )
        
        # 3. Kết hợp tất cả
        self.df_cleaned = pd.concat([
            self.df_cleaned.reset_index(drop=True),
            overview_df,
            genres_df
        ], axis=1)
        
        print(f"\nĐã vector hóa:")
        print(f"  - Overview: {overview_vectors.shape[1]} features")
        print(f"  - Genres: {genre_vectors.shape[1]} features")
        print(f"  - Tổng features mới: {overview_vectors.shape[1] + genre_vectors.shape[1]}")
        
        return self.df_cleaned
    
    def create_final_features(self):
        """
        Tạo các features bổ sung hữu ích cho recommendation
        """
        print("\n" + "=" * 70)
        print("TẠO FEATURES BỔ SUNG")
        print("=" * 70)
        
        # 1. Extract year từ release_date
        if 'release_date' in self.df_cleaned.columns:
            self.df_cleaned['release_year'] = pd.to_datetime(
                self.df_cleaned['release_date'], 
                errors='coerce'
            ).dt.year
            print("Tạo feature: release_year")
        
        # 2. Tạo rating categories
        if 'vote_average' in self.df_cleaned.columns:
            self.df_cleaned['rating_category'] = pd.cut(
                self.df_cleaned['vote_average'],
                bins=[0, 5, 7, 8, 10],
                labels=['Poor', 'Average', 'Good', 'Excellent']
            )
            print("Tạo feature: rating_category")
        
        # 3. Tạo popularity tier
        if 'popularity' in self.df_cleaned.columns:
            self.df_cleaned['popularity_tier'] = pd.qcut(
                self.df_cleaned['popularity'],
                q=4,
                labels=['Low', 'Medium', 'High', 'Very High'],
                duplicates='drop'
            )
            print("Tạo feature: popularity_tier")
        
        # 4. Tính ROI (Return on Investment)
        if 'revenue' in self.df_cleaned.columns and 'budget' in self.df_cleaned.columns:
            self.df_cleaned['roi'] = (
                (self.df_cleaned['revenue'] - self.df_cleaned['budget']) / 
                (self.df_cleaned['budget'] + 1)  # +1 để tránh chia cho 0
            ) * 100
            self.df_cleaned['roi'].fillna(0, inplace=True)
            print("Tạo feature: roi (Return on Investment %)")
        
        # 5. Genre count
        if 'genres' in self.df_cleaned.columns:
            self.df_cleaned['genre_count'] = self.df_cleaned['genres'].apply(
                lambda x: len(x.split(',')) if x else 0
            )
            print("Tạo feature: genre_count")
        
        print(f"\nTổng số features hiện tại: {len(self.df_cleaned.columns)}")
        
        return self.df_cleaned
    
    def save_cleaned_data(self, output_file='movies_cleaned_data.csv'):
        """
        Lưu dữ liệu đã xử lý
        """
        print("\n" + "=" * 70)
        print("LƯU DỮ LIỆU ĐÃ XỬ LÝ")
        print("=" * 70)
        
        self.df_cleaned.to_csv(output_file, index=False, encoding='utf-8-sig')
        
        print(f"Đã lưu vào: {output_file}")
        print(f"Số phim: {len(self.df_cleaned)}")
        print(f"Số features: {len(self.df_cleaned.columns)}")
        
        return output_file
    
    def extract_features_for_recommendation(self, output_file='movies_features_for_recommendation.csv'):
        """
        Trích xuất 8 đặc trưng quan trọng nhất cho Recommendation System
        
        8 Features được chọn:
        1. id - Định danh phim (bắt buộc)
        2. title - Tên phim (để hiển thị)
        3. genres - Thể loại (Content-based filtering)
        4. overview - Mô tả nội dung (Content-based filtering)
        5. vote_average - Điểm đánh giá (Rating-based filtering)
        6. vote_count - Số lượt đánh giá (Popularity & confidence)
        7. popularity - Độ phổ biến (Popularity-based filtering)
        8. release_year - Năm phát hành (Time-based filtering)
        """
        print("\n" + "=" * 70)
        print("TRÍCH XUẤT 8 ĐẶC TRƯNG QUAN TRỌNG NHẤT")
        print("=" * 70)
        
        # Danh sách 8 features quan trọng
        important_features = [
            'id',
            'title', 
            'genres',
            'overview',
            'vote_average',
            'vote_count',
            'popularity',
            'release_year'
        ]
        
        # Kiểm tra features tồn tại
        available_features = [f for f in important_features if f in self.df_cleaned.columns]
        missing_features = [f for f in important_features if f not in self.df_cleaned.columns]
        
        if missing_features:
            print(f"Thiếu features: {missing_features}")
            print(f"Sử dụng {len(available_features)} features có sẵn")
        
        # Tạo DataFrame với các features được chọn
        df_recommendation = self.df_cleaned[available_features].copy()
        
        # Làm sạch thêm cho recommendation
        print("\nLàm sạch dữ liệu cho recommendation:")
        
        # 1. Loại bỏ phim không có overview (quan trọng cho content-based)
        if 'overview' in df_recommendation.columns:
            before = len(df_recommendation)
            df_recommendation = df_recommendation[df_recommendation['overview'].str.strip() != '']
            removed = before - len(df_recommendation)
            print(f"Loại bỏ {removed} phim không có overview")
        
        # 2. Loại bỏ phim không có genres
        if 'genres' in df_recommendation.columns:
            before = len(df_recommendation)
            df_recommendation = df_recommendation[df_recommendation['genres'].str.strip() != '']
            removed = before - len(df_recommendation)
            print(f"Loại bỏ {removed} phim không có genres")
        
        # 3. Chỉ giữ phim có vote_count >= 10 (độ tin cậy)
        if 'vote_count' in df_recommendation.columns:
            before = len(df_recommendation)
            df_recommendation = df_recommendation[df_recommendation['vote_count'] >= 10]
            removed = before - len(df_recommendation)
            print(f"Loại bỏ {removed} phim có vote_count < 10")
        
        # 4. Reset index
        df_recommendation = df_recommendation.reset_index(drop=True)
        
        # Lưu file
        df_recommendation.to_csv(output_file, index=False, encoding='utf-8-sig')
        
        print(f"\nĐã lưu {len(df_recommendation)} phim vào: {output_file}")
        print(f"\n8 Đặc trưng được chọn:")
        for i, feature in enumerate(available_features, 1):
            print(f"  {i}. {feature}")
        
        # Hiển thị thống kê
        print(f"\nThống kê nhanh:")
        if 'vote_average' in df_recommendation.columns:
            print(f"  - Điểm trung bình: {df_recommendation['vote_average'].mean():.2f}")
        if 'popularity' in df_recommendation.columns:
            print(f"  - Popularity trung bình: {df_recommendation['popularity'].mean():.2f}")
        if 'release_year' in df_recommendation.columns:
            print(f"  - Năm phát hành: {df_recommendation['release_year'].min():.0f} - {df_recommendation['release_year'].max():.0f}")
        
        # Hiển thị mẫu
        print(f"\nMẫu dữ liệu (5 phim đầu):")
        print(df_recommendation[['title', 'genres', 'vote_average', 'release_year']].head())
        
        return df_recommendation
    
    def generate_report(self):
        """
        Tạo báo cáo tổng kết
        """
        print("\n" + "=" * 70)
        print("BÁO CÁO TỔNG KẾT TIỀN XỬ LÝ DỮ LIỆU")
        print("=" * 70)
        
        report = f"""
        
DỮ LIỆU GỐC:
  - Số phim ban đầu: {len(self.df)}
  - Số features ban đầu: {len(self.df.columns)}

DỮ LIỆU SAU XỬ LÝ:
  - Số phim còn lại: {len(self.df_cleaned)}
  - Số features cuối cùng: {len(self.df_cleaned.columns)}
  - Phim bị loại bỏ: {len(self.df) - len(self.df_cleaned)}

CÁC TÁC VỤ ĐÃ THỰC HIỆN:
  1. Xử lý Missing Values
  2. Loại bỏ Duplicates
  3. Chuẩn hóa dữ liệu (Normalization)
  4. Xử lý Outliers (IQR method)
  5. Vector hóa Text (TF-IDF)

TOP 10 FEATURES QUAN TRỌNG:
  - id, title, overview, genres
  - vote_average, vote_count, popularity
  - release_date, release_year
  - rating_category, popularity_tier
  
DỮ LIỆU SẴN SÀNG CHO:
  - Phân tích & Visualization
  - Xây dựng Recommendation Models
  - Machine Learning Tasks
        """
        
        print(report)
        
        # Lưu báo cáo
        with open('preprocessing_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("\nBáo cáo đã được lưu: preprocessing_report.txt")


def main():
    """
    Hàm main để chạy toàn bộ quy trình tiền xử lý
    """
    print("\n" + "=" * 70)
    print("        TIỀN XỬ LÝ DỮ LIỆU PHIM - MOVIE RECOMMENDATION")
    print("=" * 70)
    
    start_time = datetime.now()
    print(f"\nBắt đầu: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Khởi tạo preprocessor
    preprocessor = MovieDataPreprocessor('movies_raw_data.csv')
    
    # Thực hiện các bước
    try:
        # 1. Load data
        df = preprocessor.load_data()
        if df is None:
            return
        
        # 2. Xử lý missing values
        preprocessor.handle_missing_values()
        
        # 3. Loại bỏ duplicates
        preprocessor.remove_duplicates()
        
        # 4. Chuẩn hóa dữ liệu
        preprocessor.normalize_data()
        
        # 5. Xử lý outliers
        preprocessor.handle_outliers()
        
        # 6. Vector hóa text
        preprocessor.vectorize_text()
        
        # 7. Tạo features bổ sung
        preprocessor.create_final_features()
        
        # 8. Lưu dữ liệu
        preprocessor.save_cleaned_data()
        
        # 9. Tạo báo cáo
        preprocessor.generate_report()
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print("\n" + "=" * 70)
        print(f"Kết thúc: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Thời gian xử lý: {duration:.2f} giây")
        print("  - movies_features_for_recommendation.csv (8 features cho recommendation)")
        print("  - preprocessing_report.txt (báo cáo chi tiết)")
        print("\nBước tiếp theo: Xây dựng Recommendation System")
        print("  - movies_cleaned_data.csv (dữ liệu đã xử lý)")
        print("  - preprocessing_report.txt (báo cáo chi tiết)")
        print("\nBước tiếp theo: Phân tích & Visualization")
        
    except Exception as e:
        print(f"\nLỗi: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
