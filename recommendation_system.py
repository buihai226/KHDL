"""
HỆ THỐNG GỢI Ý PHIM - MOVIE RECOMMENDATION SYSTEM

Các mô hình được triển khai:
1. Content-Based Filtering (CBR)
   - TF-IDF + Cosine Similarity (kNN)
   - Feature-based similarity
   
2. Collaborative Filtering (CF)
   - Item-based CF
   - Matrix Factorization (SVD)
   
3. Hybrid Recommendation System
   - Weighted Hybrid
   - Switching Hybrid
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import warnings
warnings.filterwarnings('ignore')


class ContentBasedRecommender:
    """
    CONTENT-BASED RECOMMENDER (CBR)
    
    Mô hình gợi ý dựa trên nội dung phim:
    - Genres (thể loại)
    - Overview (mô tả)
    - Vote average (rating)
    - Popularity
    """
    
    def __init__(self, movies_df):
        """
        Khởi tạo Content-Based Recommender
        
        Args:
            movies_df: DataFrame chứa thông tin phim
        """
        self.df = movies_df.copy()
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.feature_sim = None
        
    def build_tfidf_model(self):
        """
        XÂY DỰNG MÔ HÌNH TF-IDF
        
        Sử dụng:
        - Genres
        - Overview
        để tạo vector đặc trưng
        """
        print("\n" + "="*70)
        print("XÂY DỰNG MÔ HÌNH TF-IDF")
        print("="*70)
        
        # Tạo soup (kết hợp nhiều features)
        self.df['soup'] = (
            self.df['genres'].fillna('') + ' ' + 
            self.df['overview'].fillna('') + ' ' +
            self.df['title'].fillna('')
        )
        
        # TF-IDF Vectorization
        tfidf = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2
        )
        
        self.tfidf_matrix = tfidf.fit_transform(self.df['soup'])
        
        print(f"TF-IDF Matrix shape: {self.tfidf_matrix.shape}")
        print(f"Số features: {len(tfidf.get_feature_names_out())}")
        
        # Tính Cosine Similarity
        print("\nTính toán Cosine Similarity...")
        self.cosine_sim = linear_kernel(self.tfidf_matrix, self.tfidf_matrix)
        print(f"Cosine Similarity Matrix shape: {self.cosine_sim.shape}")
        
        return self
    
    def build_feature_similarity(self):
        """
        XÂY DỰNG SIMILARITY DỰA TRÊN FEATURES SỐ
        
        Sử dụng:
        - vote_average
        - popularity
        - release_year
        """
        print("\n" + "="*70)
        print("XÂY DỰNG FEATURE-BASED SIMILARITY")
        print("="*70)
        
        # Chọn features
        features = ['vote_average', 'popularity', 'release_year']
        features = [f for f in features if f in self.df.columns]
        
        # Chuẩn hóa
        scaler = MinMaxScaler()
        feature_matrix = scaler.fit_transform(self.df[features].fillna(0))
        
        # Tính similarity
        self.feature_sim = cosine_similarity(feature_matrix)
        
        print(f"Features sử dụng: {features}")
        print(f"Feature Similarity Matrix shape: {self.feature_sim.shape}")
        
        return self
    
    def get_recommendations(self, title, n=10, method='tfidf', weight_rating=True):
        """
        LẤY GỢI Ý PHIM
        
        Args:
            title: Tên phim cần tìm phim tương tự
            n: Số lượng phim gợi ý
            method: 'tfidf' hoặc 'feature'
            weight_rating: Có tính trọng số rating không
            
        Returns:
            DataFrame chứa danh sách phim gợi ý
        """
        # Tìm index của phim
        try:
            idx = self.df[self.df['title'].str.lower() == title.lower()].index[0]
        except IndexError:
            print(f"Không tìm thấy phim: {title}")
            return None
        
        # Lấy similarity scores
        if method == 'tfidf':
            sim_scores = list(enumerate(self.cosine_sim[idx]))
        else:
            sim_scores = list(enumerate(self.feature_sim[idx]))
        
        # Sắp xếp theo similarity
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Lấy top n+1 (bỏ chính nó)
        sim_scores = sim_scores[1:n+11]  # Lấy thêm để filter
        
        # Lấy indices
        movie_indices = [i[0] for i in sim_scores]
        
        # Tạo recommendations DataFrame
        recommendations = self.df.iloc[movie_indices].copy()
        recommendations['similarity_score'] = [i[1] for i in sim_scores]
        
        # Tính weighted score nếu cần
        if weight_rating and 'vote_average' in recommendations.columns:
            # Công thức: weighted_score = similarity * 0.7 + normalized_rating * 0.3
            max_rating = recommendations['vote_average'].max()
            if max_rating > 0:
                recommendations['normalized_rating'] = recommendations['vote_average'] / max_rating
                recommendations['weighted_score'] = (
                    recommendations['similarity_score'] * 0.7 + 
                    recommendations['normalized_rating'] * 0.3
                )
                # Sắp xếp theo weighted_score giảm dần
                recommendations = recommendations.sort_values('weighted_score', ascending=False)
        else:
            # Nếu không dùng weighted, sắp xếp theo similarity_score giảm dần
            recommendations = recommendations.sort_values('similarity_score', ascending=False)
        
        return recommendations.head(n)
    
    def print_recommendations(self, title, n=10):
        """
        In kết quả gợi ý
        """
        print("\n" + "="*70)
        print(f"GỢI Ý PHIM TƯƠNG TỰ: {title}")
        print("="*70)
        
        recs = self.get_recommendations(title, n)
        
        if recs is None:
            return
        
        print(f"\nTop {n} phim được gợi ý:\n")
        
        for i, row in enumerate(recs.iterrows(), 1):
            movie = row[1]
            print(f"{i}. {movie['title']}")
            print(f"   Rating: {movie['vote_average']:.1f}/10")
            print(f"   Genres: {movie['genres']}")
            print(f"   Similarity: {movie['similarity_score']:.3f}")
            if 'weighted_score' in movie:
                print(f"   Weighted Score: {movie['weighted_score']:.3f}")
            print()


class ItemBasedCF:
    """
    ITEM-BASED COLLABORATIVE FILTERING
    
    Mô hình CF dựa trên tương đồng giữa các phim
    Sử dụng user-item rating matrix
    """
    
    def __init__(self, movies_df):
        self.df = movies_df.copy()
        self.user_item_matrix = None
        self.item_similarity = None
        
    def create_synthetic_ratings(self, n_users=1000, rating_density=0.1):
        """
        TẠO DỮ LIỆU RATING GIẢ LẬP
        
        (Trong thực tế cần có dữ liệu user-item-rating thật)
        
        Args:
            n_users: Số lượng user giả lập
            rating_density: Mật độ rating (0.1 = 10% tương tác)
        """
        print("\n" + "="*70)
        print("TẠO DỮ LIỆU USER-ITEM RATING GIẢ LẬP")
        print("="*70)
        print("Lưu ý: Đây là dữ liệu synthetic để demo CF")
        print("    Trong thực tế cần thu thập rating từ users thật\n")
        
        n_movies = len(self.df)
        n_ratings = int(n_users * n_movies * rating_density)
        
        # Tạo random ratings
        user_ids = np.random.randint(0, n_users, n_ratings)
        movie_indices = np.random.randint(0, n_movies, n_ratings)
        
        # Rating dựa trên vote_average của phim + noise
        base_ratings = self.df.iloc[movie_indices]['vote_average'].values
        noise = np.random.normal(0, 1, n_ratings)
        ratings = np.clip(base_ratings + noise, 0, 10)
        
        # Tạo DataFrame
        ratings_df = pd.DataFrame({
            'user_id': user_ids,
            'movie_id': movie_indices,
            'rating': ratings
        })
        
        # Tạo user-item matrix
        self.user_item_matrix = ratings_df.pivot_table(
            index='user_id',
            columns='movie_id',
            values='rating'
        ).fillna(0)
        
        print(f"User-Item Matrix shape: {self.user_item_matrix.shape}")
        print(f"Số users: {n_users}")
        print(f"Số movies: {n_movies}")
        print(f"Số ratings: {n_ratings}")
        print(f"Sparsity: {(1 - n_ratings/(n_users*n_movies))*100:.2f}%")
        
        return self
    
    def compute_item_similarity(self):
        """
        TÍNH TOÁN ITEM SIMILARITY
        
        Dựa trên cosine similarity của rating patterns
        """
        print("\nTính toán Item Similarity...")
        
        # Transpose để có item x user
        item_user_matrix = self.user_item_matrix.T
        
        # Tính cosine similarity
        self.item_similarity = cosine_similarity(item_user_matrix)
        
        print(f"Item Similarity Matrix shape: {self.item_similarity.shape}")
        
        return self
    
    def get_recommendations(self, movie_title, n=10):
        """
        GỢI Ý DỰA TRÊN ITEM-BASED CF
        """
        try:
            idx = self.df[self.df['title'].str.lower() == movie_title.lower()].index[0]
        except IndexError:
            print(f"Không tìm thấy phim: {movie_title}")
            return None
        
        # Lấy similarity scores
        sim_scores = list(enumerate(self.item_similarity[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:n+1]
        
        movie_indices = [i[0] for i in sim_scores]
        
        recommendations = self.df.iloc[movie_indices].copy()
        recommendations['similarity_score'] = [i[1] for i in sim_scores]
        
        return recommendations


class MatrixFactorizationCF:
    """
    MATRIX FACTORIZATION (SVD)
    
    Collaborative Filtering sử dụng SVD
    để tìm latent factors
    """
    
    def __init__(self, movies_df):
        self.df = movies_df.copy()
        self.user_item_matrix = None
        self.predicted_ratings = None
        self.U = None
        self.sigma = None
        self.Vt = None
        
    def create_synthetic_ratings(self, n_users=1000, rating_density=0.1):
        """Tạo dữ liệu rating giả lập"""
        print("\n" + "="*70)
        print("MATRIX FACTORIZATION - TẠO DỮ LIỆU")
        print("="*70)
        
        n_movies = len(self.df)
        n_ratings = int(n_users * n_movies * rating_density)
        
        user_ids = np.random.randint(0, n_users, n_ratings)
        movie_indices = np.random.randint(0, n_movies, n_ratings)
        
        base_ratings = self.df.iloc[movie_indices]['vote_average'].values
        noise = np.random.normal(0, 1, n_ratings)
        ratings = np.clip(base_ratings + noise, 0, 10)
        
        ratings_df = pd.DataFrame({
            'user_id': user_ids,
            'movie_id': movie_indices,
            'rating': ratings
        })
        
        self.user_item_matrix = ratings_df.pivot_table(
            index='user_id',
            columns='movie_id',
            values='rating'
        ).fillna(0)
        
        print(f"Matrix shape: {self.user_item_matrix.shape}")
        
        return self
    
    def train_svd(self, n_factors=50):
        """
        HUẤN LUYỆN MÔ HÌNH SVD
        
        Args:
            n_factors: Số latent factors
        """
        print("\n" + "="*70)
        print(f"HUẤN LUYỆN SVD VỚI {n_factors} LATENT FACTORS")
        print("="*70)
        
        # SVD Decomposition
        R = self.user_item_matrix.values
        
        # Normalize
        user_ratings_mean = np.mean(R, axis=1)
        R_normalized = R - user_ratings_mean.reshape(-1, 1)
        
        # SVD
        U, sigma, Vt = svds(R_normalized, k=n_factors)
        
        # Lưu lại
        self.U = U
        self.sigma = np.diag(sigma)
        self.Vt = Vt
        
        # Predict ratings
        self.predicted_ratings = np.dot(np.dot(U, self.sigma), Vt) + user_ratings_mean.reshape(-1, 1)
        
        print(f"U shape: {U.shape}")
        print(f"Sigma shape: {self.sigma.shape}")
        print(f"Vt shape: {Vt.shape}")
        print(f"Predicted ratings shape: {self.predicted_ratings.shape}")
        
        return self
    
    def get_recommendations_for_user(self, user_id, n=10):
        """
        GỢI Ý CHO USER CỤ THỂ
        """
        if self.predicted_ratings is None:
            print("Chưa train model! Hãy chạy train_svd() trước")
            return None
        
        if user_id >= len(self.predicted_ratings):
            print(f"User ID {user_id} không tồn tại")
            return None
        
        # Lấy predicted ratings của user
        user_ratings = self.predicted_ratings[user_id]
        
        # Sắp xếp
        top_indices = user_ratings.argsort()[::-1][:n]
        
        recommendations = self.df.iloc[top_indices].copy()
        recommendations['predicted_rating'] = user_ratings[top_indices]
        
        return recommendations


class HybridRecommender:
    """
    HYBRID RECOMMENDATION SYSTEM
    
    Kết hợp Content-Based và Collaborative Filtering
    """
    
    def __init__(self, movies_df):
        self.df = movies_df.copy()
        self.cbr = ContentBasedRecommender(movies_df)
        self.cf = ItemBasedCF(movies_df)
        
    def build_models(self):
        """Xây dựng cả 2 mô hình"""
        print("\n" + "="*70)
        print("XÂY DỰNG HYBRID RECOMMENDATION SYSTEM")
        print("="*70)
        
        # Build CBR
        print("\n1. XÂY DỰNG CONTENT-BASED MODEL")
        self.cbr.build_tfidf_model()
        self.cbr.build_feature_similarity()
        
        # Build CF
        print("\n2. XÂY DỰNG COLLABORATIVE FILTERING MODEL")
        self.cf.create_synthetic_ratings(n_users=500, rating_density=0.15)
        self.cf.compute_item_similarity()
        
        print("\nHOÀN THÀNH XÂY DỰNG HYBRID SYSTEM!")
        
        return self
    
    def get_weighted_hybrid_recommendations(self, title, n=10, alpha=0.6):
        """
        WEIGHTED HYBRID
        
        Score = alpha * CBR + (1-alpha) * CF
        
        Args:
            title: Tên phim
            n: Số lượng gợi ý
            alpha: Trọng số cho CBR (0-1)
        """
        print("\n" + "="*70)
        print(f"WEIGHTED HYBRID (α={alpha})")
        print("="*70)
        print(f"Công thức: Score = {alpha:.1f} × CBR + {1-alpha:.1f} × CF\n")
        
        # Lấy recommendations từ CBR
        cbr_recs = self.cbr.get_recommendations(title, n=50, weight_rating=False)
        if cbr_recs is None:
            return None
        
        # Lấy recommendations từ CF
        cf_recs = self.cf.get_recommendations(title, n=50)
        if cf_recs is None:
            return None
        
        # Normalize scores
        cbr_recs['cbr_score'] = (cbr_recs['similarity_score'] - cbr_recs['similarity_score'].min()) / \
                                 (cbr_recs['similarity_score'].max() - cbr_recs['similarity_score'].min())
        
        cf_recs['cf_score'] = (cf_recs['similarity_score'] - cf_recs['similarity_score'].min()) / \
                               (cf_recs['similarity_score'].max() - cf_recs['similarity_score'].min())
        
        # Merge
        hybrid_recs = cbr_recs[['title', 'genres', 'vote_average', 'cbr_score']].merge(
            cf_recs[['title', 'cf_score']],
            on='title',
            how='outer'
        ).fillna(0)
        
        # Calculate weighted score
        hybrid_recs['hybrid_score'] = alpha * hybrid_recs['cbr_score'] + (1-alpha) * hybrid_recs['cf_score']
        
        # Sort and return
        hybrid_recs = hybrid_recs.sort_values('hybrid_score', ascending=False).head(n)
        
        return hybrid_recs
    
    def get_switching_hybrid_recommendations(self, title, n=10, user_interactions=0):
        """
        SWITCHING HYBRID
        
        - Nếu user mới (ít tương tác) → dùng CBR
        - Nếu user cũ (nhiều tương tác) → dùng CF
        
        Args:
            user_interactions: Số lượng tương tác của user
        """
        print("\n" + "="*70)
        print("SWITCHING HYBRID")
        print("="*70)
        
        threshold = 10  # Ngưỡng chuyển đổi
        
        if user_interactions < threshold:
            print(f"User mới ({user_interactions} tương tác) -> Sử dụng CONTENT-BASED\n")
            return self.cbr.get_recommendations(title, n)
        else:
            print(f"User cũ ({user_interactions} tương tác) -> Sử dụng COLLABORATIVE FILTERING\n")
            return self.cf.get_recommendations(title, n)


def main():
    """
    HÀM MAIN - DEMO HỆ THỐNG GỢI Ý
    """
    print("\n" + "="*70)
    print("        HỆ THỐNG GỢI Ý PHIM - MOVIE RECOMMENDATION SYSTEM")
    print("="*70)
    
    # Load data
    print("\nLoading dữ liệu...")
    df = pd.read_csv('movies_cleaned_data.csv', encoding='utf-8-sig')
    print(f"Đã load {len(df)} phim")
    
    # ==================================================
    # 1. CONTENT-BASED RECOMMENDER
    # ==================================================
    print("\n\n" + "="*70)
    print("1. CONTENT-BASED RECOMMENDER (CBR)")
    print("="*70)
    
    cbr = ContentBasedRecommender(df)
    cbr.build_tfidf_model()
    cbr.build_feature_similarity()
    
    # Demo
    test_movie = df.iloc[0]['title']
    cbr.print_recommendations(test_movie, n=5)
    
    # ==================================================
    # 2. ITEM-BASED COLLABORATIVE FILTERING
    # ==================================================
    print("\n\n" + "="*70)
    print("2. ITEM-BASED COLLABORATIVE FILTERING (CF)")
    print("="*70)
    
    cf = ItemBasedCF(df)
    cf.create_synthetic_ratings(n_users=500, rating_density=0.15)
    cf.compute_item_similarity()
    
    print(f"\nGợi ý CF cho phim: {test_movie}")
    cf_recs = cf.get_recommendations(test_movie, n=5)
    if cf_recs is not None:
        print(cf_recs[['title', 'genres', 'vote_average', 'similarity_score']])
    
    # ==================================================
    # 3. MATRIX FACTORIZATION (SVD)
    # ==================================================
    print("\n\n" + "="*70)
    print("3. MATRIX FACTORIZATION (SVD)")
    print("="*70)
    
    mf = MatrixFactorizationCF(df)
    mf.create_synthetic_ratings(n_users=500, rating_density=0.15)
    mf.train_svd(n_factors=50)
    
    print(f"\nGợi ý cho User ID 0:")
    mf_recs = mf.get_recommendations_for_user(user_id=0, n=5)
    if mf_recs is not None:
        print(mf_recs[['title', 'genres', 'vote_average', 'predicted_rating']])
    
    # ==================================================
    # 4. HYBRID RECOMMENDATION SYSTEM
    # ==================================================
    print("\n\n" + "="*70)
    print("4. HYBRID RECOMMENDATION SYSTEM")
    print("="*70)
    
    hybrid = HybridRecommender(df)
    hybrid.build_models()
    
    # Weighted Hybrid
    print("\nWEIGHTED HYBRID (α=0.6)")
    weighted_recs = hybrid.get_weighted_hybrid_recommendations(test_movie, n=5, alpha=0.6)
    if weighted_recs is not None:
        print(weighted_recs[['title', 'genres', 'vote_average', 'hybrid_score']])
    
    # Switching Hybrid
    print("\nSWITCHING HYBRID")
    print("\nUser mới (5 tương tác):")
    switching_recs_new = hybrid.get_switching_hybrid_recommendations(test_movie, n=3, user_interactions=5)
    if switching_recs_new is not None:
        print(switching_recs_new[['title', 'genres', 'vote_average']].head(3))
    
    print("\nUser cũ (50 tương tác):")
    switching_recs_old = hybrid.get_switching_hybrid_recommendations(test_movie, n=3, user_interactions=50)
    if switching_recs_old is not None:
        print(switching_recs_old[['title', 'genres', 'vote_average']].head(3))
    
    # ==================================================
    # TÓM TẮT
    # ==================================================
    print("\n\n" + "="*70)
    print("HOÀN THÀNH DEMO HỆ THỐNG GỢI Ý!")
    print("="*70)
    print("\nCÁC MÔ HÌNH ĐÃ TRIỂN KHAI:")
    print("  1. Content-Based Recommender (TF-IDF + Cosine Similarity)")
    print("  2. Item-Based Collaborative Filtering")
    print("  3. Matrix Factorization (SVD)")
    print("  4. Hybrid System (Weighted + Switching)")
    print("\nCác mô hình đã sẵn sàng để tích hợp vào ứng dụng!")


if __name__ == "__main__":
    main()
