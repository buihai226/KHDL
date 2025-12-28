"""
HỆ THỐNG GỢI Ý PHIM - MOVIE RECOMMENDATION SYSTEM
Giao diện Streamlit

Tác giả: [Tên của bạn]
Dự án: Final Project - Khai phá dữ liệu
"""

import streamlit as st
import pandas as pd
import numpy as np
from recommendation_system import (
    ContentBasedRecommender,
    ItemBasedCF,
    MatrixFactorizationCF,
    HybridRecommender
)
import warnings
warnings.filterwarnings('ignore')

# Cấu hình trang
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS tùy chỉnh
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
    .movie-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin-bottom: 1rem;
        box-shadow: 2px 2px 8px rgba(0,0,0,0.1);
        color: #2c3e50;
    }
    .movie-card h3 {
        color: #1a1a1a;
    }
    .movie-card p {
        color: #2c3e50;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load dữ liệu phim"""
    df = pd.read_csv('movies_cleaned_data.csv', encoding='utf-8-sig')
    return df


@st.cache_resource
def build_models(df):
    """Xây dựng các mô hình (cache để không phải train lại)"""
    with st.spinner('Đang xây dựng các mô hình...'):
        # Content-Based
        cbr = ContentBasedRecommender(df)
        cbr.build_tfidf_model()
        cbr.build_feature_similarity()
        
        # Item-Based CF
        cf = ItemBasedCF(df)
        cf.create_synthetic_ratings(n_users=500, rating_density=0.15)
        cf.compute_item_similarity()
        
        # Matrix Factorization
        mf = MatrixFactorizationCF(df)
        mf.create_synthetic_ratings(n_users=500, rating_density=0.15)
        mf.train_svd(n_factors=50)
        
        # Hybrid
        hybrid = HybridRecommender(df)
        hybrid.cbr = cbr
        hybrid.cf = cf
        
    return cbr, cf, mf, hybrid


def display_movie_card(movie, rank, score_type='similarity_score'):
    """Hiển thị thông tin phim dạng card"""
    with st.container():
        # Tạo 2 cột: cột trái cho poster, cột phải cho info
        col1, col2 = st.columns([1, 3])
        
        with col1:
            # Hiển thị poster nếu có
            if 'poster_path' in movie and movie['poster_path'] and str(movie['poster_path']) != 'nan':
                poster_url = f"https://image.tmdb.org/t/p/w500{movie['poster_path']}"
                try:
                    st.image(poster_url, use_container_width=True)
                except:
                    st.image("https://via.placeholder.com/300x450?text=No+Image", use_container_width=True)
            else:
                st.image("https://via.placeholder.com/300x450?text=No+Image", use_container_width=True)
        
        with col2:
            st.markdown(f"""
            <div class="movie-card">
                <h3 style="color: #1a1a1a;">#{rank}. {movie['title']}</h3>
                <p style="color: #2c3e50;"><strong>Rating:</strong> {movie['vote_average']:.1f}/10 
                   <strong>Votes:</strong> {movie.get('vote_count', 'N/A')}</p>
                <p style="color: #2c3e50;"><strong>Genres:</strong> {movie['genres']}</p>
                <p style="color: #2c3e50;"><strong>Year:</strong> {int(movie.get('release_year', 0)) if movie.get('release_year', 0) > 0 else 'N/A'}</p>
            """, unsafe_allow_html=True)
            
            if score_type in movie:
                score = movie[score_type]
                st.markdown(f"<p style='color: #2c3e50;'><strong>Score:</strong> {score:.3f}</p>", unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            if 'overview' in movie and movie['overview']:
                with st.expander("Xem mô tả"):
                    st.write(movie['overview'])
        
        st.markdown("---")


def main():
    """Hàm main của ứng dụng"""
    
    # Header
    st.markdown('<h1 class="main-header">HỆ THỐNG GỢI Ý PHIM</h1>', unsafe_allow_html=True)
    st.markdown("### *Movie Recommendation System - Final Project*")
    st.markdown("---")
    
    # Load data
    df = load_data()
    
    # Sidebar
    st.sidebar.image("https://img.icons8.com/color/96/000000/movie-projector.png", width=80)
    st.sidebar.title("Cấu Hình")
    
    # Chọn trang
    page = st.sidebar.radio(
        "Chọn Trang",
        ["Trang Chủ", "Gợi Ý Phim", "So Sánh Mô Hình", "Thống Kê"]
    )
    
    # ==================================================
    # TRANG CHỦ
    # ==================================================
    if page == "Trang Chủ":
        st.header("Trang Chủ")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h2>{len(df)}</h2>
                <p>Phim</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h2>{df['vote_average'].mean():.1f}/10</h2>
                <p>Rating TB</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            genres_count = len(set([g.strip() for genres in df['genres'].dropna() 
                                   for g in str(genres).split(',')]))
            st.markdown(f"""
            <div class="metric-card">
                <h2>{genres_count}</h2>
                <p>Thể Loại</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h2>4</h2>
                <p>Mô Hình</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Giới thiệu
        st.subheader("Giới Thiệu Hệ Thống")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            #### Mục Đích
            Hệ thống gợi ý phim sử dụng các thuật toán Machine Learning tiên tiến để:
            - Gợi ý phim phù hợp với sở thích người dùng
            - So sánh hiệu quả của các mô hình khác nhau
            - Cung cấp trải nghiệm cá nhân hóa
            
            #### Công Nghệ
            - **Python**: Ngôn ngữ lập trình chính
            - **Streamlit**: Framework UI
            - **Scikit-learn**: Machine Learning
            - **Pandas & NumPy**: Xử lý dữ liệu
            """)
        
        with col2:
            st.markdown("""
            #### Các Mô Hình
            1. **Content-Based Filtering**
               - TF-IDF + Cosine Similarity
               - Dựa trên nội dung phim
            
            2. **Collaborative Filtering**
               - Item-based CF
               - Dựa trên hành vi người dùng
            
            3. **Matrix Factorization (SVD)**
               - Latent factor model
               - Tìm patterns ẩn
            
            4. **Hybrid System**
               - Kết hợp nhiều mô hình
               - Tối ưu kết quả
            """)
        
        st.markdown("---")
        
        # Top phim
        st.subheader("Top 10 Phim Phổ Biến")
        top_movies = df.nlargest(10, 'popularity')[['title', 'genres', 'vote_average', 'popularity']]
        st.dataframe(top_movies, use_container_width=True)
    
    # ==================================================
    # GỢI Ý PHIM
    # ==================================================
    elif page == "Gợi Ý Phim":
        st.header("Gợi Ý Phim")
        
        # Build models
        cbr, cf, mf, hybrid = build_models(df)
        
        # Chọn mô hình
        st.sidebar.markdown("### Chọn Mô Hình")
        model_choice = st.sidebar.selectbox(
            "Mô hình gợi ý",
            ["Content-Based (CBR)", "Collaborative Filtering (CF)", 
             "Matrix Factorization (SVD)", "Hybrid - Weighted", "Hybrid - Switching"]
        )
        
        # Số lượng gợi ý
        n_recommendations = st.sidebar.slider("Số lượng gợi ý", 5, 20, 10)
        
        # Tìm kiếm phim
        st.markdown("### Tìm Phim")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Autocomplete search
            movie_titles = df['title'].tolist()
            selected_movie = st.selectbox(
                "Chọn phim bạn thích:",
                options=[""] + movie_titles,
                format_func=lambda x: "--- Chọn phim ---" if x == "" else x
            )
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            search_button = st.button("Tìm Gợi Ý", type="primary")
        
        # Hiển thị thông tin phim được chọn
        if selected_movie and selected_movie != "":
            st.markdown("---")
            st.markdown("### Phim Bạn Chọn")
            movie_info = df[df['title'] == selected_movie].iloc[0]
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"**Tên phim:** {movie_info['title']}")
                st.markdown(f"**Rating:** {movie_info['vote_average']:.1f}/10")
                st.markdown(f"**Thể loại:** {movie_info['genres']}")
                st.markdown(f"**Năm:** {int(movie_info.get('release_year', 0)) if movie_info.get('release_year', 0) > 0 else 'N/A'}")
            
            with col2:
                if movie_info['overview']:
                    st.markdown(f"**Mô tả:** {movie_info['overview']}")
        
        # Lấy gợi ý
        if search_button and selected_movie and selected_movie != "":
            st.markdown("---")
            st.markdown(f"### Gợi Ý Từ Mô Hình: **{model_choice}**")
            
            with st.spinner('Đang tìm phim phù hợp...'):
                recommendations = None
                
                if model_choice == "Content-Based (CBR)":
                    recommendations = cbr.get_recommendations(selected_movie, n=n_recommendations)
                    # Kiểm tra xem có weighted_score không
                    if 'weighted_score' in recommendations.columns:
                        score_col = 'weighted_score'
                    else:
                        score_col = 'similarity_score'
                
                elif model_choice == "Collaborative Filtering (CF)":
                    recommendations = cf.get_recommendations(selected_movie, n=n_recommendations)
                    score_col = 'similarity_score'
                
                elif model_choice == "Matrix Factorization (SVD)":
                    # Cho user_id random
                    user_id = np.random.randint(0, 500)
                    recommendations = mf.get_recommendations_for_user(user_id, n=n_recommendations)
                    score_col = 'predicted_rating'
                    st.info(f"Gợi ý cho User ID: {user_id}")
                
                elif model_choice == "Hybrid - Weighted":
                    alpha = st.sidebar.slider("Alpha (trọng số CBR)", 0.0, 1.0, 0.6, 0.1)
                    recommendations = hybrid.get_weighted_hybrid_recommendations(
                        selected_movie, n=n_recommendations, alpha=alpha
                    )
                    score_col = 'hybrid_score'
                
                elif model_choice == "Hybrid - Switching":
                    user_interactions = st.sidebar.slider("Số tương tác của user", 0, 100, 5)
                    recommendations = hybrid.get_switching_hybrid_recommendations(
                        selected_movie, n=n_recommendations, user_interactions=user_interactions
                    )
                    score_col = 'similarity_score'
                
                # Hiển thị kết quả
                if recommendations is not None and len(recommendations) > 0:
                    st.success(f"Tìm thấy {len(recommendations)} phim phù hợp!")
                    
                    # Hiển thị dạng cards
                    for idx, (_, movie) in enumerate(recommendations.iterrows(), 1):
                        display_movie_card(movie, idx, score_col)
                    
                    # Download kết quả
                    st.markdown("---")
                    csv = recommendations.to_csv(index=False, encoding='utf-8-sig')
                    st.download_button(
                        label="Tải Kết Quả (CSV)",
                        data=csv,
                        file_name=f"recommendations_{selected_movie}.csv",
                        mime="text/csv"
                    )
                else:
                    st.error("Không tìm thấy phim phù hợp!")
    
    # ==================================================
    # SO SÁNH MÔ HÌNH
    # ==================================================
    elif page == "So Sánh Mô Hình":
        st.header("So Sánh Các Mô Hình")
        
        # Build models
        cbr, cf, mf, hybrid = build_models(df)
        
        st.markdown("""
        ### So Sánh Hiệu Suất Các Mô Hình
        
        Chọn một phim để xem gợi ý từ tất cả các mô hình cùng lúc.
        """)
        
        # Chọn phim
        movie_titles = df['title'].tolist()
        test_movie = st.selectbox("Chọn phim test:", [""] + movie_titles[:100])
        
        if test_movie and test_movie != "":
            compare_button = st.button("So Sánh Tất Cả Mô Hình", type="primary")
            
            if compare_button:
                st.markdown("---")
                
                # Tạo 4 tabs
                tab1, tab2, tab3, tab4 = st.tabs([
                    "Content-Based", 
                    "Collaborative Filtering",
                    "Matrix Factorization",
                    "Hybrid"
                ])
                
                with tab1:
                    st.subheader("Content-Based Recommendations")
                    with st.spinner('Loading...'):
                        cbr_recs = cbr.get_recommendations(test_movie, n=5)
                        if cbr_recs is not None:
                            for idx, (_, movie) in enumerate(cbr_recs.iterrows(), 1):
                                st.markdown(f"**{idx}. {movie['title']}** - Rating: {movie['vote_average']:.1f} - Score: {movie['similarity_score']:.3f}")
                
                with tab2:
                    st.subheader("Collaborative Filtering Recommendations")
                    with st.spinner('Loading...'):
                        cf_recs = cf.get_recommendations(test_movie, n=5)
                        if cf_recs is not None:
                            for idx, (_, movie) in enumerate(cf_recs.iterrows(), 1):
                                st.markdown(f"**{idx}. {movie['title']}** - Rating: {movie['vote_average']:.1f} - Score: {movie['similarity_score']:.3f}")
                
                with tab3:
                    st.subheader("Matrix Factorization Recommendations")
                    with st.spinner('Loading...'):
                        mf_recs = mf.get_recommendations_for_user(0, n=5)
                        if mf_recs is not None:
                            for idx, (_, movie) in enumerate(mf_recs.iterrows(), 1):
                                st.markdown(f"**{idx}. {movie['title']}** - Rating: {movie['vote_average']:.1f} - Predicted: {movie['predicted_rating']:.2f}")
                
                with tab4:
                    st.subheader("Hybrid Recommendations")
                    with st.spinner('Loading...'):
                        hybrid_recs = hybrid.get_weighted_hybrid_recommendations(test_movie, n=5, alpha=0.6)
                        if hybrid_recs is not None:
                            for idx, (_, movie) in enumerate(hybrid_recs.iterrows(), 1):
                                st.markdown(f"**{idx}. {movie['title']}** - Rating: {movie['vote_average']:.1f} - Hybrid Score: {movie['hybrid_score']:.3f}")
                
                # Bảng so sánh
                st.markdown("---")
                st.subheader("Bảng So Sánh Tổng Quan")
                
                comparison_data = {
                    "Mô Hình": ["Content-Based", "Collaborative Filtering", "Matrix Factorization", "Hybrid"],
                    "Ưu Điểm": [
                        "Không cần dữ liệu user, dễ giải thích",
                        "Khám phá được patterns từ cộng đồng",
                        "Chính xác cao, scale tốt",
                        "Kết hợp ưu điểm của nhiều mô hình"
                    ],
                    "Nhược Điểm": [
                        "Gợi ý dễ lặp, không bất ngờ",
                        "Cold-start problem, sparse matrix",
                        "Khó giải thích, cần dữ liệu lớn",
                        "Phức tạp hơn, khó tune"
                    ],
                    "Phù Hợp": [
                        "Dataset tự crawl, không có user interaction",
                        "Có nhiều user ratings",
                        "Dataset lớn, nhiều user-item interactions",
                        "Production system, cần độ chính xác cao"
                    ]
                }
                
                st.table(pd.DataFrame(comparison_data))
    
    # ==================================================
    # THỐNG KÊ
    # ==================================================
    elif page == "Thống Kê":
        st.header("Thống Kê Dữ Liệu")
        
        # Tổng quan
        st.subheader("Tổng Quan Dataset")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Tổng số phim", f"{len(df):,}")
            st.metric("Số features", len(df.columns))
        
        with col2:
            st.metric("Rating trung bình", f"{df['vote_average'].mean():.2f}/10")
            st.metric("Popularity trung bình", f"{df['popularity'].mean():.1f}")
        
        with col3:
            st.metric("Năm sớm nhất", f"{int(df['release_year'].min())}")
            st.metric("Năm mới nhất", f"{int(df['release_year'].max())}")
        
        st.markdown("---")
        
        # Charts
        st.subheader("Phân Bố Dữ Liệu")
        
        tab1, tab2, tab3 = st.tabs(["Rating", "Genres", "Timeline"])
        
        with tab1:
            st.markdown("### Phân Bố Rating")
            st.bar_chart(df['vote_average'].value_counts().sort_index())
        
        with tab2:
            st.markdown("### Top Genres")
            all_genres = []
            for genres in df['genres'].dropna():
                if genres:
                    all_genres.extend([g.strip() for g in str(genres).split(',')])
            
            from collections import Counter
            genre_counts = Counter(all_genres).most_common(15)
            genre_df = pd.DataFrame(genre_counts, columns=['Genre', 'Count'])
            st.bar_chart(genre_df.set_index('Genre'))
        
        with tab3:
            st.markdown("### Phim Theo Năm")
            year_counts = df['release_year'].value_counts().sort_index()
            st.line_chart(year_counts)
        
        # Data sample
        st.markdown("---")
        st.subheader("Mẫu Dữ Liệu")
        st.dataframe(
            df[['title', 'genres', 'vote_average', 'popularity', 'release_year']].head(20),
            use_container_width=True
        )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>Movie Recommendation System | Final Project - Khai Phá Dữ Liệu</p>
        <p>Powered by Streamlit</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
