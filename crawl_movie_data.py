"""
Script để crawl dữ liệu phim từ TMDB API
Yêu cầu: 
- Dataset ≥ 2.000 phim
- Có ít nhất 5 features mô tả phim
"""

import requests
import pandas as pd
import time
from datetime import datetime
import os

class TMDBMovieCrawler:
    def __init__(self, api_key):
        """
        Khởi tạo crawler với TMDB API key
        
        Để lấy API key miễn phí:
        1. Truy cập: https://www.themoviedb.org/
        2. Đăng ký tài khoản
        3. Vào Settings > API > Request API Key
        """
        self.api_key = api_key
        self.base_url = "https://api.themoviedb.org/3"
        self.headers = {
            "accept": "application/json"
        }
        
    def get_popular_movies(self, total_pages=100):
        """
        Lấy danh sách phim phổ biến
        Mỗi page có 20 phim, 100 pages = 2000 phim
        
        Args:
            total_pages: Số trang cần crawl (mặc định 100 = 2000 phim)
        """
        movies_data = []
        
        print(f"🎬 Bắt đầu crawl {total_pages} trang (≈ {total_pages * 20} phim)...")
        
        for page in range(1, total_pages + 1):
            try:
                url = f"{self.base_url}/movie/popular"
                params = {
                    "api_key": self.api_key,
                    "language": "vi-VN",  # Tiếng Việt
                    "page": page
                }
                
                response = requests.get(url, params=params, headers=self.headers)
                
                if response.status_code == 200:
                    data = response.json()
                    movies = data.get('results', [])
                    
                    # Lấy thông tin chi tiết cho mỗi phim
                    for movie in movies:
                        movie_detail = self.get_movie_details(movie['id'])
                        if movie_detail:
                            movies_data.append(movie_detail)
                    
                    print(f"✓ Page {page}/{total_pages} - Đã crawl {len(movies_data)} phim")
                    
                    # Delay để tránh rate limit
                    time.sleep(0.3)
                else:
                    print(f"✗ Lỗi trang {page}: Status {response.status_code}")
                    
            except Exception as e:
                print(f"✗ Lỗi khi crawl trang {page}: {str(e)}")
                continue
        
        print(f"\n✅ Hoàn thành! Tổng cộng crawl được {len(movies_data)} phim")
        return movies_data
    
    def get_movie_details(self, movie_id):
        """
        Lấy thông tin chi tiết của 1 phim
        
        Features thu thập (>5):
        1. id - ID phim
        2. title - Tên phim
        3. original_title - Tên gốc
        4. overview - Mô tả/tóm tắt
        5. genres - Thể loại
        6. release_date - Ngày phát hành
        7. vote_average - Điểm đánh giá trung bình
        8. vote_count - Số lượt đánh giá
        9. popularity - Độ phổ biến
        10. runtime - Thời lượng (phút)
        11. budget - Ngân sách
        12. revenue - Doanh thu
        13. original_language - Ngôn ngữ gốc
        14. adult - Phim người lớn hay không
        15. poster_path - Đường dẫn poster
        """
        try:
            url = f"{self.base_url}/movie/{movie_id}"
            params = {
                "api_key": self.api_key,
                "language": "vi-VN"
            }
            
            response = requests.get(url, params=params, headers=self.headers)
            
            if response.status_code == 200:
                movie = response.json()
                
                # Trích xuất các features
                movie_info = {
                    'id': movie.get('id'),
                    'title': movie.get('title'),
                    'original_title': movie.get('original_title'),
                    'overview': movie.get('overview', ''),
                    'genres': ', '.join([g['name'] for g in movie.get('genres', [])]),
                    'release_date': movie.get('release_date'),
                    'vote_average': movie.get('vote_average'),
                    'vote_count': movie.get('vote_count'),
                    'popularity': movie.get('popularity'),
                    'runtime': movie.get('runtime'),
                    'budget': movie.get('budget'),
                    'revenue': movie.get('revenue'),
                    'original_language': movie.get('original_language'),
                    'adult': movie.get('adult'),
                    'poster_path': movie.get('poster_path'),
                    'backdrop_path': movie.get('backdrop_path'),
                    'status': movie.get('status'),
                    'tagline': movie.get('tagline', ''),
                    'homepage': movie.get('homepage', '')
                }
                
                return movie_info
            
        except Exception as e:
            print(f"Lỗi khi lấy chi tiết phim {movie_id}: {str(e)}")
            return None
    
    def save_to_csv(self, movies_data, filename='movies_raw_data.csv'):
        """
        Lưu dữ liệu vào file CSV
        """
        if not movies_data:
            print("⚠️ Không có dữ liệu để lưu!")
            return
        
        df = pd.DataFrame(movies_data)
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\n💾 Đã lưu {len(df)} phim vào file: {filename}")
        print(f"📊 Số features: {len(df.columns)}")
        print(f"📋 Danh sách features: {', '.join(df.columns.tolist())}")
        
        return df


def main():
    """
    Hàm main để chạy crawler
    """
    print("=" * 60)
    print("🎬 TMDB MOVIE CRAWLER - HỆ THỐNG GỢI Ý PHIM")
    print("=" * 60)
    
    # Nhập API key (người dùng cần thay thế bằng API key của mình)
    api_key = input("\n🔑 Nhập TMDB API Key của bạn: ").strip()
    
    if not api_key:
        print("\n⚠️ Chưa có API key!")
        print("\n📝 Hướng dẫn lấy API key miễn phí:")
        print("   1. Truy cập: https://www.themoviedb.org/")
        print("   2. Đăng ký tài khoản")
        print("   3. Vào Settings > API > Request an API Key")
        print("   4. Chọn 'Developer' và điền thông tin")
        return
    
    # Khởi tạo crawler
    crawler = TMDBMovieCrawler(api_key)
    
    # Số trang muốn crawl (mặc định 100 trang = 2000 phim)
    num_pages = int(input("\n📄 Số trang muốn crawl (mỗi trang ~20 phim, khuyến nghị 100 để có 2000 phim): ") or "100")
    
    # Bắt đầu crawl
    print(f"\n⏰ Thời gian bắt đầu: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    movies_data = crawler.get_popular_movies(total_pages=num_pages)
    
    # Lưu dữ liệu
    if movies_data:
        df = crawler.save_to_csv(movies_data)
        
        # Hiển thị thông tin tóm tắt
        print("\n" + "=" * 60)
        print("📊 THỐNG KÊ DỮ LIỆU THU THẬP")
        print("=" * 60)
        print(f"Tổng số phim: {len(df)}")
        print(f"Số features: {len(df.columns)}")
        print(f"\nMẫu dữ liệu (5 phim đầu tiên):")
        print(df[['title', 'genres', 'vote_average', 'release_date', 'popularity']].head())
        print(f"\nThông tin chi tiết:")
        print(df.info())
    
    print(f"\n⏰ Thời gian kết thúc: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n✅ Hoàn tất crawl dữ liệu!")


if __name__ == "__main__":
    main()
