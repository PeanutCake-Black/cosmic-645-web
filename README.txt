# COSMIC 6/45 Web

## Chạy trên Windows

1. Cài Python 3.10 trở lên từ https://www.python.org/downloads/windows/
2. Khi cài Python, tích chọn **Add Python to PATH**.
3. Giải nén toàn bộ thư mục này.
4. Nhấp đúp `CHAY_COSMIC_WEB.bat`.
5. Chờ cài thư viện và trình duyệt tự mở. Nếu không tự mở, vào:
   http://localhost:8501

## Cập nhật dữ liệu
Trong thanh bên, nhấn **Cập nhật dữ liệu ngay**. Ứng dụng tải lại JSONL từ GitHub. Cache mặc định tối đa 24 giờ.

## Ghi chú
- Cần Internet để lấy dữ liệu từ GitHub.
- Ứng dụng chạy trên máy Windows của bạn; đóng cửa sổ chạy ứng dụng thì web app sẽ dừng.
- Có thể triển khai lên máy chủ để truy cập từ xa, nhưng cần cấu hình hosting riêng.
- Formation Score là điểm xếp hạng nghiên cứu, không phải xác suất trúng.
