# Đưa COSMIC 6/45 lên Internet miễn phí bằng Streamlit Community Cloud

## Điều kiện
- Có tài khoản GitHub.
- Có tài khoản Streamlit Community Cloud (đăng nhập bằng GitHub).
- Repository chứa các file `app.py`, `cosmic_645_v2.py`, `requirements.txt` và thư mục `.streamlit`.

## Bước A — Tạo repository GitHub
1. Đăng nhập https://github.com
2. Nhấn **New repository**.
3. Đặt tên: `cosmic-645-web`.
4. Chọn **Public** để triển khai đơn giản (hoặc Private nếu đã cấp quyền riêng cho Streamlit).
5. Nhấn **Create repository**.
6. Upload toàn bộ nội dung trong thư mục `COSMIC_645_Web` lên repository, giữ nguyên cấu trúc thư mục.
   - Không upload file ZIP nguyên khối; cần upload các file bên trong.
   - Đảm bảo `app.py` nằm ở thư mục gốc của repository.

## Bước B — Triển khai
1. Mở https://share.streamlit.io
2. Đăng nhập bằng GitHub và cấp quyền cho Streamlit truy cập repository.
3. Chọn **Create app** → **Yup, I have an app**.
4. Chọn:
   - Repository: `TEN_GITHUB/cosmic-645-web`
   - Branch: `main`
   - Main file path: `app.py`
5. Trong **Advanced settings**, chọn Python 3.12 nếu cần.
6. Nhấn **Deploy**.
7. Khi triển khai xong, Streamlit cấp một địa chỉ dạng `https://ten-ung-dung.streamlit.app`.

## Cập nhật mã nguồn
Mỗi lần cập nhật file và commit/push lên GitHub, Community Cloud sẽ tự triển khai lại ứng dụng.

## Dữ liệu Vietlott
- Ứng dụng lấy dữ liệu JSONL từ kho GitHub nguồn.
- Cache dữ liệu tối đa 24 giờ; nút **Cập nhật dữ liệu ngay** xóa cache và tải lại.
- Việc cập nhật phụ thuộc kho dữ liệu nguồn đã có kết quả mới hay chưa.

## Lưu ý về riêng tư và độ tin cậy
- Nếu repository Public, mã nguồn ứng dụng được công khai. Không đưa mật khẩu, token hoặc dữ liệu riêng vào repository.
- Ứng dụng hiện không có tài khoản đăng nhập hay phân quyền người xem. Ai biết đường dẫn công khai đều có thể mở.
- COSMIC là mô hình thống kê thử nghiệm; điểm hình thành hành tinh không phải xác suất trúng.
