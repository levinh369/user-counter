# 📸 Hệ Thống Đếm Người Tham Gia Sự Kiện (Traditional Computer Vision)
## Mô tả: 
Ứng dụng Desktop đếm số lượng người trong ảnh sử dụng các thuật toán Thị giác máy tính truyền thống (OpenCV), không sử dụng Deep Learning (như YOLO, SSD). Ứng dụng cho phép tinh chỉnh tham số thủ công để tối ưu kết quả và tính toán độ chính xác so với thực tế.
## 📖 Giới thiệu
Dự án này được xây dựng nhằm mục đích nghiên cứu và áp dụng các kỹ thuật xử lý ảnh cơ điển để giải quyết bài toán đếm người. Thay vì sử dụng các mô hình AI nặng nề (cần GPU), hệ thống kết hợp sức mạnh của:
<ul>
<li>Haar Cascade: Để phát hiện khuôn mặt (cả chính diện và góc nghiêng).</li>

<li>HOG (Histogram of Oriented Gradients) + SVM: Để phát hiện dáng người toàn thân.</li>

<li>Centroid Tracking: Để theo dõi và định danh đối tượng.</li>
</ul>

## ✨ Chức năng chính
Phát hiện đa luồng: Kết hợp nhận diện khuôn mặt và dáng người để hạn chế bỏ sót.
Tinh chỉnh thời gian thực (Real-time Tuning):
<ul>
<li>Thanh trượt điều chỉnh độ nhạy Haar Cascade (Face).</li>
<li>Thanh trượt điều chỉnh ngưỡng HOG SVM (Body).</li>
</ul>
Xử lý nâng cao:
<ul>
<li>Enhancement: Cân bằng sáng (CLAHE) cho ảnh tối/ngược sáng.</li>
 <li>NMS (Non-Maximum Suppression): Loại bỏ các khung hình trùng lặp.</li>
</ul>
Đánh giá độ chính xác:
<ul>
<li>Cho phép người dùng nhập số lượng người Thực tế (Ground Truth).</li>
<li>Tự động tính % độ chính xác của thuật toán.</li>
</ul>
Xuất báo cáo: Lưu kết quả (Tên ảnh, số lượng máy đếm, thực tế, tham số đã dùng...) ra file Excel (.xlsx).

## 🛠️ Cài đặt
Yêu cầu hệ thống

Python 3.7 trở lên.

Các thư viện phụ thuộc liệt kê bên dưới.

Bước 1: Clone dự án
```text
git clone https://github.com/levinh369/user-counter.git
cd user-counter
```

Bước 2: Cài đặt thư viện
Chạy lệnh sau để cài đặt các gói cần thiết:
```text
pip install opencv-python numpy imutils pillow pandas openpyxl
```