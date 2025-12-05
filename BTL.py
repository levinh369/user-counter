#!/usr/bin/env python3
import threading
import cv2
import numpy as np
import imutils
from collections import OrderedDict
import os
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import pandas as pd
from datetime import datetime


# ---------------------------
# Centroid Tracker & Helper Functions (Giữ nguyên)
# ---------------------------
class CentroidTracker:
    def __init__(self, max_disappeared=40, max_distance=100):
        self.nextObjectID = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid):
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        del self.disappeared[objectID]

    def update(self, rects):
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.max_disappeared:
                    self.deregister(objectID)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            input_centroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for i in range(0, len(input_centroids)):
                self.register(input_centroids[i])
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())
            D = np.linalg.norm(np.array(objectCentroids)[:, np.newaxis] - input_centroids[np.newaxis, :], axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            usedRows, usedCols = set(), set()
            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols: continue
                if D[row, col] > self.max_distance: continue
                objectID = objectIDs[row]
                self.objects[objectID] = input_centroids[col]
                self.disappeared[objectID] = 0
                usedRows.add(row)
                usedCols.add(col)
            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            unusedCols = set(range(0, D.shape[1])).difference(usedCols)
            if D.shape[0] >= D.shape[1]:
                for row in unusedRows:
                    objectID = objectIDs[row]
                    self.disappeared[objectID] += 1
                    if self.disappeared[objectID] > self.max_disappeared: self.deregister(objectID)
            else:
                for col in unusedCols: self.register(input_centroids[col])
        return self.objects


def compute_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)


def is_face_inside_person(face, person):
    return (face[0] >= person[0] and face[2] <= person[2] and face[1] >= person[1] and face[3] <= person[3])


def merge_detections(face_boxes, person_boxes, iou_threshold=0.3):
    merged_boxes = []
    merged_types = []
    for face in face_boxes:
        merged_boxes.append(face)
        merged_types.append('face')
    for person in person_boxes:
        is_duplicate = False
        for face in face_boxes:
            iou = compute_iou(face, person)
            inside = is_face_inside_person(face, person)
            if iou > iou_threshold or inside:
                is_duplicate = True
                break
        if not is_duplicate:
            merged_boxes.append(person)
            merged_types.append('person')
    f_c = sum(1 for t in merged_types if t == 'face')
    p_c = len(merged_types) - f_c
    return merged_boxes, merged_types, f_c, p_c


def enhance_frame(frame):
    try:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge((l, a, b))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    except:
        return frame


def detect_faces_haar(frame, face_cascade, profile_cascade, min_neighbors=5):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    boxes = []
    if face_cascade:
        faces = face_cascade.detectMultiScale(gray, 1.1, min_neighbors, minSize=(30, 30))
        for (x, y, w, h) in faces: boxes.append((x, y, x + w, y + h))
    if profile_cascade:
        faces = profile_cascade.detectMultiScale(gray, 1.1, min_neighbors, minSize=(30, 30))
        for (x, y, w, h) in faces: boxes.append((x, y, x + w, y + h))
    return boxes


def detect_persons_hog(frame, hog, threshold=0.0):
    frame_hog = imutils.resize(frame, width=min(800, frame.shape[1]))
    scale_ratio = frame.shape[1] / frame_hog.shape[1]
    (rects, weights) = hog.detectMultiScale(frame_hog, winStride=(4, 4), padding=(8, 8), scale=1.05)
    boxes = []
    for i, (x, y, w, h) in enumerate(rects):
        if weights[i] > threshold:
            x, y, w, h = int(x * scale_ratio), int(y * scale_ratio), int(w * scale_ratio), int(h * scale_ratio)
            boxes.append((x, y, x + w, y + h))
    return boxes


def non_max_suppression(boxes, overlapThresh=0.3):
    if len(boxes) == 0: return []
    boxes = np.array(boxes)
    pick = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(y2)
    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])
        w, h = np.maximum(0, xx2 - xx1 + 1), np.maximum(0, yy2 - yy1 + 1)
        overlap = (w * h) / area[idxs[:last]]
        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))
    return [tuple(boxes[i]) for i in pick]


# ---------------------------
# GUI APP (CẬP NHẬT TÍNH CHÍNH XÁC)
# ---------------------------
class PersonCounterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Manual Count & Accuracy Check")
        self.root.geometry("1200x900")

        self.face_cascade = None;
        self.profile_cascade = None;
        self.hog = None
        self.models_loaded = False
        self.use_enhance = tk.BooleanVar(value=True)
        self.use_nms = tk.BooleanVar(value=True)
        self.face_sens = tk.IntVar(value=5)
        self.body_thresh = tk.DoubleVar(value=0.3)

        # Biến lưu số thực tế
        self.var_actual_count = tk.StringVar(value="0")

        self.current_results = {"total": 0, "faces": 0, "bodies": 0, "filename": ""}
        self.setup_ui()
        self.load_models()

    def setup_ui(self):
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 1. Control Panel
        control_frame = ttk.LabelFrame(main_frame, text="Điều khiển", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))

        # Cột Trái: Chọn ảnh & Nhập số thực tế
        btn_frame = ttk.Frame(control_frame)
        btn_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5)
        ttk.Button(btn_frame, text="📂 Chọn ảnh", command=self.select_image).pack(fill=tk.X, pady=2)

        # [MỚI] Phần nhập số lượng thực tế
        lbl_act = ttk.LabelFrame(btn_frame, text="Số người THỰC TẾ (Nhập tay)", padding=5)
        lbl_act.pack(fill=tk.X, pady=10)
        self.entry_actual = ttk.Entry(lbl_act, textvariable=self.var_actual_count, font=("Arial", 12), justify='center')
        self.entry_actual.pack(fill=tk.X)
        ttk.Label(lbl_act, text="(Nhập để tính % chính xác)", font=("Arial", 8)).pack()

        # Nút Save
        ttk.Button(btn_frame, text="💾 Lưu Excel (+Accuracy)", command=self.save_to_excel).pack(side=tk.BOTTOM,
                                                                                               fill=tk.X, pady=5)

        # Cột Giữa: Sliders
        slider_frame = ttk.LabelFrame(control_frame, text="🔧 Tinh chỉnh", padding=5)
        slider_frame.pack(side=tk.LEFT, padx=20, fill=tk.X, expand=True)
        ttk.Label(slider_frame, text="Haar (Mặt)").grid(row=0, column=0, sticky='w')
        tk.Scale(slider_frame, from_=2, to=15, orient=tk.HORIZONTAL, variable=self.face_sens, length=200,
                 command=self.on_slider_change).grid(row=0, column=1)
        ttk.Label(slider_frame, text="HOG (Thân)").grid(row=1, column=0, sticky='w')
        tk.Scale(slider_frame, from_=0.1, to=1.5, resolution=0.1, orient=tk.HORIZONTAL, variable=self.body_thresh,
                 length=200, command=self.on_slider_change).grid(row=1, column=1)

        # Cột Phải: Checkbox
        chk_frame = ttk.Frame(control_frame)
        chk_frame.pack(side=tk.RIGHT)
        ttk.Checkbutton(chk_frame, text="Enhance", variable=self.use_enhance, command=self.reprocess).pack(anchor='w')
        ttk.Checkbutton(chk_frame, text="NMS", variable=self.use_nms, command=self.reprocess).pack(anchor='w')
        ttk.Button(chk_frame, text="🔄 Chạy lại", command=self.reprocess).pack(pady=5, fill=tk.X)

        # 2. Display
        display_frame = ttk.LabelFrame(main_frame, text="Hiển thị", padding=10)
        display_frame.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(display_frame, bg="#202020")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # 3. Info Bar
        info_frame = ttk.LabelFrame(main_frame, text="Thông tin", padding=10)
        info_frame.pack(fill=tk.X, pady=(10, 0))
        self.lbl_info = ttk.Label(info_frame, text="...", font=("Arial", 11, "bold"))
        self.lbl_info.pack(anchor=tk.W)
        self.lbl_status = ttk.Label(info_frame, text="Sẵn sàng.", foreground="green")
        self.lbl_status.pack(anchor=tk.W)

        self.current_img_path = None
        self.debouncer = None

    def load_models(self):
        def _load():
            try:
                self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
                self.hog = cv2.HOGDescriptor()
                self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
                self.models_loaded = True
                self.root.after(0, lambda: self.lbl_status.config(text="✅ Models ready."))
            except:
                pass

        threading.Thread(target=_load, daemon=True).start()

    def select_image(self):
        if not self.models_loaded: return
        f = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
        if f:
            self.current_img_path = f
            self.lbl_status.config(text=f"Đang xử lý: {os.path.basename(f)}")
            self.reprocess()

    def on_slider_change(self, val):
        if self.debouncer: self.root.after_cancel(self.debouncer)
        self.debouncer = self.root.after(300, self.reprocess)

    def reprocess(self):
        if not self.current_img_path: return
        threading.Thread(target=self._process_logic,
                         args=(self.current_img_path, self.face_sens.get(), self.body_thresh.get())).start()

    def _process_logic(self, path, f_neighbors, b_thresh):
        try:
            frame = cv2.imread(path)
            if frame is None: return
            frame = imutils.resize(frame, width=1000)
            if self.use_enhance.get(): frame = enhance_frame(frame)

            face_boxes = detect_faces_haar(frame, self.face_cascade, self.profile_cascade, f_neighbors)
            person_boxes = detect_persons_hog(frame, self.hog, b_thresh)

            if self.use_nms.get():
                face_boxes = non_max_suppression(face_boxes, 0.3)
                person_boxes = non_max_suppression(person_boxes, 0.3)

            merged, types, f_c, p_c = merge_detections(face_boxes, person_boxes)

            self.current_results["total"] = len(merged)
            self.current_results["faces"] = f_c
            self.current_results["bodies"] = p_c
            self.current_results["filename"] = os.path.basename(path)

            for i, (x, y, x2, y2) in enumerate(merged):
                color = (0, 255, 0) if types[i] == 'face' else (0, 255, 255)
                cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
                cv2.putText(frame, types[i], (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            if cw > 10:
                scale = min(cw / w, ch / h)
                rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)))
            img_tk = ImageTk.PhotoImage(Image.fromarray(rgb))

            self.root.after(0, lambda: self._update_canvas(img_tk, len(merged), f_c, p_c))
        except Exception as e:
            print(e)

    def _update_canvas(self, img_tk, total, f, p):
        self.canvas.delete("all")
        self.canvas.create_image(self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2, anchor='center',
                                 image=img_tk)
        self.canvas.image = img_tk
        self.lbl_info.config(text=f"📊 KẾT QUẢ MÁY ĐẾM: {total} người (Mặt: {f}, Người: {p})")

    # ----------------------------------------------------
    # TÍNH TOÁN VÀ LƯU EXCEL
    # ----------------------------------------------------
    def save_to_excel(self):
        if not self.current_img_path: return

        # Lấy số liệu thực tế
        try:
            actual_count = int(self.var_actual_count.get())
        except ValueError:
            messagebox.showwarning("Lỗi nhập liệu", "Vui lòng nhập 'Số người thực tế' là số nguyên!")
            return

        detected_count = self.current_results["total"]

        # Tính độ chính xác
        if actual_count > 0:
            accuracy = (detected_count / actual_count) * 100
            # Giới hạn hiển thị format chuỗi (ví dụ: "80.0%", "120.0%" nếu đếm thừa)
            acc_str = f"{accuracy:.2f}%"
        else:
            acc_str = "N/A"  # Không chia cho 0

        excel_file = "ket_qua_dem.xlsx"

        new_data = {
            "Thời gian": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            "Tên ảnh": [self.current_results["filename"]],
            "Máy đếm": [detected_count],
            "Thực tế": [actual_count],  # Cột mới
            "Độ chính xác": [acc_str],  # Cột mới
            "Khuôn mặt": [self.current_results["faces"]],
            "Dáng người": [self.current_results["bodies"]],
            "Haar Param": [self.face_sens.get()],
            "HOG Param": [self.body_thresh.get()]
        }
        df_new = pd.DataFrame(new_data)

        try:
            if os.path.exists(excel_file):
                try:
                    df_old = pd.read_excel(excel_file)
                    df_combined = pd.concat([df_old, df_new], ignore_index=True)
                    df_combined.to_excel(excel_file, index=False)
                except:
                    df_new.to_excel(excel_file, index=False)
            else:
                df_new.to_excel(excel_file, index=False)

            self.lbl_status.config(text=f"✅ Đã lưu! Độ chính xác: {acc_str}")
            messagebox.showinfo("Kết quả",
                                f"Máy đếm: {detected_count}\nThực tế: {actual_count}\nĐộ chính xác: {acc_str}\n\nĐã lưu vào Excel.")

        except PermissionError:
            messagebox.showerror("Lỗi", "❌ ĐÓNG FILE EXCEL TRƯỚC KHI LƯU!")
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    PersonCounterApp(root)
    root.mainloop()