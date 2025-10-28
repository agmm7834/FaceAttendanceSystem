import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
from PIL import Image, ImageTk
import sqlite3
import numpy as np
from datetime import datetime
import os
import shutil

class FaceAttendanceSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("FaceID Davomat Tizimi - Talabalar")
        self.root.geometry("1100x750")
        self.root.configure(bg="#2c3e50")
        
        # Haar Cascade yuklash
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Face recognizer yaratish
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.model_file = 'talabalar_model.yml'
        
        # Rasmlar papkasi
        self.images_dir = 'talabalar_rasmlari'
        if not os.path.exists(self.images_dir):
            os.makedirs(self.images_dir)
        
        # Database yaratish
        self.init_database()
        
        # O'zgaruvchilar
        self.video_capture = None
        self.is_camera_running = False
        self.last_recognized = {}
        
        # Modelni yuklash
        self.load_model()
        
        # UI yaratish
        self.create_ui()
        
    def init_database(self):
        """SQLite ma'lumotlar bazasini yaratish"""
        conn = sqlite3.connect('davomat.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS talabalar (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ism TEXT NOT NULL,
                familiya TEXT NOT NULL,
                guruh TEXT NOT NULL,
                rasm_fayl TEXT NOT NULL,
                qoshilgan_sana TEXT NOT NULL
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS davomat (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                talaba_id INTEGER,
                ism_familiya TEXT NOT NULL,
                guruh TEXT NOT NULL,
                sana TEXT NOT NULL,
                vaqt TEXT NOT NULL,
                FOREIGN KEY (talaba_id) REFERENCES talabalar (id)
            )
        ''')
        
        conn.commit()
        conn.close()
        
    def create_ui(self):
        """Foydalanuvchi interfeysi"""
        # Sarlavha
        title_frame = tk.Frame(self.root, bg="#34495e", height=80)
        title_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = tk.Label(title_frame, text="🎓 Talabalar Davomat Tizimi (FaceID)", 
                              font=("Arial", 24, "bold"), bg="#34495e", fg="white")
        title_label.pack(pady=20)
        
        # Asosiy konteyner
        main_container = tk.Frame(self.root, bg="#2c3e50")
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Chap panel - Kamera
        left_panel = tk.Frame(main_container, bg="#34495e", relief=tk.RIDGE, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        camera_label = tk.Label(left_panel, text="📹 Kamera - Yuzni Tanish", 
                               font=("Arial", 14, "bold"), bg="#34495e", fg="white")
        camera_label.pack(pady=10)
        
        self.camera_frame = tk.Label(left_panel, bg="black")
        self.camera_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        self.status_label = tk.Label(left_panel, text="Kamera o'chiq", 
                                    font=("Arial", 11), bg="#34495e", fg="#ecf0f1")
        self.status_label.pack(pady=5)
        
        camera_btn_frame = tk.Frame(left_panel, bg="#34495e")
        camera_btn_frame.pack(pady=10)
        
        self.start_btn = tk.Button(camera_btn_frame, text="📹 Davomatni Boshlash",
                                   command=self.start_camera, bg="#27ae60", fg="white",
                                   font=("Arial", 12, "bold"), padx=20, pady=10)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = tk.Button(camera_btn_frame, text="⏹️ To'xtatish",
                                 command=self.stop_camera, bg="#e74c3c", fg="white",
                                 font=("Arial", 12, "bold"), padx=20, pady=10,
                                 state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        # O'ng panel
        right_panel = tk.Frame(main_container, bg="#34495e", width=380, relief=tk.RIDGE, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        right_panel.pack_propagate(False)
        
        # Yangi talaba qo'shish
        add_frame = tk.LabelFrame(right_panel, text="➕ Yangi Talaba Qo'shish", 
                                 font=("Arial", 12, "bold"), bg="#34495e", fg="white")
        add_frame.pack(pady=10, padx=10, fill=tk.X)
        
        tk.Label(add_frame, text="Ism:", bg="#34495e", fg="white",
                font=("Arial", 10)).grid(row=0, column=0, sticky="w", padx=10, pady=(10, 5))
        self.ism_entry = tk.Entry(add_frame, font=("Arial", 11), width=20)
        self.ism_entry.grid(row=0, column=1, padx=10, pady=(10, 5))
        
        tk.Label(add_frame, text="Familiya:", bg="#34495e", fg="white",
                font=("Arial", 10)).grid(row=1, column=0, sticky="w", padx=10, pady=5)
        self.familiya_entry = tk.Entry(add_frame, font=("Arial", 11), width=20)
        self.familiya_entry.grid(row=1, column=1, padx=10, pady=5)
        
        tk.Label(add_frame, text="Guruh:", bg="#34495e", fg="white",
                font=("Arial", 10)).grid(row=2, column=0, sticky="w", padx=10, pady=5)
        self.guruh_entry = tk.Entry(add_frame, font=("Arial", 11), width=20)
        self.guruh_entry.grid(row=2, column=1, padx=10, pady=5)
        
        self.selected_image_path = None
        self.image_label = tk.Label(add_frame, text="Rasm tanlanmagan", 
                                   bg="#34495e", fg="#ecf0f1", font=("Arial", 9))
        self.image_label.grid(row=3, column=0, columnspan=2, pady=5)
        
        select_img_btn = tk.Button(add_frame, text="🖼️ Rasm Tanlash",
                                   command=self.select_image, bg="#3498db", fg="white",
                                   font=("Arial", 10, "bold"), pady=5)
        select_img_btn.grid(row=4, column=0, columnspan=2, pady=5, padx=10, sticky="ew")
        
        save_btn = tk.Button(add_frame, text="💾 Talabani Saqlash",
                            command=self.save_student, bg="#27ae60", fg="white",
                            font=("Arial", 11, "bold"), pady=8)
        save_btn.grid(row=5, column=0, columnspan=2, pady=10, padx=10, sticky="ew")
        
        # Talabalar ro'yxati
        students_frame = tk.LabelFrame(right_panel, text="👥 Talabalar Ro'yxati", 
                                      font=("Arial", 11, "bold"), bg="#34495e", fg="white")
        students_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        
        tree_frame = tk.Frame(students_frame, bg="#34495e")
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = ttk.Scrollbar(tree_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.students_tree = ttk.Treeview(tree_frame, columns=("ID", "Ism", "Guruh"),
                                         show="headings", height=6,
                                         yscrollcommand=scrollbar.set)
        self.students_tree.heading("ID", text="ID")
        self.students_tree.heading("Ism", text="Ism Familiya")
        self.students_tree.heading("Guruh", text="Guruh")
        self.students_tree.column("ID", width=40)
        self.students_tree.column("Ism", width=150)
        self.students_tree.column("Guruh", width=80)
        self.students_tree.pack(fill=tk.BOTH, expand=True)
        
        scrollbar.config(command=self.students_tree.yview)
        
        btn_frame = tk.Frame(students_frame, bg="#34495e")
        btn_frame.pack(pady=5, padx=10, fill=tk.X)
        
        retrain_btn = tk.Button(btn_frame, text="🔄 Modelni Yangilash",
                               command=self.retrain_model, bg="#f39c12", fg="white",
                               font=("Arial", 9, "bold"), pady=5)
        retrain_btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        delete_btn = tk.Button(btn_frame, text="🗑️ O'chirish",
                              command=self.delete_student, bg="#e74c3c", fg="white",
                              font=("Arial", 9, "bold"), pady=5)
        delete_btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        self.load_students()
        
        # Davomat ro'yxati
        attendance_frame = tk.LabelFrame(right_panel, text="📋 Bugungi Davomat", 
                                        font=("Arial", 11, "bold"), bg="#34495e", fg="white")
        attendance_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        
        att_tree_frame = tk.Frame(attendance_frame, bg="#34495e")
        att_tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        att_scrollbar = ttk.Scrollbar(att_tree_frame)
        att_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.attendance_tree = ttk.Treeview(att_tree_frame, columns=("Ism", "Guruh", "Vaqt"),
                                           show="headings", height=5,
                                           yscrollcommand=att_scrollbar.set)
        self.attendance_tree.heading("Ism", text="Ism")
        self.attendance_tree.heading("Guruh", text="Guruh")
        self.attendance_tree.heading("Vaqt", text="Vaqt")
        self.attendance_tree.column("Ism", width=120)
        self.attendance_tree.column("Guruh", width=70)
        self.attendance_tree.column("Vaqt", width=90)
        self.attendance_tree.pack(fill=tk.BOTH, expand=True)
        
        att_scrollbar.config(command=self.attendance_tree.yview)
        
        att_btn_frame = tk.Frame(attendance_frame, bg="#34495e")
        att_btn_frame.pack(pady=5, padx=10, fill=tk.X)
        
        refresh_btn = tk.Button(att_btn_frame, text="🔄 Yangilash",
                               command=self.load_attendance, bg="#16a085", fg="white",
                               font=("Arial", 9, "bold"), pady=5)
        refresh_btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        export_btn = tk.Button(att_btn_frame, text="📊 Export",
                              command=self.export_attendance, bg="#9b59b6", fg="white",
                              font=("Arial", 9, "bold"), pady=5)
        export_btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        self.load_attendance()
        
    def select_image(self):
        """Rasm tanlash"""
        file_path = filedialog.askopenfilename(
            title="Talaba rasmini tanlang",
            filetypes=[("Image files", "*.jpg *.jpeg *.png"), ("All files", "*.*")]
        )
        
        if file_path:
            img = cv2.imread(file_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                messagebox.showwarning("Ogohlantirish", "Rasmda yuz topilmadi!")
                return
            elif len(faces) > 1:
                messagebox.showwarning("Ogohlantirish", "Rasmda bir nechta yuz topildi!")
                return
            
            self.selected_image_path = file_path
            filename = os.path.basename(file_path)
            self.image_label.config(text=f"✅ {filename}", fg="#2ecc71")
            
    def save_student(self):
        """Talabani saqlash"""
        ism = self.ism_entry.get().strip()
        familiya = self.familiya_entry.get().strip()
        guruh = self.guruh_entry.get().strip()
        
        if not ism or not familiya or not guruh:
            messagebox.showwarning("Ogohlantirish", "Barcha ma'lumotlarni to'ldiring!")
            return
            
        if not self.selected_image_path:
            messagebox.showwarning("Ogohlantirish", "Iltimos, rasm tanlang!")
            return
        
        try:
            conn = sqlite3.connect('davomat.db')
            cursor = conn.cursor()
            
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            cursor.execute('''
                INSERT INTO talabalar (ism, familiya, guruh, rasm_fayl, qoshilgan_sana)
                VALUES (?, ?, ?, ?, ?)
            ''', (ism, familiya, guruh, "", current_time))
            
            student_id = cursor.lastrowid
            
            file_ext = os.path.splitext(self.selected_image_path)[1]
            new_filename = f"student_{student_id}{file_ext}"
            new_path = os.path.join(self.images_dir, new_filename)
            shutil.copy2(self.selected_image_path, new_path)
            
            cursor.execute('UPDATE talabalar SET rasm_fayl = ? WHERE id = ?', 
                         (new_filename, student_id))
            
            conn.commit()
            conn.close()
            
            self.ism_entry.delete(0, tk.END)
            self.familiya_entry.delete(0, tk.END)
            self.guruh_entry.delete(0, tk.END)
            self.selected_image_path = None
            self.image_label.config(text="Rasm tanlanmagan", fg="#ecf0f1")
            
            self.load_students()
            messagebox.showinfo("Muvaffaqiyat", 
                              f"{ism} {familiya} qo'shildi!\n\n"
                              "⚠️ 'Modelni Yangilash' tugmasini bosing!")
            
        except Exception as e:
            messagebox.showerror("Xato", f"Xatolik: {str(e)}")
            
    def load_students(self):
        """Talabalar ro'yxatini yuklash"""
        for item in self.students_tree.get_children():
            self.students_tree.delete(item)
            
        conn = sqlite3.connect('davomat.db')
        cursor = conn.cursor()
        cursor.execute('SELECT id, ism, familiya, guruh FROM talabalar ORDER BY guruh, familiya')
        
        for student_id, ism, familiya, guruh in cursor.fetchall():
            self.students_tree.insert('', 'end', values=(student_id, f"{ism} {familiya}", guruh))
            
        conn.close()
        
    def delete_student(self):
        """Talabani o'chirish"""
        selected = self.students_tree.selection()
        if not selected:
            messagebox.showwarning("Ogohlantirish", "Talabani tanlang!")
            return
            
        item = self.students_tree.item(selected[0])
        student_id = item['values'][0]
        student_name = item['values'][1]
        
        if messagebox.askyesno("Tasdiqlash", f"{student_name}ni o'chirmoqchimisiz?"):
            try:
                conn = sqlite3.connect('davomat.db')
                cursor = conn.cursor()
                
                cursor.execute('SELECT rasm_fayl FROM talabalar WHERE id = ?', (student_id,))
                result = cursor.fetchone()
                if result:
                    img_path = os.path.join(self.images_dir, result[0])
                    if os.path.exists(img_path):
                        os.remove(img_path)
                
                cursor.execute('DELETE FROM talabalar WHERE id = ?', (student_id,))
                cursor.execute('DELETE FROM davomat WHERE talaba_id = ?', (student_id,))
                
                conn.commit()
                conn.close()
                
                self.load_students()
                messagebox.showinfo("Muvaffaqiyat", "Talaba o'chirildi!")
                
            except Exception as e:
                messagebox.showerror("Xato", f"Xatolik: {str(e)}")
                
    def retrain_model(self):
        """Modelni qayta o'rgatish"""
        conn = sqlite3.connect('davomat.db')
        cursor = conn.cursor()
        cursor.execute('SELECT id, rasm_fayl FROM talabalar')
        students = cursor.fetchall()
        conn.close()
        
        if len(students) == 0:
            messagebox.showwarning("Ogohlantirish", "Hech qanday talaba yo'q!")
            return
        
        try:
            faces = []
            labels = []
            
            for student_id, img_file in students:
                img_path = os.path.join(self.images_dir, img_file)
                if os.path.exists(img_path):
                    img = cv2.imread(img_path)
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    face_locations = self.face_cascade.detectMultiScale(gray, 1.3, 5)
                    
                    if len(face_locations) > 0:
                        (x, y, w, h) = face_locations[0]
                        face = gray[y:y+h, x:x+w]
                        faces.append(face)
                        labels.append(student_id)
            
            if len(faces) > 0:
                self.recognizer.train(faces, np.array(labels))
                self.recognizer.write(self.model_file)
                messagebox.showinfo("Muvaffaqiyat", 
                                  f"Model o'rgatildi!\n{len(faces)} ta yuz ishlatildi.")
            else:
                messagebox.showwarning("Ogohlantirish", "Hech qanday yuz topilmadi!")
                
        except Exception as e:
            messagebox.showerror("Xato", f"O'rgatishda xatolik: {str(e)}")
            
    def load_model(self):
        """Modelni yuklash"""
        if os.path.exists(self.model_file):
            try:
                self.recognizer.read(self.model_file)
            except:
                pass
                
    def start_camera(self):
        """Kamerani ishga tushirish"""
        if not os.path.exists(self.model_file):
            messagebox.showwarning("Ogohlantirish", 
                                 "Model topilmadi!\n\n"
                                 "Avval talabalar qo'shing va 'Modelni Yangilash' tugmasini bosing.")
            return
            
        self.video_capture = cv2.VideoCapture(0)
        if not self.video_capture.isOpened():
            messagebox.showerror("Xato", "Kamerani ochib bo'lmadi!")
            return
            
        self.is_camera_running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_label.config(text="✅ Davomat olinmoqda...", fg="#2ecc71")
        self.last_recognized = {}
        self.update_camera()
        
    def stop_camera(self):
        """Kamerani to'xtatish"""
        self.is_camera_running = False
        if self.video_capture:
            self.video_capture.release()
        self.camera_frame.config(image='')
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_label.config(text="⏹️ Davomat to'xtatildi", fg="#ecf0f1")
        
    def update_camera(self):
        """Kamera tasvirini yangilash"""
        if self.is_camera_running:
            ret, frame = self.video_capture.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
                
                for (x, y, w, h) in faces:
                    roi_gray = gray[y:y+h, x:x+w]
                    
                    try:
                        student_id, confidence = self.recognizer.predict(roi_gray)
                        
                        if confidence < 70:
                            student_info = self.get_student_info(student_id)
                            if student_info:
                                name = f"{student_info[0]} {student_info[1]}"
                                guruh = student_info[2]
                                conf_text = f"{round(100 - confidence)}%"
                                color = (0, 255, 0)
                                
                                current_time = datetime.now()
                                if student_id not in self.last_recognized or \
                                   (current_time - self.last_recognized[student_id]).seconds > 5:
                                    self.mark_attendance(student_id, name, guruh)
                                    self.last_recognized[student_id] = current_time
                            else:
                                name = "Ma'lumot topilmadi"
                                conf_text = ""
                                color = (0, 165, 255)
                        else:
                            name = "Noma'lum"
                            conf_text = ""
                            color = (0, 0, 255)
                    except:
                        name = "Tanilmadi"
                        conf_text = ""
                        color = (0, 0, 255)
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.rectangle(frame, (x, y+h-35), (x+w, y+h), color, cv2.FILLED)
                    
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    cv2.putText(frame, f"{name} {conf_text}", (x+6, y+h-6),
                              font, 0.5, (255, 255, 255), 1)
                
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame)
                img = img.resize((640, 480))
                imgtk = ImageTk.PhotoImage(image=img)
                self.camera_frame.imgtk = imgtk
                self.camera_frame.configure(image=imgtk)
            
            self.root.after(10, self.update_camera)
            
    def get_student_info(self, student_id):
        """Talaba ma'lumotlarini olish"""
        conn = sqlite3.connect('davomat.db')
        cursor = conn.cursor()
        cursor.execute('SELECT ism, familiya, guruh FROM talabalar WHERE id = ?', (student_id,))
        result = cursor.fetchone()
        conn.close()
        return result
        
    def mark_attendance(self, student_id, name, guruh):
        """Davomatni belgilash"""
        today = datetime.now().strftime("%Y-%m-%d")
        current_time = datetime.now().strftime("%H:%M:%S")
        
        conn = sqlite3.connect('davomat.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id FROM davomat WHERE talaba_id = ? AND sana = ?
        ''', (student_id, today))
        
        if cursor.fetchone() is None:
            cursor.execute('''
                INSERT INTO davomat (talaba_id, ism_familiya, guruh, sana, vaqt)
                VALUES (?, ?, ?, ?, ?)
            ''', (student_id, name, guruh, today, current_time))
            conn.commit()
            self.load_attendance()
            
            # Muvaffaqiyatli xabar
            self.show_notification(f"✅ Davomat Qilindi!\n\n"
                                 f"Talaba: {name}\n"
                                 f"Guruh: {guruh}\n"
                                 f"Vaqt: {current_time}", "success")
        else:
            # Takroriy urinish xabari
            self.show_notification(f"⚠️ Davomat Allaqachon Qilingan!\n\n"
                                 f"Talaba: {name}\n"
                                 f"Guruh: {guruh}\n\n"
                                 f"Siz bugun {guruh} guruhida davomat qilingansiz!", "warning")
            
        conn.close()
    
    def show_notification(self, message, msg_type="info"):
        """Xabar oynasini ko'rsatish"""
        notification = tk.Toplevel(self.root)
        notification.title("Xabar")
        notification.resizable(False, False)
        
        # Ranglar
        if msg_type == "success":
            bg_color = "#27ae60"
            frame_color = "#229954"
            icon = "✅"
        elif msg_type == "warning":
            bg_color = "#f39c12"
            frame_color = "#e67e22"
            icon = "⚠️"
        else:
            bg_color = "#3498db"
            frame_color = "#2980b9"
            icon = "ℹ️"
        
        notification.configure(bg=frame_color)
        
        # Asosiy frame
        main_frame = tk.Frame(notification, bg=bg_color, padx=30, pady=25)
        main_frame.pack(padx=3, pady=3)
        
        # Icon
        icon_label = tk.Label(main_frame, text=icon, font=("Arial", 50),
                             bg=bg_color, fg="white")
        icon_label.pack(pady=(0, 15))
        
        # Xabar matni
        message_label = tk.Label(main_frame, text=message, 
                                font=("Arial", 11),
                                bg=bg_color, fg="white", 
                                justify=tk.CENTER,
                                wraplength=350)
        message_label.pack(pady=(0, 20))
        
        # OK tugmasi
        ok_btn = tk.Button(main_frame, text="OK", command=notification.destroy,
                          bg="white", fg=bg_color, 
                          font=("Arial", 10, "bold"),
                          width=12, height=1,
                          relief=tk.FLAT, 
                          cursor="hand2",
                          activebackground="#ecf0f1",
                          activeforeground=bg_color,
                          bd=0)
        ok_btn.pack(pady=(0, 5))
        
        # Oynani yangilash va o'lchamlarni olish
        notification.update_idletasks()
        
        # Oynani markazlashtirish
        screen_width = notification.winfo_screenwidth()
        screen_height = notification.winfo_screenheight()
        window_width = notification.winfo_width()
        window_height = notification.winfo_height()
        
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        
        notification.geometry(f"+{x}+{y}")
        
        notification.transient(self.root)
        notification.grab_set()
        
        # 4 soniyadan keyin avtomatik yopilish
        notification.after(4000, notification.destroy)
        
    def load_attendance(self):
        """Bugungi davomatni yuklash"""
        today = datetime.now().strftime("%Y-%m-%d")
        
        for item in self.attendance_tree.get_children():
            self.attendance_tree.delete(item)
            
        conn = sqlite3.connect('davomat.db')
        cursor = conn.cursor()
        cursor.execute('''
            SELECT ism_familiya, guruh, vaqt FROM davomat 
            WHERE sana = ? 
            ORDER BY vaqt DESC
        ''', (today,))
        
        for row in cursor.fetchall():
            self.attendance_tree.insert('', 0, values=row)
            
        conn.close()
        
    def export_attendance(self):
        """Davomatni CSV ga export qilish"""
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialfile=f"davomat_{datetime.now().strftime('%Y%m%d')}.csv"
        )
        
        if filename:
            try:
                conn = sqlite3.connect('davomat.db')
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT ism_familiya, guruh, sana, vaqt FROM davomat 
                    ORDER BY sana DESC, vaqt DESC
                ''')
                
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write("Ism Familiya,Guruh,Sana,Vaqt\n")
                    for row in cursor.fetchall():
                        f.write(f"{row[0]},{row[1]},{row[2]},{row[3]}\n")
                
                conn.close()
                messagebox.showinfo("Muvaffaqiyat", "Davomat export qilindi!")
            except Exception as e:
                messagebox.showerror("Xato", f"Export xatolik: {str(e)}")
        
    def __del__(self):
        """Resurslarni tozalash"""
        if self.video_capture:
            self.video_capture.release()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceAttendanceSystem(root)
    root.mainloop()