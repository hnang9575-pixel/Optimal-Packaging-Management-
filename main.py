import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import math
import cv2
import numpy as np
from keras.models import load_model
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk, ImageOps, ImageDraw
import json
import random
import shutil
import time
import uuid

try:
    from ctypes import windll
    windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass


class AdvancedManualPackagingApp:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        self.window.state('zoomed')
        self.window.configure(bg="#1e1e1e")

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.database_path = os.path.join(self.base_dir, "data.json")
        self.model = None
        self.class_names = []
        self.stored_data = {}
        self._background_since = None
        self._display_reset_active = False
        self._last_reference_check = 0.0
        self._reference_match = None
        self._model_prediction_margin = 0.0
        self._orb = cv2.ORB_create(nfeatures=1200)
        self._reference_matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.standard_boxes = []
        self.last_predicted_box = None
        self._inline_editor = None

        self.box_cushion_enabled = False
        self.box_cushion_cm = 0.0

        self.load_ai_resources()
        self.load_database_from_json()
        self.rebuild_image_references()
        self.load_box_standards()
        self.build_menu_bar()

        self.current_scanned_item = None
        self.last_printed_label = None
        self.saved_items_list = []
        self.video = cv2.VideoCapture(1)
        if not self.video.isOpened():
            self.video = cv2.VideoCapture(0)

        self.top_frame = tk.Frame(window, bg="#1e1e1e")
        self.top_frame.pack(fill=tk.BOTH, expand=True, padx=30, pady=12)

        self.top_frame.columnconfigure(0, weight=3)
        self.top_frame.columnconfigure(1, weight=2)
        self.top_frame.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(self.top_frame, bg="#000", highlightthickness=2, highlightbackground="#333")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        self.list_frame = tk.Frame(self.top_frame, bg="#2d2d2d")
        self.list_frame.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        header_row = tk.Frame(self.list_frame, bg="#2d2d2d")
        header_row.pack(fill=tk.X, padx=10, pady=(10, 5))

        tk.Label(
            header_row,
            text="SAVED ITEMS LIST",
            font=("Segoe UI", 12, "bold"),
            fg="#4a90e2",
            bg="#2d2d2d"
        ).pack(side=tk.LEFT)

        tk.Button(
            header_row,
            text="DELETE ITEM",
            command=self.delete_selected_saved_item,
            bg="#e53935",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=3
        ).pack(side=tk.RIGHT, padx=(6, 0))

        tk.Button(
            header_row,
            text="+ ADD / EDIT ITEM",
            command=self.open_add_item_modal,
            bg="#3a7bd5",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3
        ).pack(side=tk.RIGHT)

        self.item_desc_label = tk.Label(
            self.list_frame,
            text="คำอธิบายสินค้า: ยังไม่มีข้อมูลสินค้า (คลิกช่อง Cushion (cm) เพื่อกรอกตัวเลขกันกระแทก)",
            font=("Segoe UI", 10),
            fg="#e0e0e0",
            bg="#252525",
            wraplength=440,
            justify="left",
            padx=10,
            pady=6
        )
        self.item_desc_label.pack(fill=tk.X, padx=10, pady=(0, 5))

        tree_frame = tk.Frame(self.list_frame, bg="#2d2d2d")
        tree_frame.pack(padx=10, pady=(0, 10), fill=tk.BOTH, expand=True)
        self.tree = ttk.Treeview(
            tree_frame,
            columns=("No", "Object", "Size (cm)", "Placement", "Cushion"),
            show='headings'
        )
        tree_scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scrollbar.set)
        self.tree.heading("No", text="No.")
        self.tree.heading("Object", text="Object")
        self.tree.heading("Size (cm)", text="W x L x H (cm)")
        self.tree.heading("Placement", text="Placement")
        self.tree.heading("Cushion", text="Cushion (cm)")

        self.tree.column("No", width=40, anchor="center")
        self.tree.column("Object", width=90, anchor="center")
        self.tree.column("Size (cm)", width=110, anchor="center")
        self.tree.column("Placement", width=135, anchor="w")
        self.tree.column("Cushion", width=90, anchor="center")

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)
        self.tree.bind("<Button-1>", self.on_tree_click)
        self.tree.bind("<Double-1>", self.on_tree_double_click)
        self.tree.bind("<Delete>", lambda e: self.delete_selected_saved_item())

        box_cush_bar = tk.Frame(window, bg="#252525", padx=30, pady=8)
        box_cush_bar.pack(fill=tk.X, padx=30, pady=(0, 6))

        self.box_cushion_var = tk.BooleanVar(value=self.box_cushion_enabled)
        self.box_cushion_entry = tk.Entry(
            box_cush_bar,
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#000000",
            insertbackground="#000000",
            width=8,
            state="disabled"
        )

        def on_toggle_box_cushion():
            enabled = self.box_cushion_var.get()
            self.box_cushion_enabled = enabled
            if enabled:
                self.box_cushion_entry.config(state="normal")
                if not self.box_cushion_entry.get().strip():
                    self.box_cushion_entry.insert(0, "1.0")
            else:
                self.box_cushion_entry.delete(0, tk.END)
                self.box_cushion_entry.config(state="disabled")
            self.read_box_cushion_values()
            if self.saved_items_list:
                self.predict_box()

        tk.Checkbutton(
            box_cush_bar,
            text="กล่องใช้กันกระแทก",
            variable=self.box_cushion_var,
            command=on_toggle_box_cushion,
            font=("Segoe UI", 10, "bold"),
            fg="#ffcc00",
            bg="#252525",
            selectcolor="#1e1e1e",
            activebackground="#252525",
            activeforeground="#ffcc00"
        ).pack(side=tk.LEFT)

        tk.Label(
            box_cush_bar,
            text="ระบุความหนากันกระแทกกล่อง (cm):",
            font=("Segoe UI", 10),
            fg="white",
            bg="#252525"
        ).pack(side=tk.LEFT, padx=(10, 4))

        self.box_cushion_entry.pack(side=tk.LEFT)

        def on_box_cush_entry_change(event=None):
            self.read_box_cushion_values()
            if self.saved_items_list:
                self.predict_box()

        self.box_cushion_entry.bind("<KeyRelease>", on_box_cush_entry_change)

        tk.Label(
            box_cush_bar,
            text="* หากไม่ใช้กันกระแทกกล่อง ระบบจะเผื่อพื้นที่ว่างไม่ให้ชิดขอบประมาณ 2% ของกล่องอัตโนมัติ",
            font=("Segoe UI", 9),
            fg="#b0bec5",
            bg="#252525"
        ).pack(side=tk.RIGHT)

        self.dash_frame = tk.Frame(window, bg="#1e1e1e")
        self.dash_frame.pack(fill=tk.X, padx=50, pady=10)

        self.display_labels = {}
        for text in ["WIDTH", "LENGTH", "HEIGHT"]:
            f = tk.Frame(self.dash_frame, bg="#1e1e1e")
            f.pack(side=tk.LEFT, expand=True)
            tk.Label(f, text=text, font=("Segoe UI", 11, "bold"), fg="#ffffff", bg="#1e1e1e").pack()

            val_frame = tk.Frame(f, bg="#1e1e1e")
            val_frame.pack()

            lbl = tk.Label(val_frame, text="0.00", font=("Segoe UI", 42, "bold"), fg="#ffcc00", bg="#1e1e1e")
            lbl.pack(side=tk.LEFT)
            tk.Label(val_frame, text="cm", font=("Segoe UI", 16, "bold"), fg="#ffffff", bg="#1e1e1e").pack(
                side=tk.LEFT, padx=5, pady=(16, 0)
            )
            self.display_labels[text] = lbl

        self.btn_container = tk.Frame(window, bg="#1e1e1e")
        self.btn_container.pack(fill=tk.X, padx=100, pady=(10, 20))

        tk.Label(
            self.btn_container,
            text="ค้นหาคลาส:",
            font=("Segoe UI", 10, "bold"),
            fg="white",
            bg="#1e1e1e"
        ).pack(side=tk.LEFT, padx=(0, 6))
        self.save_class_var = tk.StringVar()
        self.save_class_combo = ttk.Combobox(
            self.btn_container,
            textvariable=self.save_class_var,
            values=self.get_save_item_class_options(),
            state="normal",
            width=18
        )
        self.save_class_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.save_class_combo.bind("<KeyRelease>", self.filter_save_item_classes)

        self.btn_save = tk.Button(
            self.btn_container,
            text="SAVE ITEM",
            command=self.save_item,
            bg="#4a90e2",
            fg="white",
            font=("Segoe UI", 13, "bold"),
            width=16,
            height=2
        )
        self.btn_save.pack(side=tk.LEFT, padx=(0, 15))

        self.btn_predict = tk.Button(
            self.btn_container,
            text="PREDICT BOX",
            command=self.predict_box,
            bg="#00ff88",
            fg="black",
            font=("Segoe UI", 13, "bold"),
            width=16,
            height=2
        )
        self.btn_predict.pack(side=tk.LEFT, padx=(0, 15))

        self.btn_placement = tk.Button(
            self.btn_container,
            text="VIEW PLACEMENT",
            command=self.open_placement_guide,
            bg="#ffaa00",
            fg="black",
            font=("Segoe UI", 13, "bold"),
            width=18,
            height=2
        )
        self.btn_placement.pack(side=tk.LEFT)

        self.btn_reset = tk.Button(
            self.btn_container,
            text="RESET ALL DATA",
            command=self.reset_all,
            bg="#ff4444",
            fg="white",
            font=("Segoe UI", 13, "bold"),
            width=16,
            height=2
        )
        self.btn_reset.pack(side=tk.RIGHT)

        self.res_frame = tk.Frame(window, bg="#121212", padx=40, pady=18)
        self.res_frame.pack(fill=tk.X, side=tk.BOTTOM)

        self.res_box = tk.Label(
            self.res_frame,
            text="BEST FIT BOX: -",
            font=("Segoe UI", 17, "bold"),
            fg="white",
            bg="#121212"
        )
        self.res_box.pack(side=tk.LEFT)

        self.res_space = tk.Label(
            self.res_frame,
            text="EMPTY SPACE: 0.00 %",
            font=("Segoe UI", 15),
            fg="#ffcc00",
            bg="#121212"
        )
        self.res_space.pack(side=tk.RIGHT)

        self._photo_image = None
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.update()
        self.window.mainloop()

    def read_box_cushion_values(self):
        self.box_cushion_enabled = bool(self.box_cushion_var.get())
        if not self.box_cushion_enabled:
            self.box_cushion_cm = 0.0
            return self.box_cushion_cm
        try:
            val = float(self.box_cushion_entry.get().strip() or 0.0)
            self.box_cushion_cm = max(0.0, val)
        except ValueError:
            self.box_cushion_cm = 0.0
        return self.box_cushion_cm

    def get_item_effective_dims(self, item):
        w = float(item["width"])
        l = float(item["length"])
        h = float(item["height"])
        c_thick = max(0.0, float(item.get("cushion_cm", 0.0)))
        extra = 2.0 * c_thick
        return w + extra, l + extra, h + extra, c_thick > 0.0, c_thick

    def get_usable_box_bounds(self, box):
        self.read_box_cushion_values()
        if self.box_cushion_enabled and self.box_cushion_cm > 0:
            margin_w = self.box_cushion_cm
            margin_l = self.box_cushion_cm
            margin_h = self.box_cushion_cm
        else:
            margin_w = box["w"] * 0.02
            margin_l = box["l"] * 0.02
            margin_h = box["h"] * 0.02

        uw = max(1.0, box["w"] - margin_w)
        ul = max(1.0, box["l"] - margin_l)
        uh = max(1.0, box["h"] - margin_h)

        start_x = (box["w"] - uw) * 0.5
        start_y = (box["l"] - ul) * 0.5
        start_z = (box["h"] - uh) * 0.5
        return start_x, start_y, start_z, uw, ul, uh

    def build_menu_bar(self):
        menubar = tk.Menu(self.window, bg="#252525", fg="white")

        db_menu = tk.Menu(menubar, tearoff=0, bg="#252525", fg="white")
        db_menu.add_command(
            label="ดูข้อมูลสินค้าและภาพประกอบ",
            command=self.open_item_catalog_4_images
        )
        db_menu.add_command(
            label="แก้ไขค่าข้อมูลสินค้าและรูปภาพทั้ง",
            command=self.open_edit_database_window
        )
        db_menu.add_separator()
        db_menu.add_command(
            label="เพิ่ม / ดึงข้อมูลสินค้าด่วน",
            command=self.open_add_item_modal
        )
        menubar.add_cascade(label="ฐานข้อมูลสินค้า", menu=db_menu)

        box_menu = tk.Menu(menubar, tearoff=0, bg="#252525", fg="white")
        box_menu.add_command(
            label="ขนาดกล่องมาตรฐาน",
            command=self.open_edit_box_standards_window
        )
        menubar.add_cascade(label="การตั้งค่าบรรจุภัณฑ์", menu=box_menu)

        view_menu = tk.Menu(menubar, tearoff=0, bg="#252525", fg="white")
        view_menu.add_command(
            label="เปิดหน้าต่างจำลองการจัดวาง 3 มิติ (3D Placement)",
            command=self.open_placement_guide
        )
        menubar.add_cascade(label="การจำลอง 3 มิติ", menu=view_menu)

        self.window.config(menu=menubar)

    def normalize_item_images(self, item_dict):
        imgs = item_dict.get("images", [])
        if not isinstance(imgs, list):
            imgs = []
        padded = list(imgs[:4]) + [""] * max(0, 4 - len(imgs))
        return padded[:4]

    def make_image_photo(self, img_path, size=(220, 165), slot_label="ภาพที่"):
        resolved_path = self.resolve_item_image_path(img_path) if img_path else ""
        if resolved_path and os.path.exists(resolved_path):
            try:
                pil = Image.open(resolved_path).convert("RGB")
                fitted = ImageOps.fit(pil, size, Image.Resampling.LANCZOS)
                return ImageTk.PhotoImage(fitted), os.path.basename(img_path), True
            except Exception:
                pass

        placeholder = Image.new("RGB", size, (34, 38, 46))
        draw = ImageDraw.Draw(placeholder)
        draw.rectangle([4, 4, size[0] - 5, size[1] - 5], outline=(90, 100, 120), width=2)
        draw.text((16, size[1] // 2 - 14), f"{slot_label}", fill=(255, 204, 0))
        draw.text((16, size[1] // 2 + 6), "(ยังไม่ได้แนบรูป)", fill=(160, 170, 185))
        return ImageTk.PhotoImage(placeholder), "ยังไม่ได้แนบรูป", False

    def open_item_catalog_4_images(self):
        if not self.stored_data:
            messagebox.showinfo(
                "ไม่มีข้อมูลในฐานข้อมูล",
                "ยังไม่มีข้อมูลสินค้าใน data.json\nกรุณาไปที่เมนู 'ฐานข้อมูลสินค้า -> แก้ไขค่าข้อมูลสินค้าและรูปภาพทั้ง 4 รูป' เพื่อเพิ่มข้อมูลครับ"
            )
            return

        win = tk.Toplevel(self.window)
        win.title("ดูข้อมูลสินค้าทีทั้งหมด")
        win.geometry("1160x720")
        win.configure(bg="#1e1e1e")

        win.columnconfigure(0, weight=1)
        win.columnconfigure(1, weight=3)
        win.rowconfigure(0, weight=1)

        left_panel = tk.Frame(win, bg="#252525", padx=12, pady=12)
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(15, 8), pady=15)

        tk.Label(
            left_panel,
            text="รายการสินค้าที่มีในระบบ",
            font=("Segoe UI", 12, "bold"),
            fg="#00ff88",
            bg="#252525"
        ).pack(anchor="w", pady=(0, 8))

        listbox = tk.Listbox(
            left_panel,
            font=("Segoe UI", 11),
            bg="#1b1b1b",
            fg="white",
            selectbackground="#3a7bd5",
            selectforeground="white",
            height=22
        )
        listbox.pack(fill=tk.BOTH, expand=True)

        keys = sorted(self.stored_data.keys())
        for k in keys:
            d = self.stored_data[k]
            listbox.insert(tk.END, f"{k}  ({d.get('width', 0)}×{d.get('length', 0)}×{d.get('height', 0)} cm)")

        right_panel = tk.Frame(win, bg="#1e1e1e", padx=8, pady=15)
        right_panel.grid(row=0, column=1, sticky="nsew", padx=(0, 15))

        title_row = tk.Frame(right_panel, bg="#1e1e1e")
        title_row.pack(fill=tk.X, pady=(0, 8))

        selected_title = tk.Label(
            title_row,
            text="รายละเอียดชิ้นงาน",
            font=("Segoe UI", 16, "bold"),
            fg="#ffcc00",
            bg="#1e1e1e"
        )
        selected_title.pack(side=tk.LEFT)

        photo_refs = []
        img_grid = tk.Frame(right_panel, bg="#282828", padx=12, pady=12)
        img_grid.pack(fill=tk.X, pady=(0, 10))

        tk.Label(
            img_grid,
            text="ภาพประกอบชิ้นงาน ",
            font=("Segoe UI", 11, "bold"),
            fg="#64b5f6",
            bg="#282828"
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

        img_labels = []
        caption_labels = []
        view_names = ["รูปที่ 1 (ด้านบน)", "รูปที่ 2 (ด้านหน้า)", "รูปที่ 3 (ด้านข้าง)", "รูปที่ 4 (รายละเอียด)"]

        for i in range(4):
            cell = tk.Frame(img_grid, bg="#1b1b1b", padx=6, pady=6, highlightthickness=1, highlightbackground="#3a3a3a")
            cell.grid(row=1, column=i, padx=5, sticky="n")
            lbl_img = tk.Label(cell, bg="#1b1b1b")
            lbl_img.pack()
            lbl_cap = tk.Label(cell, text=view_names[i], font=("Segoe UI", 8), fg="#cccccc", bg="#1b1b1b", wraplength=180)
            lbl_cap.pack(pady=(4, 0))
            img_labels.append(lbl_img)
            caption_labels.append(lbl_cap)

        detail_box = tk.Frame(right_panel, bg="#252525", padx=15, pady=12)
        detail_box.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            detail_box,
            text="รายละเอียดคุณลักษณะชิ้นงานทั้งหมด",
            font=("Segoe UI", 11, "bold"),
            fg="#00ff88",
            bg="#252525"
        ).pack(anchor="w", pady=(0, 6))

        detail_text = tk.Text(
            detail_box,
            bg="#181818",
            fg="#f0f0f0",
            font=("Segoe UI", 10),
            wrap=tk.WORD,
            height=11
        )
        detail_text.pack(fill=tk.BOTH, expand=True)

        current_key_holder = {"key": keys[0]}

        def load_item_detail(item_key):
            current_key_holder["key"] = item_key
            d = self.stored_data.get(item_key, {})
            w = float(d.get("width", 0.0))
            l = float(d.get("length", 0.0))
            h = float(d.get("height", 0.0))
            vol = w * l * h
            weight = float(d.get("weight", 0.0))
            p_type = d.get("placement_type", "auto")
            desc = d.get("description", "-")
            c_thick = float(d.get("cushion_cm", 0.0))
            imgs = self.normalize_item_images(d)

            selected_title.config(text=f"ชิ้นงาน: {item_key.upper()}")
            photo_refs.clear()

            for i in range(4):
                tk_img, fname, ok = self.make_image_photo(imgs[i], size=(185, 135), slot_label=view_names[i])
                photo_refs.append(tk_img)
                img_labels[i].config(image=tk_img)
                caption_labels[i].config(text=f"{view_names[i]}\n{fname}", fg="#a5d6a7" if ok else "#ef9a9a")

            detail_text.delete("1.0", tk.END)
            detail_text.insert(
                tk.END,
                f"ชื่อสินค้า (Key / Label) : {item_key}\n"
                f"ขนาด กว้าง × ยาว × สูง   : {w:.2f} × {l:.2f} × {h:.2f} cm\n"
                f"ปริมาตรโดยประมาณ       : {vol:.2f} cm³\n"
                f"น้ำหนักโดยประมาณ        : {weight:.2f} g\n"
                f"กันกระแทกชิ้นงาน         : {c_thick:.1f} cm\n"
                f"รูปแบบการจัดวางในกล่อง : {p_type}\n"
                f"คำอธิบาย / ข้อควรระวัง : {desc}\n"
                f"ไฟล์รูปภาพทั้ง 4 รูป    :\n"
                f"  1) {imgs[0] or '-'}\n"
                f"  2) {imgs[1] or '-'}\n"
                f"  3) {imgs[2] or '-'}\n"
                f"  4) {imgs[3] or '-'}\n"
            )

        def on_select_list(event):
            sel = listbox.curselection()
            if sel:
                load_item_detail(keys[sel[0]])

        listbox.bind("<<ListboxSelect>>", on_select_list)

        def edit_this_item():
            win.destroy()
            self.open_edit_database_window(initial_key=current_key_holder["key"])

        def use_as_scanned():
            k = current_key_holder["key"]
            d = self.stored_data.get(k, {})
            c_thick = float(d.get("cushion_cm", 0.0))
            self.current_scanned_item = {
                "name": k,
                "width": float(d.get("width", 0.0)),
                "length": float(d.get("length", 0.0)),
                "height": float(d.get("height", 0.0)),
                "weight": float(d.get("weight", 200.0)),
                "placement_type": d.get("placement_type", "auto"),
                "description": d.get("description", "สินค้าทั่วไป"),
                "cushion_cm": c_thick,
                "use_cushion": c_thick > 0.0
            }
            self.display_labels["WIDTH"].config(text=f"{self.current_scanned_item['width']:.2f}")
            self.display_labels["LENGTH"].config(text=f"{self.current_scanned_item['length']:.2f}")
            self.display_labels["HEIGHT"].config(text=f"{self.current_scanned_item['height']:.2f}")
            self.item_desc_label.config(text=f"เลือกชิ้นงาน [{k.upper()}]: {self.current_scanned_item['description']}")
            messagebox.showinfo("เลือกชิ้นงานแล้ว", f"นำข้อมูล '{k}' ขึ้นหน้าจอหลักพร้อมกด SAVE ITEM ได้ทันที")

        btn_row = tk.Frame(right_panel, bg="#1e1e1e")
        btn_row.pack(fill=tk.X, pady=(10, 0))

        tk.Button(
            btn_row,
            text="นำชิ้นงานนี้ขึ้นหน้าจอหลัก",
            command=use_as_scanned,
            bg="#00c853",
            fg="black",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=6
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            btn_row,
            text="แก้ไขข้อมูลและรูปของชิ้นนี้",
            command=edit_this_item,
            bg="#ff9800",
            fg="black",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=6
        ).pack(side=tk.LEFT)

        listbox.selection_set(0)
        load_item_detail(keys[0])

    def open_edit_database_window(self, initial_key=None):
        win = tk.Toplevel(self.window)
        win.title("แก้ไขค่าข้อมูลสินค้าและรูปประกอบ")
        win.geometry("1020x710")
        win.configure(bg="#1e1e1e")
        win.transient(self.window)
        win.grab_set()

        win.columnconfigure(0, weight=1)
        win.columnconfigure(1, weight=2)
        win.rowconfigure(0, weight=1)

        left = tk.Frame(win, bg="#252525", padx=12, pady=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(15, 8), pady=15)

        tk.Label(
            left,
            text="เลือกสินค้าที่ต้องการแก้ไข",
            font=("Segoe UI", 11, "bold"),
            fg="#ffcc00",
            bg="#252525"
        ).pack(anchor="w", pady=(0, 6))

        item_listbox = tk.Listbox(
            left,
            font=("Segoe UI", 11),
            bg="#1b1b1b",
            fg="white",
            selectbackground="#3a7bd5",
            selectforeground="white"
        )
        item_listbox.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        def refresh_listbox(select_name=None):
            item_listbox.delete(0, tk.END)
            sorted_names = sorted(self.stored_data.keys())
            for idx, nm in enumerate(sorted_names):
                item_listbox.insert(tk.END, nm)
                if select_name and nm == select_name:
                    item_listbox.selection_clear(0, tk.END)
                    item_listbox.selection_set(idx)
            return sorted_names

        right = tk.Frame(win, bg="#252525", padx=16, pady=14)
        right.grid(row=0, column=1, sticky="nsew", padx=(0, 15), pady=15)

        tk.Label(
            right,
            text="แก้ไขรายละเอียด กันกระแทกชิ้นงาน และรูปภาพ 4 รูป",
            font=("Segoe UI", 13, "bold"),
            fg="#00ff88",
            bg="#252525"
        ).pack(anchor="w", pady=(0, 8))

        entries = {}
        form_rows = [
            ("name", "ชื่อสินค้า (Key):"),
            ("width", "กว้าง (cm):"),
            ("length", "ยาว (cm):"),
            ("height", "สูง (cm):"),
            ("weight", "น้ำหนัก (g):"),
            ("cushion_cm", "กันกระแทกชิ้นงาน (cm):"),
            ("description", "คำอธิบาย / ข้อควรระวัง:")
        ]

        for key, label_txt in form_rows:
            r = tk.Frame(right, bg="#252525")
            r.pack(fill=tk.X, pady=3)
            tk.Label(r, text=label_txt, font=("Segoe UI", 10, "bold"), fg="white", bg="#252525", width=22, anchor="w").pack(side=tk.LEFT)
            ent = tk.Entry(r, font=("Segoe UI", 10), bg="#ffffff", fg="#000000", insertbackground="#000000")
            ent.pack(side=tk.RIGHT, fill=tk.X, expand=True)
            entries[key] = ent

        place_row = tk.Frame(right, bg="#252525")
        place_row.pack(fill=tk.X, pady=4)
        tk.Label(place_row, text="รูปแบบการจัดวาง:", font=("Segoe UI", 10, "bold"), fg="#00ff88", bg="#252525", width=22, anchor="w").pack(side=tk.LEFT)
        place_var = tk.StringVar(value="auto")
        place_cb = ttk.Combobox(
            place_row,
            textvariable=place_var,
            state="readonly",
            values=["auto", "bottom", "middle", "top"]
        )
        place_cb.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        tk.Label(
            right,
            text="รูปอ้างอิงสำหรับตรวจจับ :",
            font=("Segoe UI", 10, "bold"),
            fg="#64b5f6",
            bg="#252525"
        ).pack(anchor="w", pady=(8, 4))

        selected_image_paths = []
        image_picker = tk.Frame(right, bg="#1f1f1f", padx=8, pady=8)
        image_picker.pack(fill=tk.BOTH, expand=True)
        image_list_frame = tk.Frame(image_picker, bg="#1f1f1f")
        image_list_frame.pack(fill=tk.BOTH, expand=True)
        image_listbox = tk.Listbox(
            image_list_frame, height=5, bg="#1b1b1b", fg="white",
            selectbackground="#3a7bd5"
        )
        image_scrollbar = ttk.Scrollbar(
            image_list_frame, orient=tk.VERTICAL, command=image_listbox.yview
        )
        image_listbox.configure(yscrollcommand=image_scrollbar.set)
        image_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        image_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def refresh_image_list():
            image_listbox.delete(0, tk.END)
            for image_path in selected_image_paths:
                image_listbox.insert(tk.END, os.path.basename(image_path))
            image_count_label.config(text=f"จำนวนรูป: {len(selected_image_paths)}")

        def add_images():
            paths = filedialog.askopenfilenames(
                parent=win,
                title="เลือกรูปอ้างอิงได้หลายรูป",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
            )
            for path in paths:
                if path not in selected_image_paths:
                    selected_image_paths.append(path)
            refresh_image_list()

        def remove_images():
            for index in reversed(list(image_listbox.curselection())):
                selected_image_paths.pop(index)
            refresh_image_list()

        image_controls = tk.Frame(image_picker, bg="#1f1f1f")
        image_controls.pack(fill=tk.X, pady=(5, 0))
        tk.Button(
            image_controls, text="เพิ่มรูป", command=add_images,
            bg="#ff9800", fg="black", font=("Segoe UI", 9, "bold")
        ).pack(side=tk.LEFT, padx=(0, 5))
        tk.Button(
            image_controls, text="ลบรูปที่เลือก", command=remove_images,
            bg="#555", fg="white", font=("Segoe UI", 9)
        ).pack(side=tk.LEFT)
        image_count_label = tk.Label(
            image_controls, text="จำนวนรูป: 0",
            font=("Segoe UI", 9), fg="#cccccc", bg="#1f1f1f"
        )
        image_count_label.pack(side=tk.RIGHT)

        original_key_holder = {"key": None}

        def load_form_from_key(k):
            d = self.stored_data.get(k)
            if not d:
                return
            original_key_holder["key"] = k
            entries["name"].delete(0, tk.END)
            entries["name"].insert(0, k)
            for f_key in ["width", "length", "height", "weight", "cushion_cm", "description"]:
                entries[f_key].delete(0, tk.END)
                if f_key == "cushion_cm":
                    entries[f_key].insert(0, str(d.get("cushion_cm", 0.0)))
                elif f_key in d and d[f_key] is not None:
                    entries[f_key].insert(0, str(d[f_key]))
            place_var.set(d.get("placement_type", "auto"))

            selected_image_paths[:] = self.get_item_image_paths(d)
            refresh_image_list()

        def on_list_select(event):
            sel = item_listbox.curselection()
            if sel:
                names = sorted(self.stored_data.keys())
                load_form_from_key(names[sel[0]])

        item_listbox.bind("<<ListboxSelect>>", on_list_select)

        def new_blank_item():
            original_key_holder["key"] = None
            for ent in entries.values():
                ent.delete(0, tk.END)
            entries["weight"].insert(0, "200")
            entries["cushion_cm"].insert(0, "0.0")
            entries["description"].insert(0, "สินค้าทั่วไป")
            place_var.set("auto")
            selected_image_paths.clear()
            refresh_image_list()
            entries["name"].focus_set()

        def save_edited_values():
            try:
                new_name = entries["name"].get().strip()
                w = float(entries["width"].get())
                l = float(entries["length"].get())
                h = float(entries["height"].get())
                weight = float(entries["weight"].get() or 200)
                c_thick = max(0.0, float(entries["cushion_cm"].get().strip() or 0.0))
                desc = entries["description"].get().strip() or "สินค้าทั่วไป"
                p_val = place_var.get().strip() or "auto"

                if not new_name or w <= 0 or l <= 0 or h <= 0:
                    raise ValueError("กรอกชื่อสินค้าและค่า กว้าง/ยาว/สูง ให้มากกว่า 0")

                old_key = original_key_holder["key"]
                stored_images = self.store_item_images(new_name, selected_image_paths)
                if old_key and old_key != new_name and old_key in self.stored_data:
                    del self.stored_data[old_key]
                self.stored_data[new_name] = {
                    "width": w,
                    "length": l,
                    "height": h,
                    "weight": weight,
                    "placement_type": p_val,
                    "description": desc,
                    "cushion_cm": c_thick,
                    "use_cushion": c_thick > 0.0,
                    "images": stored_images
                }
                self.save_database_to_json()
                self.rebuild_image_references()
                original_key_holder["key"] = new_name
                refresh_listbox(select_name=new_name)
                messagebox.showinfo("บันทึกสำเร็จ", f"บันทึก '{new_name}' พร้อมรูปอ้างอิง {len(stored_images)} รูปแล้ว")
            except (OSError, ValueError) as err:
                messagebox.showerror("ข้อมูลไม่ถูกต้อง", str(err))

        def delete_selected_item():
            target = original_key_holder["key"] or entries["name"].get().strip()
            if not target or target not in self.stored_data:
                messagebox.showwarning("แจ้งเตือน", "กรุณาเลือกรายการสินค้าที่ต้องการลบ")
                return
            if messagebox.askyesno("ยืนยันการลบ", f"ต้องการลบสินค้า '{target}' ออกจากฐานข้อมูลใช่หรือไม่?"):
                del self.stored_data[target]
                self.save_database_to_json()
                self.rebuild_image_references()
                refresh_listbox()
                new_blank_item()
                messagebox.showinfo("ลบเรียบร้อย", f"ลบ '{target}' ออกจาก data.json แล้ว")

        act_bar = tk.Frame(right, bg="#252525")
        act_bar.pack(fill=tk.X, pady=(10, 0))

        tk.Button(act_bar, text="+ สร้างรายการใหม่", command=new_blank_item, bg="#3a7bd5", fg="white", font=("Segoe UI", 10, "bold"), padx=10, pady=6).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(act_bar, text="บันทึกการแก้ไข", command=save_edited_values, bg="#00c853", fg="black", font=("Segoe UI", 10, "bold"), padx=14, pady=6).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(act_bar, text="ลบรายการนี้", command=delete_selected_item, bg="#e53935", fg="white", font=("Segoe UI", 10, "bold"), padx=10, pady=6).pack(side=tk.RIGHT)

        sorted_names = refresh_listbox(select_name=initial_key)
        if initial_key and initial_key in self.stored_data:
            load_form_from_key(initial_key)
        elif sorted_names:
            item_listbox.selection_set(0)
            load_form_from_key(sorted_names[0])
        else:
            new_blank_item()

    def open_edit_box_standards_window(self):
        win = tk.Toplevel(self.window)
        win.title("แก้ไขขนาดกล่องมาตรฐาน")
        win.geometry("620x390")
        win.configure(bg="#252525")
        win.transient(self.window)
        win.grab_set()

        tk.Label(
            win,
            text="ตั้งค่าขนาดกล่องมาตรฐาน (cm)",
            font=("Segoe UI", 12, "bold"),
            fg="#00ff88",
            bg="#252525"
        ).pack(pady=(12, 8))

        cols = ("Name", "W (cm)", "L (cm)", "H (cm)")
        tv = ttk.Treeview(win, columns=cols, show="headings", height=7)
        for c in cols:
            tv.heading(c, text=c)
            tv.column(c, width=130, anchor="center")
        tv.pack(padx=18, pady=(0, 10), fill=tk.X)

        def reload_boxes_tree():
            for row in tv.get_children():
                tv.delete(row)
            for b in self.standard_boxes:
                tv.insert("", tk.END, values=(b["name"], b["w"], b["l"], b["h"]))

        reload_boxes_tree()

        form = tk.Frame(win, bg="#252525")
        form.pack(fill=tk.X, padx=18, pady=6)

        box_entries = {}
        for k, lbl_txt in [
            ("name", "รหัสกล่อง"),
            ("w", "กว้าง (cm)"),
            ("l", "ยาว (cm)"),
            ("h", "สูง (cm)")
        ]:
            sub = tk.Frame(form, bg="#252525")
            sub.pack(side=tk.LEFT, padx=6, expand=True, fill=tk.X)
            tk.Label(sub, text=lbl_txt, font=("Segoe UI", 9, "bold"), fg="white", bg="#252525").pack()
            e = tk.Entry(sub, font=("Segoe UI", 10), bg="#ffffff", fg="#000000", insertbackground="#000000", width=11)
            e.pack()
            box_entries[k] = e

        def on_box_row_select(event):
            sel = tv.selection()
            if not sel:
                return
            vals = tv.item(sel[0], "values")
            for k, v in zip(["name", "w", "l", "h"], vals):
                box_entries[k].delete(0, tk.END)
                box_entries[k].insert(0, str(v))

        tv.bind("<<TreeviewSelect>>", on_box_row_select)

        def apply_box_change():
            try:
                b_name = box_entries["name"].get().strip()
                bw = float(box_entries["w"].get())
                bl = float(box_entries["l"].get())
                bh = float(box_entries["h"].get())
                if not b_name or bw <= 0 or bl <= 0 or bh <= 0:
                    raise ValueError("กรอกรหัสและขนาดกล่องให้ถูกต้อง")

                new_b = {"name": b_name, "w": bw, "l": bl, "h": bh}
                updated = False
                for i, existing in enumerate(self.standard_boxes):
                    if existing["name"].lower() == b_name.lower():
                        self.standard_boxes[i] = new_b
                        updated = True
                        break
                if not updated:
                    self.standard_boxes.append(new_b)

                reload_boxes_tree()
                if self.saved_items_list:
                    self.predict_box()
                messagebox.showinfo("สำเร็จ", f"อัปเดตขนาดกล่อง '{b_name}' เรียบร้อยแล้ว")
            except ValueError as err:
                messagebox.showerror("ข้อมูลไม่ถูกต้อง", str(err))

        tk.Button(
            win,
            text="บันทึก / เพิ่มขนาดกล่องนี้",
            command=apply_box_change,
            bg="#00c853",
            fg="black",
            font=("Segoe UI", 11, "bold"),
            padx=16,
            pady=6
        ).pack(pady=12)

    def load_ai_resources(self):
        try:
            self.model = load_model(os.path.join(self.base_dir, "keras_model.h5"), compile=False)
            with open(os.path.join(self.base_dir, "labels.txt"), "r", encoding="utf-8") as f:
                names = []
                for line in f.readlines():
                    clean = line.strip()
                    if not clean:
                        continue
                    parts = clean.split(' ', 1)
                    names.append(parts[1] if len(parts) > 1 else parts[0])
                self.class_names = names
        except Exception as e:
            print(f"Error AI: {e}")

    def load_database_from_json(self):
        if os.path.exists(self.database_path):
            try:
                with open(self.database_path, "r", encoding="utf-8") as f:
                    self.stored_data = json.load(f)
            except Exception as e:
                print(f"Error JSON: {e}")
                self.stored_data = {}
        else:
            self.stored_data = {}

    def save_database_to_json(self):
        temp_path = f"{self.database_path}.tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(self.stored_data, f, ensure_ascii=False, indent=2)
        os.replace(temp_path, self.database_path)

    def get_item_image_paths(self, item_data):
        images = item_data.get("images", [])
        if isinstance(images, str):
            images = [images]
        if not isinstance(images, list):
            return []
        return [path for path in images if isinstance(path, str) and path.strip()]

    def normalize_label(self, label):
        return "".join(char.casefold() for char in label if char.isalnum())

    def resolve_item_image_path(self, image_path):
        if os.path.isabs(image_path):
            return image_path
        return os.path.join(self.base_dir, image_path)

    def store_item_images(self, item_name, image_paths):
        image_dir = os.path.join(self.base_dir, "product_images")
        os.makedirs(image_dir, exist_ok=True)
        safe_name = "".join(
            char if char.isalnum() or char in ("-", "_") else "_"
            for char in item_name
        ).strip("_") or "item"
        stored_paths = []
        for image_path in image_paths:
            source = os.path.abspath(self.resolve_item_image_path(image_path))
            if not os.path.isfile(source):
                raise ValueError(f"ไม่พบไฟล์รูปภาพ: {image_path}")
            try:
                with Image.open(source) as image:
                    image.verify()
            except (OSError, ValueError) as err:
                raise ValueError(f"ไฟล์รูปภาพไม่ถูกต้อง: {image_path}") from err

            try:
                if os.path.commonpath([image_dir, source]) == image_dir:
                    stored_paths.append(os.path.relpath(source, self.base_dir))
                    continue
            except ValueError:
                pass

            extension = os.path.splitext(source)[1].lower() or ".jpg"
            destination = os.path.join(
                image_dir, f"{safe_name}_{uuid.uuid4().hex}{extension}"
            )
            shutil.copy2(source, destination)
            stored_paths.append(os.path.relpath(destination, self.base_dir))
        return stored_paths

    def rebuild_image_references(self):
        self._image_references = []
        model_labels = {self.normalize_label(name) for name in self.class_names}
        for item_name, item_data in self.stored_data.items():
            if self.normalize_label(item_name) in model_labels:
                continue
            for image_path in self.get_item_image_paths(item_data):
                resolved_path = self.resolve_item_image_path(image_path)
                try:
                    with Image.open(resolved_path) as source_image:
                        image = np.asarray(source_image.convert("L"))
                except OSError:
                    print(f"Image reference unavailable: {resolved_path}")
                    continue
                image = cv2.resize(image, (320, 320), interpolation=cv2.INTER_AREA)
                _, descriptors = self._orb.detectAndCompute(image, None)
                if descriptors is not None and len(descriptors) >= 8:
                    self._image_references.append((item_name, descriptors))

    def match_reference_image(self, frame):
        if not self._image_references:
            return None

        height, width = frame.shape[:2]
        roi = frame[
            int(height * 0.15):int(height * 0.85),
            int(width * 0.20):int(width * 0.80)
            
        ]
        if roi.size == 0:
            return None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (320, 320), interpolation=cv2.INTER_AREA)
        _, query_descriptors = self._orb.detectAndCompute(gray, None)
        if query_descriptors is None or len(query_descriptors) < 8:
            return None

        scores = {}
        for item_name, reference_descriptors in self._image_references:
            matches = self._reference_matcher.knnMatch(
                reference_descriptors, query_descriptors, k=2
            )
            good_matches = sum(
                1 for pair in matches
                if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance
            )
            scores[item_name] = max(scores.get(item_name, 0), good_matches)

        ranked = sorted(scores.items(), key=lambda score: score[1], reverse=True)
        if not ranked or ranked[0][1] < 20:
            return None
        if len(ranked) > 1 and (
            ranked[0][1] < ranked[1][1] * 1.5
            or ranked[0][1] - ranked[1][1] < 8
        ):
            return None

        confidence = min(0.99, 0.5 + (ranked[0][1] - 20) / 50.0)
        return ranked[0][0], confidence

    def reset_scanned_object(self):
        self.current_scanned_item = None
        self.last_printed_label = None
        self._display_reset_active = True
        for label in self.display_labels.values():
            label.config(text="0.00")
        self.item_desc_label.config(text="คำอธิบายสินค้า: ไม่พบวัตถุต่อเนื่อง 3 วินาที")

    def mark_no_object(self):
        if self._background_since is None:
            self._background_since = time.monotonic()
            return
        if time.monotonic() - self._background_since >= 3.0 and not self._display_reset_active:
            self.reset_scanned_object()

    def load_box_standards(self):
        self.standard_boxes = [
            {"name": "2B", "w": 17.0, "l": 25.0, "h": 18.0},
            {"name": "C",  "w": 20.0, "l": 30.0, "h": 11.0},
            {"name": "D",  "w": 22.0, "l": 35.0, "h": 14.0},
            {"name": "E",  "w": 24.0, "l": 40.0, "h": 17.0},
            {"name": "G",  "w": 31.0, "l": 36.0, "h": 26.0},
        ]

    def upload_image_lookup_saved(self, fields, placement_var, cush_entry=None):
        file_path = filedialog.askopenfilename(
            title="เลือกรูปภาพสินค้า ",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not file_path:
            return

        entered_name = fields["name"].get().strip()
        file_key = os.path.splitext(os.path.basename(file_path))[0].strip()
        lookup_key = entered_name if entered_name else file_key

        matched_key = None
        if lookup_key in self.stored_data:
            matched_key = lookup_key
        else:
            for k in self.stored_data.keys():
                if k.lower() == lookup_key.lower():
                    matched_key = k
                    break

        if matched_key:
            data = self.stored_data[matched_key]
            fields["name"].delete(0, tk.END)
            fields["name"].insert(0, matched_key)

            for key in ["width", "length", "height", "weight", "description"]:
                if key in data and data[key] is not None:
                    fields[key].delete(0, tk.END)
                    fields[key].insert(0, str(data[key]))

            p_type = data.get("placement_type", "auto")
            for opt in [
                "auto (อัตโนมัติตามขนาด/น้ำหนัก)",
                "bottom (วางชั้นล่าง)",
                "middle (วางชั้นกลาง)",
                "top (วางชั้นบน)"
            ]:
                if opt.startswith(p_type):
                    placement_var.set(opt)
                    break

            if cush_entry is not None:
                c_thick = float(data.get("cushion_cm", 0.0))
                cush_entry.delete(0, tk.END)
                cush_entry.insert(0, str(c_thick))

            messagebox.showinfo(
                "ดึงค่าที่บันทึกไว้สำเร็จ",
                f"ดึงข้อมูลของ '{matched_key}' จาก data.json เรียบร้อยแล้ว"
            )
        else:
            if not entered_name and file_key:
                fields["name"].insert(0, file_key)
            messagebox.showwarning(
                "ยังไม่พบข้อมูลที่บันทึกไว้",
                f"ไม่พบ '{lookup_key}' ใน data.json\nกรุณากรอกค่าและกด 'บันทึกข้อมูลสินค้า' เพื่อเก็บลง data.json"
            )

    def open_add_item_modal(self):
        modal = tk.Toplevel(self.window)
        modal.title("เพิ่ม / แก้ไขข้อมูลสินค้า อัปรูป และกันกระแทกชิ้นงาน")
        modal.geometry("640x780")
        modal.configure(bg="#252525")
        modal.transient(self.window)
        modal.grab_set()

        guide_box = tk.Label(
            modal,
            text=(
                "เลือกภาพอ้างอิงได้ไม่จำกัดจำนวน รูปจะถูกคัดลอกเก็บในโฟลเดอร์ของโปรแกรม "
                "และใช้ช่วยตรวจจับวัสดุใหม่โดยตรง ควรถ่ายวัตถุให้ชัดและใช้พื้นหลังเรียบ "
                "กรอกค่าขนาด/การจัดวาง แล้วบันทึกได้ทันที"
            ),
            font=("Segoe UI", 9),
            fg="#ffe082",
            bg="#1c2833",
            wraplength=465,
            justify="left",
            padx=10,
            pady=8
        )
        guide_box.pack(fill=tk.X, padx=18, pady=(12, 8))

        fields = {}
        labels_th = [
            ("name", "ชื่อวัสดุ:"),
            ("width", "กว้าง (cm):"),
            ("length", "ยาว (cm):"),
            ("height", "สูง (cm):"),
            ("weight", "น้ำหนักโดยประมาณ (g):"),
            ("cushion_cm", "กันกระแทกชิ้นงาน (cm):"),
            ("description", "คำอธิบายสินค้า / ข้อควรระวัง:")
        ]

        preset = {}
        if self.current_scanned_item:
            preset = {
                "name": self.current_scanned_item.get("name", ""),
                "width": str(self.current_scanned_item.get("width", "")),
                "length": str(self.current_scanned_item.get("length", "")),
                "height": str(self.current_scanned_item.get("height", "")),
                "weight": str(self.current_scanned_item.get("weight", 200)),
                "cushion_cm": str(self.current_scanned_item.get("cushion_cm", 0.0)),
                "placement_type": self.current_scanned_item.get("placement_type", "auto"),
                "description": self.current_scanned_item.get("description", "")
            }

        for key, text in labels_th:
            row = tk.Frame(modal, bg="#252525")
            row.pack(fill=tk.X, padx=18, pady=3)
            tk.Label(row, text=text, font=("Segoe UI", 10, "bold"), fg="white", bg="#252525", width=26, anchor="w").pack(side=tk.LEFT)
            ent = tk.Entry(row, font=("Segoe UI", 10), bg="#ffffff", fg="#000000", insertbackground="#000000")
            ent.pack(side=tk.RIGHT, fill=tk.X, expand=True)
            if key in preset and preset[key] != "":
                ent.insert(0, preset[key])
            elif key == "cushion_cm":
                ent.insert(0, "0.0")
            fields[key] = ent

        row_place = tk.Frame(modal, bg="#252525")
        row_place.pack(fill=tk.X, padx=18, pady=4)
        tk.Label(
            row_place,
            text="รูปแบบการจัดวางในกล่อง:",
            font=("Segoe UI", 10, "bold"),
            fg="#00ff88",
            bg="#252525",
            width=26,
            anchor="w"
        ).pack(side=tk.LEFT)

        placement_var = tk.StringVar(value=preset.get("placement_type", "auto"))
        placement_combo = ttk.Combobox(
            row_place,
            textvariable=placement_var,
            state="readonly",
            values=["auto (อัตโนมัติตามขนาด/น้ำหนัก)", "bottom (วางชั้นล่าง)", "middle (วางชั้นกลาง)", "top (วางชั้นบน)"]
        )
        placement_combo.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        initial_name = preset.get("name", "")
        selected_image_paths = self.get_item_image_paths(
            self.stored_data.get(initial_name, {})
        )
        image_frame = tk.Frame(modal, bg="#252525")
        image_frame.pack(fill=tk.BOTH, expand=True, padx=18, pady=(8, 2))
        tk.Label(
            image_frame,
            text="รูปอ้างอิงสำหรับตรวจจับ (เลือกได้ไม่จำกัดจำนวน):",
            font=("Segoe UI", 10, "bold"),
            fg="#64b5f6",
            bg="#252525"
        ).pack(anchor="w", pady=(0, 4))

        image_list_frame = tk.Frame(image_frame, bg="#252525")
        image_list_frame.pack(fill=tk.BOTH, expand=True)
        image_listbox = tk.Listbox(
            image_list_frame,
            height=6,
            bg="#1b1b1b",
            fg="white",
            selectbackground="#3a7bd5"
        )
        image_scrollbar = ttk.Scrollbar(
            image_list_frame, orient=tk.VERTICAL, command=image_listbox.yview
        )
        image_listbox.configure(yscrollcommand=image_scrollbar.set)
        image_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        image_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def refresh_image_list():
            image_listbox.delete(0, tk.END)
            for image_path in selected_image_paths:
                image_listbox.insert(tk.END, os.path.basename(image_path))
            image_count_label.config(text=f"จำนวนรูป: {len(selected_image_paths)}")

        def add_reference_images():
            paths = filedialog.askopenfilenames(
                parent=modal,
                title="เลือกรูปอ้างอิงได้หลายรูป",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
            )
            for path in paths:
                if path not in selected_image_paths:
                    selected_image_paths.append(path)
            refresh_image_list()

        def remove_reference_images():
            selected = list(image_listbox.curselection())
            for index in reversed(selected):
                selected_image_paths.pop(index)
            refresh_image_list()

        image_controls = tk.Frame(image_frame, bg="#252525")
        image_controls.pack(fill=tk.X, pady=(4, 0))
        tk.Button(
            image_controls, text="เพิ่มรูป", command=add_reference_images,
            bg="#ff9800", fg="black", font=("Segoe UI", 9, "bold")
        ).pack(side=tk.LEFT, padx=(0, 5))
        tk.Button(
            image_controls, text="ลบรูปที่เลือก", command=remove_reference_images,
            bg="#555", fg="white", font=("Segoe UI", 9)
        ).pack(side=tk.LEFT)
        image_count_label = tk.Label(
            image_controls, text="จำนวนรูป: 0",
            font=("Segoe UI", 9), fg="#cccccc", bg="#252525"
        )
        image_count_label.pack(side=tk.RIGHT)
        refresh_image_list()

        tk.Button(
            modal,
            text="อัปรูปเพื่อดึงค่าจากที่บันทึกไว้ (FROM SAVED DATA)",
            command=lambda: self.upload_image_lookup_saved(fields, placement_var, fields["cushion_cm"]),
            bg="#ff9800",
            fg="black",
            font=("Segoe UI", 10, "bold"),
            pady=6
        ).pack(fill=tk.X, padx=18, pady=(10, 4))

        def submit_item():
            try:
                name = fields["name"].get().strip()
                w = float(fields["width"].get())
                l = float(fields["length"].get())
                h = float(fields["height"].get())
                weight = float(fields["weight"].get() or 200)
                c_thick = max(0.0, float(fields["cushion_cm"].get().strip() or 0.0))
                p_val = placement_var.get().split(" ", 1)[0]
                desc = fields["description"].get().strip() or "วางทั่วไปตามขนาด"

                if not name or w <= 0 or l <= 0 or h <= 0:
                    raise ValueError("กรอกชื่อและขนาดให้ถูกต้อง")

                image_paths = selected_image_paths or self.get_item_image_paths(
                    self.stored_data.get(name, {})
                )
                stored_images = self.store_item_images(name, image_paths)
                self.stored_data[name] = {
                    "width": w,
                    "length": l,
                    "height": h,
                    "weight": weight,
                    "cushion_cm": c_thick,
                    "use_cushion": c_thick > 0.0,
                    "placement_type": p_val,
                    "description": desc,
                    "images": stored_images
                }
                self.save_database_to_json()
                self.rebuild_image_references()
                messagebox.showinfo("สำเร็จ", f"บันทึกข้อมูลวัสดุ '{name}' พร้อมรูปอ้างอิง {len(stored_images)} รูปแล้ว")
                modal.destroy()
            except (OSError, ValueError) as err:
                messagebox.showerror("ข้อมูลไม่ถูกต้อง", str(err))

        tk.Button(
            modal,
            text="บันทึกข้อมูลสินค้า",
            command=submit_item,
            bg="#00c853",
            fg="black",
            font=("Segoe UI", 11, "bold"),
            pady=8
        ).pack(pady=14, padx=18, fill=tk.X)

    def refresh_saved_tree(self):
        for row in self.tree.get_children():
            self.tree.delete(row)
        for idx, item in enumerate(self.saved_items_list, start=1):
            size_str = f"{item['width']:.1f}x{item['length']:.1f}x{item['height']:.1f}"
            place_str = item.get("description", "-")
            cush_str = f"{max(0.0, float(item.get('cushion_cm', 0.0))):.1f}"
            self.tree.insert("", "end", values=(idx, item['name'].upper(), size_str, place_str, cush_str))

    def on_tree_select(self, event):
        selected = self.tree.selection()
        if not selected:
            return
        idx_str = self.tree.item(selected[0], "values")[0]
        idx = int(idx_str) - 1
        if 0 <= idx < len(self.saved_items_list):
            item = self.saved_items_list[idx]
            thick = max(0.0, float(item.get("cushion_cm", 0.0)))
            self.item_desc_label.config(
                text=(
                    f"คำอธิบาย [{item['name'].upper()}]: {item.get('description', '-')} | "
                    f"กันกระแทก: {thick:.1f} cm | การวาง: {item.get('placement_type', 'auto')}"
                )
            )

    def on_tree_click(self, event):
        region = self.tree.identify("region", event.x, event.y)
        col = self.tree.identify_column(event.x)
        row_id = self.tree.identify_row(event.y)
        if region == "cell" and col == "#5" and row_id:
            self.window.after(10, lambda r=row_id: self.start_inline_cushion_edit(r))

    def on_tree_double_click(self, event):
        row_id = self.tree.identify_row(event.y)
        if row_id:
            self.start_inline_cushion_edit(row_id)

    def start_inline_cushion_edit(self, row_id):
        if self._inline_editor is not None:
            try:
                self._inline_editor.destroy()
            except Exception:
                pass
            self._inline_editor = None

        vals = self.tree.item(row_id, "values")
        if not vals:
            return
        idx = int(vals[0]) - 1
        if not (0 <= idx < len(self.saved_items_list)):
            return

        bbox = self.tree.bbox(row_id, column="#5")
        if not bbox:
            return
        x, y, w, h = bbox

        item = self.saved_items_list[idx]
        curr_val = max(0.0, float(item.get("cushion_cm", 0.0)))

        entry = tk.Entry(
            self.tree,
            font=("Segoe UI", 10, "bold"),
            bg="#ffffff",
            fg="#000000",
            insertbackground="#000000",
            justify="center",
            relief="solid",
            bd=1
        )
        entry.place(x=x, y=y, width=w, height=h)
        entry.insert(0, f"{curr_val:.1f}")
        entry.select_range(0, tk.END)
        entry.focus_set()
        self._inline_editor = entry

        def commit(event=None):
            if self._inline_editor is None:
                return
            raw = entry.get().strip()
            try:
                new_val = max(0.0, float(raw or 0.0))
                item["cushion_cm"] = new_val
                item["use_cushion"] = new_val > 0.0
            except ValueError:
                pass
            editor = self._inline_editor
            self._inline_editor = None
            try:
                editor.destroy()
            except Exception:
                pass
            self.refresh_saved_tree()
            self.predict_box()

        def cancel(event=None):
            editor = self._inline_editor
            self._inline_editor = None
            if editor is not None:
                try:
                    editor.destroy()
                except Exception:
                    pass

        entry.bind("<Return>", commit)
        entry.bind("<FocusOut>", commit)
        entry.bind("<Escape>", cancel)

    def delete_selected_saved_item(self):
        if self._inline_editor is not None:
            try:
                self._inline_editor.destroy()
            except Exception:
                pass
            self._inline_editor = None

        selected = self.tree.selection()
        if not selected:
            messagebox.showwarning("ยังไม่ได้เลือกชิ้นงาน", "กรุณาคลิกเลือกชิ้นงานใน SAVED ITEMS LIST ที่ต้องการลบ")
            return

        idx_str = self.tree.item(selected[0], "values")[0]
        idx = int(idx_str) - 1
        if 0 <= idx < len(self.saved_items_list):
            removed = self.saved_items_list.pop(idx)
            self.refresh_saved_tree()
            if self.saved_items_list:
                self.predict_box()
            else:
                self.last_predicted_box = None
                self.res_box.config(text="BEST FIT BOX: -", fg="white")
                self.res_space.config(text="EMPTY SPACE: 0.00 %")
            self.item_desc_label.config(text=f"ลบชิ้นงาน [{removed['name'].upper()}] ออกจากรายการแล้ว")

    def get_save_item_class_options(self):
        valid_items = {}
        for item_name, item_data in self.stored_data.items():
            try:
                has_dimensions = all(
                    float(item_data.get(dimension, 0.0)) > 0
                    for dimension in ("width", "length", "height")
                )
            except (TypeError, ValueError):
                has_dimensions = False
            if has_dimensions and self.normalize_label(item_name) != "background":
                valid_items[self.normalize_label(item_name)] = item_name

        options = []
        for class_name in self.class_names:
            normalized = self.normalize_label(class_name)
            if normalized in valid_items and normalized not in {
                self.normalize_label(option) for option in options
            }:
                options.append(class_name)

        for normalized, item_name in valid_items.items():
            if normalized not in {self.normalize_label(option) for option in options}:
                options.append(item_name)
        return options

    def filter_save_item_classes(self, event=None):
        if event and event.keysym in ("Up", "Down", "Return", "Escape", "Tab"):
            return
        query = self.normalize_label(self.save_class_var.get())
        options = self.get_save_item_class_options()
        matches = [
            option for option in options
            if not query or query in self.normalize_label(option)
        ]
        self.save_class_combo.configure(values=matches)

    def get_item_from_save_class_search(self):
        query = self.save_class_var.get().strip()
        normalized_query = self.normalize_label(query)
        options = self.get_save_item_class_options()
        exact_matches = [
            option for option in options
            if self.normalize_label(option) == normalized_query
        ]
        matches = exact_matches or [
            option for option in options
            if normalized_query and normalized_query in self.normalize_label(option)
        ]

        if not query or not matches:
            messagebox.showwarning(
                "ไม่พบคลาส",
                f"ไม่พบคลาส '{query}' ในข้อมูลสินค้า กรุณาตรวจชื่อคลาสหรือเพิ่มข้อมูลสินค้าก่อน"
            )
            return None
        if len(matches) > 1:
            messagebox.showwarning(
                "พบหลายคลาส",
                "พบหลายชื่อที่ตรงกับคำค้น กรุณาพิมพ์ชื่อคลาสให้ครบ:\n"
                + ", ".join(matches)
            )
            return None

        class_name = matches[0]
        normalized_class = self.normalize_label(class_name)
        data_key = next(
            (
                key for key in self.stored_data
                if self.normalize_label(key) == normalized_class
            ),
            None
        )
        if data_key is None:
            messagebox.showwarning("ไม่พบข้อมูล", f"ไม่พบข้อมูลสำหรับคลาส '{class_name}'")
            return None

        data = self.stored_data[data_key]
        item = {
            "name": class_name,
            "width": float(data["width"]),
            "length": float(data["length"]),
            "height": float(data["height"]),
            "weight": float(data.get("weight", 200.0)),
            "placement_type": data.get("placement_type", "auto"),
            "description": data.get("description", "สินค้าทั่วไป"),
            "cushion_cm": max(0.0, float(data.get("cushion_cm", 0.0))),
        }
        item["use_cushion"] = item["cushion_cm"] > 0.0
        return item

    def save_item(self):
        if self.save_class_var.get().strip():
            item = self.get_item_from_save_class_search()
            if item is None:
                return
        elif self.current_scanned_item:
            item = self.current_scanned_item.copy()
        else:
            messagebox.showwarning(
                "ยังไม่มีสินค้า",
                "ตรวจจับสินค้า หรือพิมพ์ค้นหาคลาสที่บันทึกไว้ก่อนกด SAVE ITEM"
            )
            return

        item.setdefault("weight", 200.0)
        item.setdefault("placement_type", "auto")
        item.setdefault("description", "สินค้าทั่วไป")
        item.setdefault("cushion_cm", 0.0)
        item["use_cushion"] = float(item.get("cushion_cm", 0.0)) > 0.0
        self.saved_items_list.append(item)

        index = len(self.saved_items_list)
        size_str = f"{item['width']:.1f}x{item['length']:.1f}x{item['height']:.1f}"
        place_str = item.get("description", "-")
        cush_str = f"{max(0.0, float(item.get('cushion_cm', 0.0))):.1f}"
        row_id = self.tree.insert("", "end", values=(index, item['name'].upper(), size_str, place_str, cush_str))
        self.tree.selection_set(row_id)
        self.tree.see(row_id)
        self.item_desc_label.config(
            text=(
                f"คำอธิบาย [{item['name'].upper()}]: {place_str} | "
                f"กันกระแทก: {cush_str} cm | การวาง: {item.get('placement_type', 'auto')}"
            )
        )

    def reset_all(self):
        if self._inline_editor is not None:
            try:
                self._inline_editor.destroy()
            except Exception:
                pass
            self._inline_editor = None
        self.saved_items_list = []
        self.current_scanned_item = None
        self.last_predicted_box = None
        for i in self.tree.get_children():
            self.tree.delete(i)
        for lbl in self.display_labels.values():
            lbl.config(text="0.00")
        self.item_desc_label.config(text="คำอธิบายสินค้า: ยังไม่มีข้อมูลสินค้า (คลิกช่อง Cushion (cm) เพื่อกรอกตัวเลขกันกระแทก)")
        self.res_box.config(text="BEST FIT BOX: -", fg="white")
        self.res_space.config(text="EMPTY SPACE: 0.00 %")

    def get_valid_orientations(self, item, randomize=False, prefer_flat=True):
        w, l, h, _, _ = self.get_item_effective_dims(item)
        all_orientations = list({
            (w, l, h), (l, w, h),
            (w, h, l), (h, w, l),
            (l, h, w), (h, l, w)
        })

        if item.get("upright_only", False):
            orientations = [(w, l, h), (l, w, h)]
        else:
            orientations = all_orientations

        if randomize:
            random.shuffle(orientations)
            if prefer_flat:
                orientations.sort(key=lambda d: d[2] + random.uniform(-2.0, 2.0))
        else:
            orientations.sort(key=lambda dims: (dims[2], dims[0] * dims[1]))
        return orientations

    def pack_items_into_box(self, box, randomize=False):
        start_x, start_y, start_z, uw, ul, uh = self.get_usable_box_bounds(box)
        items = [dict(x) for x in self.saved_items_list]

        zone_rank = {"bottom": 0, "middle": 1, "top": 2, "auto": 1}
        if not randomize:
            items.sort(key=lambda x: (
                zone_rank.get(x.get("placement_type", "auto"), 1),
                -(self.get_item_effective_dims(x)[0] * self.get_item_effective_dims(x)[1] * self.get_item_effective_dims(x)[2]),
                -float(x.get("weight", 200))
            ))
        else:
            random.shuffle(items)
            items.sort(key=lambda x: zone_rank.get(x.get("placement_type", "auto"), 1) + random.uniform(-0.3, 0.3))

        placed = []
        overflow_count = 0
        all_fit = True

        for item in items:
            eff_w, eff_l, eff_h, _, c_thick = self.get_item_effective_dims(item)
            orientations = self.get_valid_orientations(item, randomize=randomize, prefer_flat=True)
            item_type = item.get("placement_type", "auto")
            support_rank = {
                "bottom": {"bottom": 0},
                "middle": {"bottom": 0, "middle": 1},
                "top": {"middle": 0, "bottom": 1, "top": 2},
                "auto": {"bottom": 0, "middle": 1, "auto": 2, "top": 3}
            }.get(item_type, {"bottom": 0, "middle": 1, "auto": 2, "top": 3})

            candidates = []
            for ow, ol, oh in orientations:
                x_positions = {0.0, max(0.0, uw - ow)}
                y_positions = {0.0, max(0.0, ul - ol)}
                z_positions = {0.0}
                for support in placed:
                    if not support["fits"]:
                        continue
                    support_x = support["x"] - start_x
                    support_y = support["y"] - start_y
                    x_positions.update((
                        support_x,
                        support_x + support["w"],
                        support_x + support["w"] - ow
                    ))
                    y_positions.update((
                        support_y,
                        support_y + support["l"],
                        support_y + support["l"] - ol
                    ))
                    z_positions.add(support["z"] + support["h"] - start_z)

                for px in x_positions:
                    for py in y_positions:
                        for pz in z_positions:
                            if (
                                px < -1e-6 or py < -1e-6
                                or px + ow > uw + 1e-6
                                or py + ol > ul + 1e-6
                                or pz + oh > uh + 1e-6
                            ):
                                continue

                            overlapping = any(
                                px < other["x"] - start_x + other["w"] - 1e-6
                                and px + ow > other["x"] - start_x + 1e-6
                                and py < other["y"] - start_y + other["l"] - 1e-6
                                and py + ol > other["y"] - start_y + 1e-6
                                and pz < other["z"] - start_z + other["h"] - 1e-6
                                and pz + oh > other["z"] - start_z + 1e-6
                                for other in placed if other["fits"]
                            )
                            if overlapping:
                                continue

                            if pz <= 1e-6:
                                placement_rank = 0 if item_type == "bottom" else 10
                            else:
                                supporters = [
                                    support for support in placed
                                    if support["fits"]
                                    and abs(support["z"] + support["h"] - start_z - pz) <= 1e-6
                                    and px >= support["x"] - start_x - 1e-6
                                    and py >= support["y"] - start_y - 1e-6
                                    and px + ow <= support["x"] - start_x + support["w"] + 1e-6
                                    and py + ol <= support["y"] - start_y + support["l"] + 1e-6
                                ]
                                if not supporters:
                                    continue
                                placement_rank = min(
                                    support.get("support_rank", 99)
                                    for support in supporters
                                )
                                if placement_rank not in support_rank.values():
                                    continue

                            candidates.append((placement_rank, pz, py, px, ow, ol, oh))

            if randomize:
                random.shuffle(candidates)
            candidates.sort(key=lambda candidate: (
                candidate[0], candidate[1], candidate[2], candidate[3]
            ))

            if candidates:
                placement_rank, pz, py, px, ow, ol, oh = candidates[0]
                max_dim = max(eff_w, eff_l, eff_h)
                is_horizontal = (oh < max_dim - 1e-6)

                placed.append({
                    "name": item["name"],
                    "support_rank": zone_rank.get(item_type, 1),
                    "x": start_x + px,
                    "y": start_y + py,
                    "z": start_z + pz,
                    "w": ow,
                    "l": ol,
                    "h": oh,
                    "fits": True,
                    "orientation_label": "แนวนอน" if is_horizontal else "แนวตั้ง",
                    "cushion_label": f"กันกระแทก {c_thick:.1f} cm",
                    "placement_type": item_type,
                    "description": item.get("description", "-")
                })
            else:
                all_fit = False
                ow, ol, oh = orientations[0]
                placed.append({
                    "name": item["name"],
                    "x": start_x + uw + 1.0 + overflow_count * (ow + 1.0),
                    "y": start_y,
                    "z": start_z,
                    "w": ow,
                    "l": ol,
                    "h": oh,
                    "fits": False,
                    "orientation_label": "ล้นกล่อง",
                    "cushion_label": f"กันกระแทก {c_thick:.1f} cm",
                    "placement_type": item_type,
                    "description": item.get("description", "-")
                })
                overflow_count += 1

        return all_fit, placed

    def get_box_cushion_summary_text(self):
        self.read_box_cushion_values()
        if self.box_cushion_enabled:
            return f"กันกระแทกกล่อง {self.box_cushion_cm:.1f}cm"
        return "ไม่ใช้กันกระแทกกล่อง (เผื่อขอบ ~2%)"

    def predict_box(self):
        if not self.saved_items_list:
            self.res_box.config(text="BEST FIT BOX: NO ITEMS SAVED", fg="#ff6666")
            self.res_space.config(text="EMPTY SPACE: 0.00 %")
            return

        raw_vol = sum(
            self.get_item_effective_dims(i)[0] *
            self.get_item_effective_dims(i)[1] *
            self.get_item_effective_dims(i)[2]
            for i in self.saved_items_list
        )
        best_box = None

        for box in sorted(self.standard_boxes, key=lambda b: b['w'] * b['l'] * b['h']):
            fits, _ = self.pack_items_into_box(box, randomize=False)
            if fits:
                best_box = box
                break

        self.last_predicted_box = best_box
        cush_info = self.get_box_cushion_summary_text()
        if best_box:
            v_box = best_box['w'] * best_box['l'] * best_box['h']
            space = ((v_box - raw_vol) / v_box) * 100
            self.res_box.config(
                text=f"BEST FIT BOX: {best_box['name']} ({best_box['w']}x{best_box['l']}x{best_box['h']} cm) | {cush_info}",
                fg="#00ff88"
            )
            self.res_space.config(text=f"EMPTY SPACE: {max(0.0, space):.2f} %")
        else:
            self.res_box.config(text="BEST FIT BOX: NO STANDARD BOX FITS", fg="#ff4444")
            self.res_space.config(text="EMPTY SPACE: -")

    def draw_3d_box_on_canvas(self, canvas, box_dims, placed_items, yaw_deg=35.0, pitch_deg=25.0, zoom=1.0, highlight_step=None):
        canvas.delete("all")
        cw = max(520, canvas.winfo_width())
        ch = max(420, canvas.winfo_height())

        bw, bl, bh = float(box_dims["w"]), float(box_dims["l"]), float(box_dims["h"])
        cx_box, cy_box, cz_box = bw / 2.0, bl / 2.0, bh / 2.0

        max_span = max(bw, bl, bh)
        base_scale = min(cw, ch) * 0.52 / max(1.0, max_span) * zoom

        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        cos_p, sin_p = math.cos(pitch), math.sin(pitch)

        def project(x, y, z):
            dx = x - cx_box
            dy = y - cy_box
            dz = z - cz_box

            rx = dx * cos_y - dy * sin_y
            ry = dx * sin_y + dy * cos_y
            rz = dz

            px = rx
            py = ry * sin_p - rz * cos_p
            depth = ry * cos_p + rz * sin_p

            sx = cw * 0.5 + px * base_scale
            sy = ch * 0.52 + py * base_scale
            return sx, sy, depth

        def draw_wire_box(x, y, z, w, l, h, color, dash=None, width=1.8, fill_base=""):
            pts = [
                project(x, y, z),
                project(x + w, y, z),
                project(x + w, y + l, z),
                project(x, y + l, z),
                project(x, y, z + h),
                project(x + w, y, z + h),
                project(x + w, y + l, z + h),
                project(x, y + l, z + h),
            ]
            p2d = [(p[0], p[1]) for p in pts]
            if fill_base:
                canvas.create_polygon([p2d[0], p2d[1], p2d[2], p2d[3]], fill=fill_base, outline="")

            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7)
            ]
            for i, j in edges:
                canvas.create_line(p2d[i], p2d[j], fill=color, dash=dash, width=width)

        def draw_cuboid(x, y, z, w, l, h, colors, outline="#181818", outline_w=1.3):
            v = [
                project(x, y, z),
                project(x + w, y, z),
                project(x + w, y + l, z),
                project(x, y + l, z),
                project(x, y, z + h),
                project(x + w, y, z + h),
                project(x + w, y + l, z + h),
                project(x, y + l, z + h),
            ]
            faces = [
                ([0, 1, 2, 3], colors[2]),
                ([4, 5, 6, 7], colors[0]),
                ([0, 1, 5, 4], colors[1]),
                ([2, 3, 7, 6], colors[1]),
                ([1, 2, 6, 5], colors[2]),
                ([3, 0, 4, 7], colors[2]),
            ]
            faces_sorted = sorted(faces, key=lambda f: sum(v[idx][2] for idx in f[0]) / 4.0)
            for idxs, col in faces_sorted[3:]:
                poly = [(v[idx][0], v[idx][1]) for idx in idxs]
                canvas.create_polygon(poly, fill=col, outline=outline, width=outline_w)

        draw_wire_box(0, 0, 0, bw, bl, bh, color="#64b5f6", width=2.0, fill_base="#16202a")

        pw_x, pw_y, _ = project(bw * 0.5, -1.8, 0)
        pl_x, pl_y, _ = project(-1.8, bl * 0.5, 0)
        canvas.create_text(pw_x, pw_y, text=f"W: {bw:.1f} cm", fill="#90caf9", font=("Segoe UI", 9, "bold"))
        canvas.create_text(pl_x, pl_y, text=f"L: {bl:.1f} cm", fill="#90caf9", font=("Segoe UI", 9, "bold"))

        palette = [
            ("#81c784", "#4caf50", "#388e3c"),
            ("#ffb74d", "#ff9800", "#f57c00"),
            ("#64b5f6", "#2196f3", "#1976d2"),
            ("#ba68c8", "#9c27b0", "#7b1fa2"),
            ("#4dd0e1", "#00bcd4", "#0097a7"),
            ("#fff176", "#fbc02d", "#f57f17"),
        ]

        items_with_depth = []
        for original_idx, p in enumerate(placed_items):
            _, _, center_depth = project(p["x"] + p["w"] * 0.5, p["y"] + p["l"] * 0.5, p["z"] + p["h"] * 0.5)
            items_with_depth.append((center_depth, original_idx, p))

        items_with_depth.sort(key=lambda t: t[0])

        for _, orig_idx, p in items_with_depth:
            is_current = (highlight_step is not None and orig_idx == highlight_step)
            if not p["fits"]:
                cols = ("#ef9a9a", "#e53935", "#b71c1c")
            elif is_current:
                cols = ("#00ff88", "#00c853", "#009624")
            else:
                cols = palette[orig_idx % len(palette)]

            outline_col = "#ffffff" if is_current else "#1b1b1b"
            outline_w = 2.5 if is_current else 1.2
            draw_cuboid(p["x"], p["y"], p["z"], p["w"], p["l"], p["h"], cols, outline=outline_col, outline_w=outline_w)

            cx, cy, _ = project(p["x"] + p["w"] * 0.5, p["y"] + p["l"] * 0.5, p["z"] + p["h"] * 0.5)
            canvas.create_text(cx, cy, text=f"#{orig_idx + 1}", fill="#ffffff", font=("Segoe UI", 10, "bold"))

        canvas.create_text(
            15, 15, anchor="nw",
            text=(
                f"กล่องจริง: {bw:.1f}×{bl:.1f}×{bh:.1f} cm | "
                f"มุมมอง: หมุน {int(yaw_deg)%360}° | ก้ม {int(pitch_deg)}° | ซูม {zoom:.1f}x\n"
                f"(คลิกซ้ายลากเพื่อหมุน / หมุนลูกกลิ้งเมาส์เพื่อซูม)"
            ),
            fill="#aaaaaa", font=("Segoe UI", 9)
        )

    def open_placement_guide(self):
        if not self.saved_items_list:
            messagebox.showwarning("ยังไม่มีรายการ", "กรุณาบันทึกสินค้าอย่างน้อย 1 ชิ้นก่อนดูตำแหน่งการจัดวาง")
            return

        if not self.last_predicted_box:
            self.predict_box()

        box_dims = self.last_predicted_box or {"name": "G (MAX)", "w": 31.0, "l": 36.0, "h": 26.0}

        win = tk.Toplevel(self.window)
        win.title("3D Placement Viewer - หมุนมุมมอง & ดูลำดับการวางทีละชิ้น")
        win.geometry("1120x690")
        win.configure(bg="#1e1e1e")

        state = {
            "placed": [],
            "step": 0,
            "yaw": 35.0,
            "pitch": 28.0,
            "zoom": 1.0,
            "drag_x": 0,
            "drag_y": 0,
            "playing": False
        }

        top_bar = tk.Frame(win, bg="#1e1e1e")
        top_bar.pack(fill=tk.X, padx=20, pady=(12, 6))

        sx, sy, sz, uw, ul, uh = self.get_usable_box_bounds(box_dims)
        cush_info = self.get_box_cushion_summary_text()
        tk.Label(
            top_bar,
            text=f"กล่อง: {box_dims['name']} ({box_dims['w']}x{box_dims['l']}x{box_dims['h']} cm) | พื้นที่วางจริง: {uw:.1f}x{ul:.1f}x{uh:.1f} cm ({cush_info})",
            font=("Segoe UI", 10, "bold"),
            fg="#00ff88",
            bg="#1e1e1e"
        ).pack(side=tk.LEFT)

        view_bar = tk.Frame(win, bg="#252525", pady=6, padx=12)
        view_bar.pack(fill=tk.X, padx=20, pady=(0, 8))

        tk.Label(view_bar, text="มุมมองด่วน:", font=("Segoe UI", 9, "bold"), fg="#ffcc00", bg="#252525").pack(side=tk.LEFT, padx=(0, 8))

        def set_camera(yaw, pitch):
            state["yaw"] = yaw
            state["pitch"] = pitch
            refresh_canvas_and_text()

        presets = [
            ("มุมเฉียงมาตรฐาน", 35, 28),
            ("มองจากด้านบน (Top)", 0, 88),
            ("ด้านหน้า (Front)", 0, 5),
            ("ด้านข้าง (Side)", 90, 5),
            ("มุมเฉียงด้านหลัง", 215, 28),
        ]
        for label_btn, y_val, p_val in presets:
            tk.Button(
                view_bar, text=label_btn,
                command=lambda y=y_val, p=p_val: set_camera(y, p),
                bg="#383838", fg="white", font=("Segoe UI", 9), padx=8, pady=2
            ).pack(side=tk.LEFT, padx=3)

        body = tk.Frame(win, bg="#1e1e1e")
        body.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 8))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        c3d = tk.Canvas(body, bg="#121212", highlightthickness=2, highlightbackground="#333", cursor="fleur")
        c3d.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        side = tk.Frame(body, bg="#282828")
        side.grid(row=0, column=1, sticky="nsew")

        step_header = tk.Label(side, text="ลำดับการวาง: ชิ้นที่ 1", font=("Segoe UI", 11, "bold"), fg="#ffcc00", bg="#282828")
        step_header.pack(pady=8)

        summary_frame = tk.Frame(side, bg="#282828")
        summary_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        summary_txt = tk.Text(
            summary_frame, bg="#1b1b1b", fg="white",
            font=("Segoe UI", 9), wrap=tk.WORD
        )
        summary_scrollbar = ttk.Scrollbar(
            summary_frame, orient=tk.VERTICAL, command=summary_txt.yview
        )
        summary_txt.configure(yscrollcommand=summary_scrollbar.set)
        summary_txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        summary_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        ctrl_bar = tk.Frame(win, bg="#252525", pady=10, padx=15)
        ctrl_bar.pack(fill=tk.X, padx=20, pady=(0, 15))

        step_scale = tk.Scale(
            ctrl_bar, from_=1, to=max(1, len(self.saved_items_list)),
            orient=tk.HORIZONTAL, bg="#252525", fg="white", highlightthickness=0,
            troughcolor="#444", activebackground="#00ff88", length=260
        )

        def refresh_canvas_and_text():
            total = len(state["placed"])
            if total == 0:
                return
            curr_step = max(1, min(state["step"], total))
            state["step"] = curr_step
            step_scale.set(curr_step)

            visible_items = state["placed"][:curr_step]
            step_header.config(text=f"สเต็ปการวาง: ชิ้นที่ {curr_step} / {total}")

            win.update_idletasks()
            self.draw_3d_box_on_canvas(
                c3d, box_dims, visible_items,
                yaw_deg=state["yaw"], pitch_deg=state["pitch"], zoom=state["zoom"],
                highlight_step=curr_step - 1
            )

            summary_txt.delete("1.0", tk.END)
            curr_item = visible_items[-1]
            summary_txt.insert(
                tk.END,
                f"▶ กำลังวางชิ้นที่ {curr_step}: {curr_item['name'].upper()} ({curr_item['orientation_label']} | {curr_item['cushion_label']})\n"
                f"   พิกัด (X,Y,Z): ({curr_item['x']:.1f}, {curr_item['y']:.1f}, {curr_item['z']:.1f}) cm\n"
                f"   ขนาดจริงที่วาง: {curr_item['w']:.1f} x {curr_item['l']:.1f} x {curr_item['h']:.1f} cm\n"
                + "=" * 44 + "\n\n"
            )
            for idx, p in enumerate(visible_items, start=1):
                mark = "★ " if idx == curr_step else "   "
                status = "OK" if p["fits"] else "ล้นกล่อง!"
                summary_txt.insert(
                    tk.END,
                    f"{mark}{idx}. {p['name'].upper()} [{p['orientation_label']} | {p['cushion_label']}] -> {status}\n"
                    f"      พิกัด: ({p['x']:.1f}, {p['y']:.1f}, {p['z']:.1f}) | ขนาดจริง: {p['w']:.1f}x{p['l']:.1f}x{p['h']:.1f}\n\n"
                )
            summary_txt.see(tk.END)

        def on_scale_move(val):
            state["step"] = int(val)
            refresh_canvas_and_text()

        step_scale.config(command=on_scale_move)

        def prev_step():
            state["playing"] = False
            if state["step"] > 1:
                state["step"] -= 1
                refresh_canvas_and_text()

        def next_step():
            if state["step"] < len(state["placed"]):
                state["step"] += 1
                refresh_canvas_and_text()
            else:
                state["playing"] = False

        def auto_play():
            if state["step"] >= len(state["placed"]):
                state["step"] = 1
            state["playing"] = True

            def tick():
                if not state["playing"] or not win.winfo_exists():
                    return
                refresh_canvas_and_text()
                if state["step"] < len(state["placed"]):
                    state["step"] += 1
                    win.after(800, tick)
                else:
                    state["playing"] = False

            tick()

        def show_all_steps():
            state["playing"] = False
            state["step"] = len(state["placed"])
            refresh_canvas_and_text()

        tk.Button(ctrl_bar, text="⏮ ย้อนกลับ", command=prev_step, bg="#444", fg="white", font=("Segoe UI", 10, "bold"), padx=10).pack(side=tk.LEFT, padx=4)
        tk.Button(ctrl_bar, text="⏭ ถัดไป", command=next_step, bg="#00c853", fg="black", font=("Segoe UI", 10, "bold"), padx=12).pack(side=tk.LEFT, padx=4)
        tk.Button(ctrl_bar, text="▶ เล่นทีละชิ้น", command=auto_play, bg="#2196f3", fg="white", font=("Segoe UI", 10, "bold"), padx=10).pack(side=tk.LEFT, padx=4)
        tk.Button(ctrl_bar, text="แสดงทั้งหมด", command=show_all_steps, bg="#607d8b", fg="white", font=("Segoe UI", 10, "bold"), padx=10).pack(side=tk.LEFT, padx=4)
        step_scale.pack(side=tk.RIGHT, padx=10)

        def on_mouse_down(event):
            state["drag_x"] = event.x
            state["drag_y"] = event.y

        def on_mouse_drag(event):
            dx = event.x - state["drag_x"]
            dy = event.y - state["drag_y"]
            state["drag_x"] = event.x
            state["drag_y"] = event.y
            state["yaw"] = (state["yaw"] + dx * 0.6) % 360
            state["pitch"] = max(-85.0, min(89.0, state["pitch"] + dy * 0.6))
            refresh_canvas_and_text()

        def on_mouse_wheel(event):
            factor = 1.1 if event.delta > 0 else 0.9
            state["zoom"] = max(0.4, min(2.5, state["zoom"] * factor))
            refresh_canvas_and_text()

        c3d.bind("<ButtonPress-1>", on_mouse_down)
        c3d.bind("<B1-Motion>", on_mouse_drag)
        c3d.bind("<MouseWheel>", on_mouse_wheel)

        def generate_layout(randomize=False):
            state["playing"] = False
            best_candidate = []
            for _ in range(25 if randomize else 1):
                fits, candidate = self.pack_items_into_box(box_dims, randomize=randomize)
                best_candidate = candidate
                if fits:
                    break
            state["placed"] = best_candidate
            step_scale.config(to=max(1, len(best_candidate)))
            state["step"] = len(best_candidate)
            refresh_canvas_and_text()

        tk.Button(
            top_bar,
            text="สุ่มจัดวางใหม่",
            command=lambda: generate_layout(randomize=True),
            bg="#ff9800",
            fg="black",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4
        ).pack(side=tk.RIGHT)

        generate_layout(randomize=False)

    def draw_object_box(self, frame, label, confidence):
        fh, fw, _ = frame.shape
        roi_x1, roi_y1 = int(fw * 0.20), int(fh * 0.15)
        roi_x2, roi_y2 = int(fw * 0.80), int(fh * 0.85)

        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        roi_area = roi.shape[0] * roi.shape[1]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        edged = cv2.Canny(blur, 35, 145)

        kernel = np.ones((5, 5), np.uint8)
        closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = [
            c for c in contours
            if 600 < cv2.contourArea(c) < roi_area * 0.85
        ]

        if valid_contours:
            c = max(valid_contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            gx, gy = roi_x1 + x, roi_y1 + y
            cv2.rectangle(frame, (gx, gy), (gx + w, gy + h), (0, 255, 0), 3)
            cv2.putText(
                frame,
                f"{label.upper()} {confidence * 100:.1f}%",
                (gx, max(gy - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    def update(self):
        ret, frame = self.video.read()
        if ret:
            display_frame = frame.copy()
            label = None
            confidence = 0.0
            try:
                if self.model is not None and self.class_names:
                    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img_pil = ImageOps.fit(Image.fromarray(img_rgb), (224, 224), Image.Resampling.LANCZOS)
                    img_arr = (np.asarray(img_pil).astype(np.float32) / 127.5) - 1

                    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
                    data[0] = img_arr
                    pred = self.model.predict(data, verbose=0)
                    probabilities = np.asarray(pred[0], dtype=np.float32)
                    ranked_indices = np.argsort(probabilities)
                    idx = int(ranked_indices[-1])
                    label = self.class_names[idx]
                    confidence = float(probabilities[idx])
                    if len(ranked_indices) > 1:
                        second_idx = int(ranked_indices[-2])
                        self._model_prediction_margin = confidence - float(probabilities[second_idx])
                    else:
                        self._model_prediction_margin = confidence
            except Exception as e:
                print(f"Predict error: {e}")
                label = None
                self._model_prediction_margin = 0.0

            now = time.monotonic()
            if now - self._last_reference_check >= 0.25:
                self._reference_match = self.match_reference_image(frame)
                self._last_reference_check = now

            model_item = None
            model_prediction_accepted = (
                label is not None
                and label.lower() != "background"
                and confidence >= 0.85
                and self._model_prediction_margin >= 0.20
            )
            if model_prediction_accepted:
                model_item = next(
                    (
                        data for stored_name, data in self.stored_data.items()
                        if self.normalize_label(stored_name) == self.normalize_label(label)
                    ),
                    None
                )

            using_reference_match = model_item is None
            if using_reference_match and self._reference_match is not None:
                label, confidence = self._reference_match

            info = self.stored_data.get(label) if label else None
            if info is None and label and not using_reference_match:
                info = model_item
            confidence_threshold = 0.5 if using_reference_match else 0.80
            if (
                info is not None
                and label.lower() != "background"
                and confidence >= confidence_threshold
            ):
                self._background_since = None
                self._display_reset_active = False
                w = float(info.get("width", 0.0))
                l = float(info.get("length", 0.0))
                h = float(info.get("height", 0.0))
                c_thick = float(info.get("cushion_cm", 0.0))

                self.current_scanned_item = {
                    "name": label,
                    "width": w,
                    "length": l,
                    "height": h,
                    "weight": float(info.get("weight", 200.0)),
                    "placement_type": info.get("placement_type", "auto"),
                    "description": info.get("description", "สินค้าทั่วไป"),
                    "cushion_cm": c_thick,
                    "use_cushion": c_thick > 0.0
                }

                self.display_labels["WIDTH"].config(text=f"{w:.2f}")
                self.display_labels["LENGTH"].config(text=f"{l:.2f}")
                self.display_labels["HEIGHT"].config(text=f"{h:.2f}")

                if label != self.last_printed_label:
                    self.last_printed_label = label
                    self.item_desc_label.config(
                        text=(
                            f"ตรวจพบ [{label.upper()} ({confidence*100:.1f}%)]: "
                            f"{self.current_scanned_item['description']}"
                        )
                    )

                self.draw_object_box(display_frame, label, confidence)
            else:
                self.mark_no_object()

            cw = max(200, self.canvas.winfo_width())
            ch = max(200, self.canvas.winfo_height())
            rgb_disp = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_disp).resize((cw, ch), Image.Resampling.LANCZOS)
            self._photo_image = ImageTk.PhotoImage(pil_img)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self._photo_image)
        else:
            self.mark_no_object()

        self.window.after(20, self.update)

    def on_closing(self):
        if self.video is not None and self.video.isOpened():
            self.video.release()
        self.window.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AdvancedManualPackagingApp(root, "ระบบต้นแบบวิเคราะห์และจัดการบรรจุภัณฑ์")