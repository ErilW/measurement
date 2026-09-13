import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# Ekstensi teks yang didukung (bisa ditambah sesuai kebutuhan)
VALID_EXTENSIONS = {
    ".txt",
    ".py",
    # ".json",
    ".md",
    # ".csv",
    ".js",
    ".ts",
    ".html",
    ".css",
    ".c",
    ".cpp",
    ".h",
    ".cs",
    ".yaml",
    ".yml",
    ".env",
}


class FolderToClipboardApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Folder Content to Clipboard")
        self.root.geometry("800x600")

        self.selected_folder = ""
        self.file_paths = []

        self._build_ui()

    def _build_ui(self):
        # Frame Kontrol Atas
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(fill=tk.X)

        btn_browse = ttk.Button(
            top_frame, text="Browse Folder", command=self.browse_folder
        )
        btn_browse.pack(side=tk.LEFT, padx=(0, 10))

        self.lbl_path = ttk.Label(
            top_frame, text="Belum ada folder yang dipilih", foreground="gray"
        )
        self.lbl_path.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Paned Window (Kiri: Treeview Struktur Folder, Kanan: Preview Teks Gabungan)
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Treeview Frame
        tree_frame = ttk.Frame(paned)
        paned.add(tree_frame, weight=1)

        tree_scroll_y = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL)
        tree_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        tree_scroll_x = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL)
        tree_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)

        self.tree = ttk.Treeview(
            tree_frame,
            yscrollcommand=tree_scroll_y.set,
            xscrollcommand=tree_scroll_x.set,
        )
        self.tree.pack(fill=tk.BOTH, expand=True)
        self.tree.heading("#0", text="Struktur Folder", anchor=tk.W)

        tree_scroll_y.config(command=self.tree.yview)
        tree_scroll_x.config(command=self.tree.xview)

        # Preview Frame
        preview_frame = ttk.Frame(paned)
        paned.add(preview_frame, weight=2)

        txt_scroll = ttk.Scrollbar(preview_frame, orient=tk.VERTICAL)
        txt_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.txt_preview = tk.Text(
            preview_frame,
            wrap=tk.NONE,
            yscrollcommand=txt_scroll.set,
            font=("Consolas", 10),
        )
        self.txt_preview.pack(fill=tk.BOTH, expand=True)
        txt_scroll.config(command=self.txt_preview.yview)

        # Frame Tombol Bawah
        bottom_frame = ttk.Frame(self.root, padding=10)
        bottom_frame.pack(fill=tk.X)

        self.lbl_status = ttk.Label(bottom_frame, text="Siap.")
        self.lbl_status.pack(side=tk.LEFT)

        btn_copy = ttk.Button(
            bottom_frame,
            text="Salin Semua ke Clipboard",
            command=self.copy_all_to_clipboard,
        )
        btn_copy.pack(side=tk.RIGHT)

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if not folder:
            return

        self.selected_folder = os.path.abspath(folder)
        self.lbl_path.config(text=self.selected_folder, foreground="black")

        self.tree.delete(*self.tree.get_children())
        self.file_paths.clear()

        root_node = self.tree.insert(
            "", tk.END, text=os.path.basename(self.selected_folder), open=True
        )
        self._populate_tree(self.selected_folder, root_node)
        self._generate_preview()

        self.lbl_status.config(
            text=f"Ditemukan {len(self.file_paths)} file teks yang terbaca."
        )

    def _populate_tree(self, current_dir, parent_node):
        try:
            entries = sorted(
                os.listdir(current_dir),
                key=lambda s: (not os.path.isdir(os.path.join(current_dir, s)), s.lower()),
            )
        except PermissionError:
            return

        for entry in entries:
            full_path = os.path.join(current_dir, entry)
            if os.path.isdir(full_path):
                # Lewati folder metadata/virtualenv umum jika perlu
                if entry in {".git", "__pycache__", "venv", ".venv", "node_modules"}:
                    continue
                dir_node = self.tree.insert(
                    parent_node, tk.END, text=entry, open=False
                )
                self._populate_tree(full_path, dir_node)
            else:
                ext = os.path.splitext(entry)[1].lower()
                if ext in VALID_EXTENSIONS:
                    self.file_paths.append(full_path)
                    self.tree.insert(parent_node, tk.END, text=entry)

    def _generate_preview(self):
        self.txt_preview.delete("1.0", tk.END)
        combined_text = self._build_combined_text()
        self.txt_preview.insert(tk.END, combined_text)

    def _build_combined_text(self):
        chunks = []
        for file_path in self.file_paths:
            # Gunakan path relatif terhadap folder utama agar rapi
            rel_path = os.path.relpath(file_path, self.selected_folder)
            separator = f"\n{'=' * 50}\nFILE: {rel_path}\n{'=' * 50}\n"
            chunks.append(separator)

            try:
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    chunks.append(f.read().strip())
            except Exception as e:
                chunks.append(f"[Gagal membaca file: {e}]")

            chunks.append("\n")

        return "".join(chunks).strip()

    def copy_all_to_clipboard(self):
        if not self.file_paths:
            messagebox.showwarning(
                "Peringatan",
                "Tidak ada file teks yang dimuat atau folder belum dipilih.",
            )
            return

        combined_text = self._build_combined_text()
        self.root.clipboard_clear()
        self.root.clipboard_append(combined_text)
        self.root.update()

        messagebox.showinfo(
            "Berhasil",
            f"Konten dari {len(self.file_paths)} file berhasil disalin ke clipboard!",
        )


if __name__ == "__main__":
    app_root = tk.Tk()
    app = FolderToClipboardApp(app_root)
    app_root.mainloop()