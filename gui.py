import queue
import shlex
import shutil
import subprocess
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parent
FILTERS = {
    "Gaussian blur": "blur",
    "Sobel edge detection": "edge",
    "Grayscale": "gray",
    "Sharpen": "sharpen",
}
MODES = {
    "Sequential": "seq",
    "OpenMP": "omp",
    "MPI": "mpi",
    "Hybrid (MPI + OpenMP)": "hybrid",
}
OUTPUT_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ProcessingError(RuntimeError):
    pass


def load_c_output(path):
    with Path(path).open("rb") as image_file:
        magic = image_file.readline().strip()
        dimensions = image_file.readline().split()
        maximum = image_file.readline().strip()
        pixels = image_file.read()

    if magic not in {b"P5", b"P6"} or len(dimensions) != 2 or maximum != b"255":
        raise ProcessingError("The C program wrote an invalid PPM/PGM header.")

    try:
        width, height = (int(value) for value in dimensions)
    except ValueError as error:
        raise ProcessingError("The C program wrote invalid image dimensions.") from error

    mode = "L" if magic == b"P5" else "RGB"
    expected_size = width * height * (1 if mode == "L" else 3)
    if width < 1 or height < 1 or len(pixels) != expected_size:
        raise ProcessingError("The C program wrote an incomplete PPM/PGM image.")

    return Image.frombytes(mode, (width, height), pixels)


def load_rgb_image(path):
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source)
        if "A" in oriented.getbands() or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            rgba.close()
        else:
            rgb = oriented.convert("RGB")
    return rgb


def windows_to_wsl_path(path):
    path_text = Path(path).resolve().as_posix()
    if len(path_text) < 3 or path_text[1:3] != ":/":
        raise ValueError("Choose files on a Windows drive mounted by WSL.")
    return f"/mnt/{path_text[0].lower()}/{path_text[3:]}"


def process_image(input_path, operation, mode, processes, threads):
    input_path = Path(input_path)

    if not input_path.is_file():
        raise ValueError(f"Input image does not exist: {input_path}")

    wsl = shutil.which("wsl.exe")
    if not wsl:
        raise ProcessingError("wsl.exe was not found. Install or enable WSL.")

    with tempfile.TemporaryDirectory(prefix="image_filter_") as temporary_path:
        temporary_dir = Path(temporary_path)
        input_ppm = temporary_dir / "input.ppm"
        output_ppm = temporary_dir / (
            "output.pgm" if operation == "gray" else "output.ppm"
        )

        with load_rgb_image(input_path) as rgb:
            rgb.save(input_ppm, format="PPM")

        command = [
            "./blur",
            operation,
            mode,
            windows_to_wsl_path(input_ppm),
            windows_to_wsl_path(output_ppm),
        ]
        if mode in {"mpi", "hybrid"}:
            command = ["mpirun", "-np", str(processes)] + command

        command_text = (
            f"cd {shlex.quote(windows_to_wsl_path(PROJECT_ROOT))} && make && "
        )
        if mode in {"omp", "hybrid"}:
            command_text += f"OMP_NUM_THREADS={threads} "
        command_text += " ".join(shlex.quote(part) for part in command)

        completed = subprocess.run(
            [wsl, "bash", "-lc", command_text],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        details = "\n".join(
            text.strip()
            for text in (completed.stdout, completed.stderr)
            if text.strip()
        )
        if completed.returncode != 0:
            raise ProcessingError(
                details or f"Image processing failed with exit code {completed.returncode}."
            )
        if not output_ppm.is_file():
            raise ProcessingError("The C program completed without creating an output image.")

        return load_c_output(output_ppm), details


class ImageFilterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Hybrid Image Processing")
        self.root.geometry("980x740")
        self.root.minsize(760, 600)

        self.input_path = tk.StringVar()
        self.filter_name = tk.StringVar(value="Gaussian blur")
        self.mode_name = tk.StringVar(value="Sequential")
        self.process_count = tk.StringVar(value="4")
        self.thread_count = tk.StringVar(value="4")
        self.status = tk.StringVar(value="Choose an image to begin.")
        self.events = queue.Queue()
        self.original_preview_image = None
        self.filtered_preview_image = None
        self.result_image = None
        self.suggested_output_name = "filtered_image.png"

        self._build_layout()
        self._update_mode_controls()
        self.root.after(100, self._poll_events)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_layout(self):
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(2, weight=1)

        ttk.Label(
            container,
            text="Image Processing",
            font=("Segoe UI", 18, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 12))

        controls = ttk.LabelFrame(container, text="Input and processing", padding=12)
        controls.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        controls.columnconfigure(1, weight=1)

        ttk.Label(controls, text="Image file").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(controls, textvariable=self.input_path, state="readonly").grid(
            row=0, column=1, sticky="ew", pady=5
        )
        ttk.Button(controls, text="Browse...", command=self._browse_input).grid(
            row=0, column=2, padx=(8, 0), pady=5
        )

        ttk.Label(controls, text="Filter").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=5)
        filter_box = ttk.Combobox(
            controls,
            textvariable=self.filter_name,
            values=tuple(FILTERS),
            state="readonly",
            width=28,
        )
        filter_box.grid(row=1, column=1, sticky="w", pady=5)

        ttk.Label(controls, text="Processing type").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=5
        )
        mode_box = ttk.Combobox(
            controls,
            textvariable=self.mode_name,
            values=tuple(MODES),
            state="readonly",
            width=28,
        )
        mode_box.grid(row=2, column=1, sticky="w", pady=5)
        mode_box.bind("<<ComboboxSelected>>", self._update_mode_controls)

        parallel_options = ttk.Frame(controls)
        parallel_options.grid(row=3, column=1, sticky="w", pady=5)
        ttk.Label(parallel_options, text="MPI processes").grid(row=0, column=0, padx=(0, 6))
        self.process_spinbox = ttk.Spinbox(
            parallel_options,
            from_=1,
            to=64,
            textvariable=self.process_count,
            width=6,
        )
        self.process_spinbox.grid(row=0, column=1, padx=(0, 18))
        ttk.Label(parallel_options, text="OpenMP threads").grid(row=0, column=2, padx=(0, 6))
        self.thread_spinbox = ttk.Spinbox(
            parallel_options,
            from_=1,
            to=64,
            textvariable=self.thread_count,
            width=6,
        )
        self.thread_spinbox.grid(row=0, column=3)

        self.process_button = ttk.Button(
            controls, text="Process image", command=self._start_processing
        )
        self.process_button.grid(row=4, column=1, sticky="w", pady=(10, 2))
        self.save_button = ttk.Button(
            controls,
            text="Save image...",
            command=self._save_result,
            state="disabled",
        )
        self.save_button.grid(row=4, column=2, sticky="w", padx=(8, 0), pady=(10, 2))
        ttk.Label(controls, textvariable=self.status).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(8, 0)
        )

        result_frame = ttk.LabelFrame(container, text="Image comparison", padding=8)
        result_frame.grid(row=2, column=0, sticky="nsew")
        result_frame.rowconfigure(0, weight=1)
        result_frame.columnconfigure(0, weight=1, uniform="preview")
        result_frame.columnconfigure(1, weight=1, uniform="preview")

        original_frame = ttk.LabelFrame(result_frame, text="Original", padding=6)
        original_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        original_frame.rowconfigure(0, weight=1)
        original_frame.columnconfigure(0, weight=1)
        self.original_preview = ttk.Label(
            original_frame,
            text="Choose an image to preview it here.",
            anchor="center",
            justify="center",
        )
        self.original_preview.grid(row=0, column=0, sticky="nsew")

        filtered_frame = ttk.LabelFrame(result_frame, text="Filtered", padding=6)
        filtered_frame.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        filtered_frame.rowconfigure(0, weight=1)
        filtered_frame.columnconfigure(0, weight=1)
        self.filtered_preview = ttk.Label(
            filtered_frame,
            text="The processed image preview will appear here.",
            anchor="center",
            justify="center",
        )
        self.filtered_preview.grid(row=0, column=0, sticky="nsew")

    def _browse_input(self):
        selected = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=(
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp *.ppm *.pgm"),
                ("All files", "*.*"),
            ),
        )
        if selected:
            self.input_path.set(selected)
            self._clear_result()
            try:
                original = load_rgb_image(selected)
            except (OSError, ValueError) as error:
                self.original_preview_image = None
                self.original_preview.configure(
                    image="", text="Could not load the original image preview."
                )
                self.status.set("Could not load the selected image.")
                messagebox.showerror("Could not open image", str(error), parent=self.root)
                return
            try:
                self.original_preview_image = self._show_preview(
                    original, self.original_preview
                )
            finally:
                original.close()
            self.status.set("Ready to process.")

    def _update_mode_controls(self, _event=None):
        mode = MODES[self.mode_name.get()]
        self.process_spinbox.configure(
            state="normal" if mode in {"mpi", "hybrid"} else "disabled"
        )
        self.thread_spinbox.configure(
            state="normal" if mode in {"omp", "hybrid"} else "disabled"
        )

    def _start_processing(self):
        source = Path(self.input_path.get()) if self.input_path.get() else None
        if source is None or not source.is_file():
            messagebox.showerror("Choose an image", "Select an existing input image first.")
            return

        operation = FILTERS[self.filter_name.get()]
        mode = MODES[self.mode_name.get()]

        try:
            processes = (
                int(self.process_count.get())
                if mode in {"mpi", "hybrid"}
                else 1
            )
            threads = (
                int(self.thread_count.get())
                if mode in {"omp", "hybrid"}
                else 1
            )
        except ValueError:
            messagebox.showerror("Invalid settings", "Process and thread counts must be integers.")
            return
        if not 1 <= processes <= 64 or not 1 <= threads <= 64:
            messagebox.showerror(
                "Invalid settings",
                "Process and thread counts must be between 1 and 64.",
            )
            return

        self._clear_result()
        self.suggested_output_name = f"{source.stem}_{operation}_{mode}.png"
        self.process_button.configure(state="disabled")
        self.status.set("Converting and processing; please wait...")
        self.filtered_preview.configure(image="", text="Processing...")
        self.filtered_preview_image = None

        worker = threading.Thread(
            target=self._process_worker,
            args=(source, operation, mode, processes, threads),
            daemon=True,
        )
        worker.start()

    def _process_worker(self, source, operation, mode, processes, threads):
        try:
            result, details = process_image(
                source, operation, mode, processes, threads
            )
            self.events.put(("success", result, details))
        except (OSError, ValueError, ProcessingError, subprocess.SubprocessError) as error:
            self.events.put(("error", str(error), ""))

    def _poll_events(self):
        try:
            event, result, details = self.events.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_events)
            return

        self.process_button.configure(state="normal")
        if event == "success":
            self.result_image = result
            self.save_button.configure(state="normal")
            self.status.set("Processing complete. Use Save image to export the result.")
            self.filtered_preview_image = self._show_preview(
                result, self.filtered_preview
            )
            if details:
                messagebox.showinfo("Processing complete", details, parent=self.root)
        else:
            self.status.set("Processing failed.")
            self.filtered_preview.configure(
                image="", text="Processing failed. Try again."
            )
            self.filtered_preview_image = None
            messagebox.showerror("Processing failed", result, parent=self.root)

        self.root.after(100, self._poll_events)

    def _save_result(self):
        if self.result_image is None:
            return

        initial_dir = PROJECT_ROOT / "output"
        if not initial_dir.is_dir():
            initial_dir = Path(self.input_path.get()).parent
        output_path = filedialog.asksaveasfilename(
            title="Save filtered image",
            initialdir=str(initial_dir),
            initialfile=self.suggested_output_name,
            defaultextension=".png",
            filetypes=(
                ("PNG image", "*.png"),
                ("JPEG image", "*.jpg *.jpeg"),
                ("BMP image", "*.bmp"),
                ("TIFF image", "*.tif *.tiff"),
            ),
        )
        if not output_path:
            return

        destination = Path(output_path)
        if destination.suffix.lower() not in OUTPUT_EXTENSIONS:
            messagebox.showerror(
                "Unsupported output format",
                "Choose a PNG, JPEG, BMP, or TIFF filename.",
            )
            return

        try:
            save_options = (
                {"quality": 95}
                if destination.suffix.lower() in {".jpg", ".jpeg"}
                else {}
            )
            self.result_image.save(destination, **save_options)
        except (OSError, ValueError) as error:
            self.status.set("Saving failed.")
            messagebox.showerror("Could not save image", str(error), parent=self.root)
            return

        self.status.set(f"Saved filtered image: {destination}")

    def _show_preview(self, image, target):
        preview = image.convert("RGB")
        preview.thumbnail((420, 420), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(preview)
        target.configure(image=photo, text="")
        return photo

    def _clear_result(self):
        if self.result_image is not None:
            self.result_image.close()
            self.result_image = None
        self.save_button.configure(state="disabled")
        self.filtered_preview.configure(
            image="", text="The processed image preview will appear here."
        )
        self.filtered_preview_image = None

    def _on_close(self):
        self._clear_result()
        self.root.destroy()


def main():
    root = tk.Tk()
    ImageFilterGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
