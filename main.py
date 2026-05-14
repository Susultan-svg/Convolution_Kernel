import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def kernel(array: list[list[float]], scale: float = 1.0) -> np.ndarray:
    return (np.array(array, dtype=np.float32) * scale).astype(np.float32)


KERNELS = {
    "identity": {
        "name": "Identity",
        "matrix": kernel(
            [
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 0],
            ]
        ),
    },
    "ridge": {
        "name": "Ridge / Edge Detection",
        "postprocess": "normalize",
        "matrix": kernel(
            [
                [0, -1, 0],
                [-1, 4, -1],
                [0, -1, 0],
            ]
        ),
    },
    "edge": {
        "name": "Edge Detection 8-neighbor",
        "postprocess": "normalize",
        "matrix": kernel(
            [
                [-1, -1, -1],
                [-1, 8, -1],
                [-1, -1, -1],
            ]
        ),
    },
    "sharpen": {
        "name": "Sharpen",
        "matrix": kernel(
            [
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0],
            ]
        ),
    },
    "box_blur": {
        "name": "Box Blur 3x3",
        "matrix": kernel(
            [
                [1, 1, 1],
                [1, 1, 1],
                [1, 1, 1],
            ],
            1 / 9,
        ),
    },
    "gaussian_3x3": {
        "name": "Gaussian Blur 3x3",
        "matrix": kernel(
            [
                [1, 2, 1],
                [2, 4, 2],
                [1, 2, 1],
            ],
            1 / 16,
        ),
    },
    "gaussian_5x5": {
        "name": "Gaussian Blur 5x5",
        "matrix": kernel(
            [
                [1, 4, 6, 4, 1],
                [4, 16, 24, 16, 4],
                [6, 24, 36, 24, 6],
                [4, 16, 24, 16, 4],
                [1, 4, 6, 4, 1],
            ],
            1 / 256,
        ),
    },
    "unsharp_5x5": {
        "name": "Unsharp Masking 5x5",
        "matrix": kernel(
            [
                [1, 4, 6, 4, 1],
                [4, 16, 24, 16, 4],
                [6, 24, -476, 24, 6],
                [4, 16, 24, 16, 4],
                [1, 4, 6, 4, 1],
            ],
            -1 / 256,
        ),
    },
    "emboss": {
        "name": "Emboss",
        "postprocess": "normalize",
        "matrix": kernel(
            [
                [-2, -1, 0],
                [-1, 1, 1],
                [0, 1, 2],
            ]
        ),
    },
}


def create_gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Membentuk kernel Gaussian 2D sebagai impulse response sistem."""
    if size % 2 == 0 or size < 3:
        raise ValueError("Ukuran kernel harus ganjil dan minimal 3.")
    if sigma <= 0:
        raise ValueError("Sigma harus lebih besar dari 0.")

    radius = size // 2
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def convolve_single_channel(image: np.ndarray, kernel: np.ndarray, postprocess: str = "clip") -> np.ndarray:
    """Konvolusi 2D manual untuk satu channel citra."""
    kernel_height, kernel_width = kernel.shape
    pad_y = kernel_height // 2
    pad_x = kernel_width // 2

    padded = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    output = np.zeros_like(image, dtype=np.float32)

    flipped_kernel = np.flipud(np.fliplr(kernel))
    for row in range(image.shape[0]):
        for col in range(image.shape[1]):
            region = padded[row : row + kernel_height, col : col + kernel_width]
            output[row, col] = np.sum(region * flipped_kernel)

    if postprocess == "normalize":
        minimum = output.min()
        maximum = output.max()
        if maximum == minimum:
            return np.zeros_like(image, dtype=np.uint8)
        output = (output - minimum) * 255 / (maximum - minimum)

    return np.clip(output, 0, 255).astype(np.uint8)


def convolve_2d(image: np.ndarray, kernel: np.ndarray, postprocess: str = "clip") -> np.ndarray:
    """Konvolusi 2D untuk citra grayscale atau RGB."""
    if image.ndim == 2:
        return convolve_single_channel(image, kernel, postprocess)

    channels = [
        convolve_single_channel(image[:, :, channel], kernel, postprocess)
        for channel in range(image.shape[2])
    ]
    return np.stack(channels, axis=2).astype(np.uint8)


def convolve_float(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Konvolusi raw tanpa clipping untuk analisis sifat LTI."""
    kernel_height, kernel_width = kernel.shape
    pad_y = kernel_height // 2
    pad_x = kernel_width // 2
    padded = np.pad(image.astype(np.float32), ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    output = np.zeros_like(image, dtype=np.float32)
    flipped_kernel = np.flipud(np.fliplr(kernel))

    for row in range(image.shape[0]):
        for col in range(image.shape[1]):
            region = padded[row : row + kernel_height, col : col + kernel_width]
            output[row, col] = np.sum(region * flipped_kernel)

    return output


def to_luminance(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    red = image[:, :, 0].astype(np.float32)
    green = image[:, :, 1].astype(np.float32)
    blue = image[:, :, 2].astype(np.float32)
    return 0.299 * red + 0.587 * green + 0.114 * blue


def crop_border(image: np.ndarray, border: int) -> np.ndarray:
    if border <= 0:
        return image
    return image[border:-border, border:-border]


def analyse_lti(image: np.ndarray, kernel_matrix: np.ndarray) -> tuple[float, float]:
    base = to_luminance(image)
    shifted = np.roll(base, shift=(5, 7), axis=(0, 1))
    a = 0.6
    b = 0.4

    left = convolve_float(a * base + b * shifted, kernel_matrix)
    right = a * convolve_float(base, kernel_matrix) + b * convolve_float(shifted, kernel_matrix)

    output = convolve_float(base, kernel_matrix)
    shifted_output = np.roll(output, shift=(5, 7), axis=(0, 1))
    output_from_shifted_input = convolve_float(shifted, kernel_matrix)

    border = max(kernel_matrix.shape) + 8
    linearity_error = np.mean(np.abs(crop_border(left - right, border)))
    shift_error = np.mean(np.abs(crop_border(output_from_shifted_input - shifted_output, border)))
    return float(linearity_error), float(shift_error)


def save_lti_report(image: np.ndarray, path: Path) -> None:
    lines = [
        "Analisis Kernel Convolution sebagai Sistem LTI pada Pengolahan Citra Digital",
        "",
        "Model sistem:",
        "Input  : citra digital f[m, n]",
        "Sistem : kernel konvolusi h[m, n]",
        "Output : g[m, n] = f[m, n] * h[m, n]",
        "",
        "Uji numerik dilakukan pada hasil konvolusi raw tanpa clipping.",
        "Nilai error yang mendekati 0 menunjukkan sifat linear dan shift-invariant.",
        "",
        "Kernel | Linearity MAE | Shift-Invariance MAE",
        "--- | ---: | ---:",
    ]

    for key, spec in KERNELS.items():
        linearity_error, shift_error = analyse_lti(image, spec["matrix"])
        lines.append(f"{key} | {linearity_error:.8f} | {shift_error:.8f}")

    lines.extend(
        [
            "",
            "Catatan:",
            "- Secara teori, konvolusi dengan kernel tetap adalah sistem linear dan shift-invariant.",
            "- Pada implementasi citra berukuran terbatas, bagian tepi dipengaruhi padding.",
            "- Clipping ke rentang 0-255 dan normalisasi visual dapat membuat tahap tampilan menjadi nonlinear.",
            "- Karena itu, uji LTI dilakukan sebelum clipping/normalisasi.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def save_frequency_response_gallery(path: Path) -> None:
    row_count = len(KERNELS)
    fig, axes = plt.subplots(row_count, 2, figsize=(8, 2.1 * row_count))

    if row_count == 1:
        axes = np.array([axes])

    for row, (key, spec) in enumerate(KERNELS.items()):
        matrix = spec["matrix"]
        response = np.fft.fftshift(np.fft.fft2(matrix, s=(64, 64)))
        magnitude = np.log1p(np.abs(response))

        axes[row, 0].text(0.02, 0.5, f"{key}\n{spec['name']}", fontsize=11, va="center")
        axes[row, 0].axis("off")
        axes[row, 1].imshow(magnitude, cmap="magma")
        axes[row, 1].axis("off")

    axes[0, 0].set_title("Kernel", fontweight="bold")
    axes[0, 1].set_title("Frequency response |H(u,v)|")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def add_gaussian_noise(image: np.ndarray, sigma: float, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, image.shape)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def load_image(path: Path, grayscale: bool) -> np.ndarray:
    mode = "L" if grayscale else "RGB"
    image = Image.open(path).convert(mode)
    return np.array(image, dtype=np.uint8)


def save_image(array: np.ndarray, path: Path) -> None:
    Image.fromarray(array).save(path)


def create_sample_image(path: Path, grayscale: bool) -> np.ndarray:
    width, height = 420, 280
    background = 225 if grayscale else (226, 232, 226)
    image = Image.new("L" if grayscale else "RGB", (width, height), background)
    draw = ImageDraw.Draw(image)

    for index in range(0, width, 28):
        if grayscale:
            color = 180 if index % 56 == 0 else 205
        else:
            color = (166, 181, 190) if index % 56 == 0 else (202, 211, 209)
        draw.line((index, 0, index, height), fill=color, width=1)

    if grayscale:
        draw.rectangle((45, 55, 160, 205), fill=95)
        draw.ellipse((220, 55, 360, 195), fill=130)
        draw.line((20, 245, 400, 30), fill=45, width=5)
        draw.text((55, 215), "Kernel Convolution", fill=25)
    else:
        draw.rectangle((45, 55, 160, 205), fill=(42, 118, 172))
        draw.ellipse((220, 55, 360, 195), fill=(224, 147, 61))
        draw.polygon([(270, 40), (392, 112), (314, 218)], fill=(93, 164, 92))
        draw.line((20, 245, 400, 30), fill=(38, 42, 48), width=5)
        draw.text((55, 215), "Kernel Convolution", fill=(24, 31, 38))

    sample = np.array(image, dtype=np.uint8)
    save_image(sample, path)
    return sample


def save_comparison(original: np.ndarray, noisy: np.ndarray, filtered: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = [
        ("Citra Asli", original),
        ("Citra dengan Noise", noisy),
        ("Hasil Konvolusi Kernel", filtered),
    ]

    for axis, (title, data) in zip(axes, panels):
        show_image(axis, data)
        axis.set_title(title)
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def matrix_to_text(matrix: np.ndarray) -> str:
    return np.array2string(matrix, precision=3, suppress_small=True)


def show_image(axis, image: np.ndarray) -> None:
    if image.ndim == 2:
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    else:
        axis.imshow(image)


def save_kernel_gallery(source: np.ndarray, results: list[tuple[str, np.ndarray, np.ndarray]], path: Path) -> None:
    row_count = len(results)
    fig, axes = plt.subplots(row_count, 3, figsize=(10, 2.2 * row_count))

    if row_count == 1:
        axes = np.array([axes])

    for row, (name, matrix, image) in enumerate(results):
        axes[row, 0].text(0.02, 0.5, name, fontsize=12, fontweight="bold", va="center")
        axes[row, 0].axis("off")

        axes[row, 1].text(
            0.5,
            0.5,
            matrix_to_text(matrix),
            family="monospace",
            fontsize=10,
            ha="center",
            va="center",
        )
        axes[row, 1].axis("off")

        show_image(axes[row, 2], image)
        axes[row, 2].axis("off")

    axes[0, 0].set_title("Operation", fontweight="bold")
    axes[0, 1].set_title("Kernel")
    axes[0, 2].set_title("Image result")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Program konvolusi kernel untuk image processing.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Path gambar input. Jika kosong, program membuat contoh gambar otomatis.",
    )
    parser.add_argument(
        "--kernel",
        choices=["all", "gaussian_custom", *KERNELS.keys()],
        default="all",
        help="Jenis kernel yang digunakan. Pakai all untuk membuat galeri semua kernel.",
    )
    parser.add_argument("--size", type=int, default=5, help="Ukuran kernel Gaussian ganjil.")
    parser.add_argument("--sigma", type=float, default=1.2, help="Nilai sigma Gaussian.")
    parser.add_argument(
        "--noise",
        type=float,
        default=18.0,
        help="Standar deviasi noise Gaussian. Pakai 0 untuk tanpa noise.",
    )
    parser.add_argument(
        "--grayscale",
        action="store_true",
        help="Gunakan mode hitam-putih. Default program memakai RGB full colour.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        original = load_image(args.input, args.grayscale)
        source_name = args.input.stem
    else:
        source_name = "sample"
        original = create_sample_image(args.output_dir / "sample_input.png", args.grayscale)

    if args.kernel == "gaussian_custom":
        kernel = create_gaussian_kernel(args.size, args.sigma)
        kernel_name = f"Gaussian Custom {args.size}x{args.size}"
    else:
        kernel = KERNELS[args.kernel]["matrix"] if args.kernel != "all" else None
        kernel_name = KERNELS[args.kernel]["name"] if args.kernel != "all" else "Semua Kernel"

    noisy = add_gaussian_noise(original, args.noise) if args.noise > 0 else original.copy()

    noisy_path = args.output_dir / f"{source_name}_noisy.png"
    save_image(noisy, noisy_path)

    if args.kernel == "all":
        gallery_results = []
        for key, spec in KERNELS.items():
            result = convolve_2d(noisy, spec["matrix"], spec.get("postprocess", "clip"))
            save_image(result, args.output_dir / f"{source_name}_{key}_filtered.png")
            gallery_results.append((spec["name"], spec["matrix"], result))

        gallery_path = args.output_dir / f"{source_name}_kernel_gallery.png"
        lti_report_path = args.output_dir / f"{source_name}_lti_analysis.txt"
        frequency_path = args.output_dir / f"{source_name}_frequency_response.png"
        save_kernel_gallery(noisy, gallery_results, gallery_path)
        save_lti_report(noisy, lti_report_path)
        save_frequency_response_gallery(frequency_path)

        print("=== Analisis Kernel Convolution sebagai Sistem LTI ===")
        print("Mode: semua kernel")
        print(f"Warna: {'grayscale' if args.grayscale else 'RGB full colour'}")
        print("Kernel yang diproses:")
        for key, spec in KERNELS.items():
            print(f"- {key}: {spec['name']}")
        print(f"Citra input/noise disimpan di : {noisy_path}")
        print(f"Galeri hasil disimpan di      : {gallery_path}")
        print(f"Analisis LTI disimpan di      : {lti_report_path}")
        print(f"Respon frekuensi disimpan di  : {frequency_path}")
        return

    postprocess = KERNELS[args.kernel].get("postprocess", "clip") if args.kernel in KERNELS else "clip"
    filtered = convolve_2d(noisy, kernel, postprocess)
    filtered_path = args.output_dir / f"{source_name}_{args.kernel}_filtered.png"
    comparison_path = args.output_dir / f"{source_name}_{args.kernel}_comparison.png"

    save_image(filtered, filtered_path)
    save_comparison(original, noisy, filtered, comparison_path)

    lti_report_path = args.output_dir / f"{source_name}_{args.kernel}_lti_analysis.txt"
    linearity_error, shift_error = analyse_lti(noisy, kernel)
    lti_report_path.write_text(
        "\n".join(
            [
                "Analisis Kernel Convolution sebagai Sistem LTI pada Pengolahan Citra Digital",
                "",
                f"Kernel: {kernel_name}",
                f"Linearity MAE: {linearity_error:.8f}",
                f"Shift-Invariance MAE: {shift_error:.8f}",
                "",
                "Konvolusi raw dengan kernel tetap bersifat linear dan shift-invariant.",
                "Clipping/normalisasi hanya digunakan untuk menampilkan gambar ke rentang 0-255.",
            ]
        ),
        encoding="utf-8",
    )

    print("=== Analisis Kernel Convolution sebagai Sistem LTI ===")
    print(f"Kernel yang digunakan: {kernel_name}")
    print(f"Warna: {'grayscale' if args.grayscale else 'RGB full colour'}")
    print("Matriks kernel:")
    print(np.array2string(kernel, precision=4, suppress_small=True))
    print(f"Citra noise disimpan di     : {noisy_path}")
    print(f"Citra hasil filter disimpan : {filtered_path}")
    print(f"Perbandingan disimpan di    : {comparison_path}")
    print(f"Analisis LTI disimpan di    : {lti_report_path}")


if __name__ == "__main__":
    main()
