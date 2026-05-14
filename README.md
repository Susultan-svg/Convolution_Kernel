# Analisis Kernel Convolution sebagai Sistem LTI pada Pengolahan Citra Digital
## UNIVERSITAS PADJADJARAN, TEKNIK ELEKTRO S1
Kelompok 5:
Sayed Sultan Maghrifatullah (140910002)

Program ini dibuat untuk tugas kelompok Sinyal dan Sistem dengan fokus analisis kernel convolution sebagai sistem Linear Time-Invariant (LTI) pada pengolahan citra digital. Program menunjukkan bagaimana citra digital diproses sebagai sinyal diskrit 2D menggunakan berbagai kernel, seperti identity, edge detection, sharpen, blur, Gaussian blur, dan unsharp masking.

## Fitur

- Membaca gambar input dalam mode RGB full colour.
- Menyediakan opsi `--grayscale` jika ingin memakai citra hitam-putih.
- Membuat noise Gaussian agar efek filtering terlihat.
- Menyediakan beberapa kernel konvolusi umum.
- Melakukan konvolusi 2D manual tanpa OpenCV.
- Menyimpan citra noise, citra hasil filter, gambar perbandingan, dan galeri semua kernel.
- Menghasilkan analisis numerik sifat linearitas dan shift-invariance.
- Menghasilkan visualisasi respon frekuensi kernel.

## Kernel yang Tersedia

- `identity`: mempertahankan citra asli.
- `ridge`: mendeteksi perubahan intensitas dengan kernel 4-neighbor.
- `edge`: mendeteksi tepi dengan kernel 8-neighbor.
- `sharpen`: mempertegas detail citra.
- `box_blur`: blur rata-rata 3x3.
- `gaussian_3x3`: pendekatan Gaussian blur 3x3.
- `gaussian_5x5`: pendekatan Gaussian blur 5x5.
- `unsharp_5x5`: mempertajam citra berbasis Gaussian blur.
- `emboss`: memberi efek relief/tekstur.
- `gaussian_custom`: membuat kernel Gaussian sendiri dari `--size` dan `--sigma`.

## Cara Menjalankan

Install dependency jika belum ada:

```bash
pip install -r requirements.txt
```

Jalankan demo otomatis full colour untuk semua kernel:

```bash
python main.py
```

Jalankan dengan gambar sendiri dalam mode warna:

```bash
python main.py --input gambar.jpg
```

Jalankan dalam mode hitam-putih:

```bash
python main.py --input gambar.jpg --grayscale
```

Contoh memilih satu kernel:

```bash
python main.py --input gambar.jpg --kernel sharpen --noise 0
python main.py --input gambar.jpg --kernel edge --noise 0
python main.py --input gambar.jpg --kernel gaussian_5x5 --noise 15
```

Contoh membuat kernel Gaussian custom:

```bash
python main.py --input gambar.jpg --kernel gaussian_custom --size 7 --sigma 2.0 --noise 20
```

## Analisis sebagai Sistem LTI

Citra digital dapat dipandang sebagai sinyal diskrit dua dimensi, yaitu `f[m, n]`. Kernel filter berperan sebagai respon impuls sistem, yaitu `h[m, n]`. Proses filtering dilakukan dengan konvolusi:

```text
g[m, n] = f[m, n] * h[m, n]
```

Setiap kernel mempunyai respon sistem yang berbeda. Kernel blur dan Gaussian bekerja sebagai low-pass filter yang menghaluskan citra dan melemahkan noise frekuensi tinggi. Kernel edge detection bekerja seperti high-pass filter yang menonjolkan perubahan intensitas tajam. Kernel sharpen dan unsharp masking menambah kembali komponen detail sehingga citra terlihat lebih tegas.

Untuk citra RGB, proses konvolusi dilakukan pada masing-masing channel warna secara terpisah:

```text
R_out = R_in * h[m, n]
G_out = G_in * h[m, n]
B_out = B_in * h[m, n]
```

Setelah itu ketiga channel digabung kembali sehingga hasil akhirnya tetap full colour.

### Linearitas

Sistem konvolusi disebut linear jika memenuhi prinsip superposisi:

```text
T(a x1 + b x2) = a T(x1) + b T(x2)
```

Pada program ini, linearitas diuji secara numerik menggunakan citra input dan citra input yang digeser. Error rata-rata yang mendekati 0 menunjukkan bahwa operasi konvolusi raw bersifat linear.

### Shift-Invariance

Sistem disebut shift-invariant jika pergeseran input menghasilkan pergeseran output dengan jumlah yang sama:

```text
T{x[m-m0, n-n0]} = y[m-m0, n-n0]
```

Pada citra digital berukuran terbatas, bagian tepi dapat dipengaruhi padding. Karena itu, pengujian shift-invariance dilakukan pada area tengah citra agar efek batas tidak mendominasi hasil analisis.

### Respon Frekuensi

Kernel blur dan Gaussian memiliki karakter low-pass filter karena melemahkan detail frekuensi tinggi. Kernel edge detection memiliki karakter high-pass filter karena menonjolkan perubahan intensitas tajam. Visualisasi respon frekuensi disimpan agar perbedaan karakter tiap kernel dapat diamati.

## Output

Semua hasil disimpan ke folder `output`:

- `sample_input.png`: citra contoh jika tidak ada input.
- `*_noisy.png`: citra setelah diberi noise.
- `*_filtered.png`: citra hasil konvolusi kernel.
- `*_comparison.png`: perbandingan citra asli, citra noise, dan hasil filtering untuk kernel yang dipilih.
- `*_kernel_gallery.png`: tabel/galeri semua kernel dan hasilnya.
- `*_lti_analysis.txt`: laporan numerik linearitas dan shift-invariance.
- `*_frequency_response.png`: visualisasi respon frekuensi kernel.
