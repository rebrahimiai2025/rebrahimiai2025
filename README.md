# CUDA Sobel (Convolution + FFT)

این پروژه برای تمرین فیلتر **Sobel** روی GPU نوشته شده و دو روش جدا دارد:

- `src/sobel_conv.cu`: روش **کانولوشنی** با
  - **Shared Memory** (tiling + halo)
  - **CUDA Streams** (پردازش تکه‌ای و کپی ناهمگام)
  - **Pinned Host Memory** برای انتقال‌های DMA-friendly بین Host و Device
- `src/sobel_fft.cu`: روش **فرکانسی** با **cuFFT** (R2C/C2R) و نرمال‌سازی خروجی

ورودی/خروجی تصویر با `stb_image.h` و `stb_image_write.h` انجام می‌شود (در `external/stb/`).

## Build

نیازمند CUDA Toolkit و CMake:

```bash
cmake -S . -B build
cmake --build build -j
```

خروجی‌ها:

- `build/sobel_conv`
- `build/sobel_fft`

## Run

### Convolution (Shared + Streams + DMA/pinned)

```bash
./build/sobel_conv --input path/to/in.png --output out_conv.png --runs 30 --streams 4 --block 16 --scale 1.0
```

### FFT (cuFFT)

```bash
./build/sobel_fft --input path/to/in.png --output out_fft.png --runs 10 --scale 2.0
```

هر دو برنامه یک تصویر **خروجی تک‌کاناله (grayscale)** تولید می‌کنند و میانگین زمان اجرا را چاپ می‌کنند.

## Profiling (Nsight Compute)

نمونه اجرا (ممکن است بسته به سیستم شما نیاز به sudo یا تنظیمات درایور داشته باشد):

```bash
ncu --set full --target-processes all ./build/sobel_conv --input path/to/in.png --output /tmp/out.png
```

در گزارش، بخش‌های `Summary` و `Details` برای بررسی مصرف منابع (occupancy، memory throughput، shared usage، …) مفید هستند.

