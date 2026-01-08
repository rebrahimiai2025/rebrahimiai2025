#include "cuda_utils.h"
#include "image_io.h"

#include <cufft.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static int get_arg_int(int argc, char** argv, const std::string& key, int def) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (key == argv[i]) return std::stoi(argv[i + 1]);
  }
  return def;
}

static float get_arg_float(int argc, char** argv, const std::string& key, float def) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (key == argv[i]) return std::stof(argv[i + 1]);
  }
  return def;
}

static std::string get_arg_str(int argc, char** argv, const std::string& key, const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (key == argv[i]) return std::string(argv[i + 1]);
  }
  return def;
}

static void CUFFT_CHECK(cufftResult r) {
  if (r != CUFFT_SUCCESS) {
    throw std::runtime_error("cuFFT error: " + std::to_string(static_cast<int>(r)));
  }
}

__device__ __forceinline__ float rgb_to_luma_f(std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  return 0.299f * static_cast<float>(r) + 0.587f * static_cast<float>(g) + 0.114f * static_cast<float>(b);
}

__global__ void rgb_u8_to_gray_f(const std::uint8_t* __restrict__ rgb,
                                 int width,
                                 int height,
                                 int channels,
                                 float* __restrict__ gray) {
  const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int idx = (y * width + x) * channels;
  gray[y * width + x] = rgb_to_luma_f(rgb[idx + 0], rgb[idx + 1], rgb[idx + 2]);
}

__global__ void cmul(const cufftComplex* __restrict__ a,
                     const cufftComplex* __restrict__ b,
                     cufftComplex* __restrict__ out,
                     int n) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float ar = a[i].x, ai = a[i].y;
  const float br = b[i].x, bi = b[i].y;
  out[i].x = ar * br - ai * bi;
  out[i].y = ar * bi + ai * br;
}

__global__ void combine_gradients(const float* __restrict__ gx,
                                  const float* __restrict__ gy,
                                  std::uint8_t* __restrict__ out_u8,
                                  int width,
                                  int height,
                                  float invN,
                                  float edge_scale) {
  const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int i = y * width + x;
  float vx = gx[i] * invN;
  float vy = gy[i] * invN;
  // شدت لبه همیشه مثبت است.
  float mag = (fabsf(vx) + fabsf(vy)) * edge_scale;
  if (mag < 0.0f) mag = 0.0f;
  if (mag > 255.0f) mag = 255.0f;
  out_u8[i] = static_cast<std::uint8_t>(mag);
}

static std::vector<float> make_padded_kernel(int width, int height, const float k3x3[3][3]) {
  // Kernel center is (1,1). For FFT-based circular convolution, shift kernel so center maps to (0,0).
  std::vector<float> out(static_cast<std::size_t>(width) * height, 0.0f);
  for (int ky = 0; ky < 3; ++ky) {
    for (int kx = 0; kx < 3; ++kx) {
      const int dy = ky - 1;
      const int dx = kx - 1;
      const int y = (dy < 0) ? (height + dy) : dy;
      const int x = (dx < 0) ? (width + dx) : dx;
      out[static_cast<std::size_t>(y) * width + x] = k3x3[ky][kx];
    }
  }
  return out;
}

int main(int argc, char** argv) {
  try {
    const std::string input = get_arg_str(argc, argv, "--input", "");
    const std::string output = get_arg_str(argc, argv, "--output", "out_fft.png");
    if (input.empty()) {
      std::cerr << "Usage: sobel_fft --input <path> [--output <path>] [--runs N] [--scale S]\n";
      return 2;
    }

    const int runs = std::max(1, get_arg_int(argc, argv, "--runs", 10));
    const float scale = get_arg_float(argc, argv, "--scale", 2.0f);

    ImageU8 img = load_image_u8(input, /*force_channels=*/3);
    if (img.width <= 0 || img.height <= 0) throw std::runtime_error("invalid image size");

    const int w = img.width;
    const int h = img.height;
    const std::size_t in_bytes = static_cast<std::size_t>(w) * h * img.channels;
    const std::size_t n_real = static_cast<std::size_t>(w) * h;
    const int w_freq = w / 2 + 1;
    const std::size_t n_freq = static_cast<std::size_t>(h) * w_freq;

    // Host pinned IO (DMA-friendly, though not required by this method).
    std::uint8_t* h_in_pinned = nullptr;
    std::uint8_t* h_out_pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_in_pinned, in_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_out_pinned, n_real, cudaHostAllocDefault));
    std::memcpy(h_in_pinned, img.pixels.data(), in_bytes);

    std::uint8_t* d_in = nullptr;
    std::uint8_t* d_out = nullptr;
    float* d_img = nullptr;
    float* d_kx = nullptr;
    float* d_ky = nullptr;
    float* d_gx = nullptr;
    float* d_gy = nullptr;

    cufftComplex *d_Fimg = nullptr, *d_Fkx = nullptr, *d_Fky = nullptr, *d_Fgx = nullptr, *d_Fgy = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, n_real));
    CUDA_CHECK(cudaMalloc(&d_img, n_real * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kx, n_real * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ky, n_real * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gx, n_real * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gy, n_real * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Fimg, n_freq * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_Fkx, n_freq * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_Fky, n_freq * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_Fgx, n_freq * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_Fgy, n_freq * sizeof(cufftComplex)));

    CUDA_CHECK(cudaMemcpy(d_in, h_in_pinned, in_bytes, cudaMemcpyHostToDevice));

    // Prepare kernels (padded + shifted).
    const float KX[3][3] = {
        {-1.f, 0.f, 1.f},
        {-2.f, 0.f, 2.f},
        {-1.f, 0.f, 1.f},
    };
    const float KY[3][3] = {
        {1.f, 2.f, 1.f},
        {0.f, 0.f, 0.f},
        {-1.f, -2.f, -1.f},
    };

    const std::vector<float> hkx = make_padded_kernel(w, h, KX);
    const std::vector<float> hky = make_padded_kernel(w, h, KY);
    CUDA_CHECK(cudaMemcpy(d_kx, hkx.data(), n_real * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ky, hky.data(), n_real * sizeof(float), cudaMemcpyHostToDevice));

    cufftHandle planR2C{};
    cufftHandle planC2R{};
    CUFFT_CHECK(cufftPlan2d(&planR2C, h, w, CUFFT_R2C));
    CUFFT_CHECK(cufftPlan2d(&planC2R, h, w, CUFFT_C2R));

    const dim3 blk2(16, 16);
    const dim3 grd2((w + blk2.x - 1) / blk2.x, (h + blk2.y - 1) / blk2.y);
    const int threads1 = 256;
    const int blocks1 = static_cast<int>((n_freq + threads1 - 1) / threads1);

    // Warm-up: grayscale conversion once.
    rgb_u8_to_gray_f<<<grd2, blk2>>>(d_in, w, h, img.channels, d_img);
    CUDA_KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Precompute FFT of fixed Sobel kernels once (don’t include in per-run timing).
    CUFFT_CHECK(cufftExecR2C(planR2C, d_kx, d_Fkx));
    CUFFT_CHECK(cufftExecR2C(planR2C, d_ky, d_Fky));
    CUDA_CHECK(cudaDeviceSynchronize());

    float total_ms = 0.0f;
    for (int r = 0; r < runs; ++r) {
      CudaEventTimer timer;
      timer.record_start();

      rgb_u8_to_gray_f<<<grd2, blk2>>>(d_in, w, h, img.channels, d_img);
      CUDA_KERNEL_CHECK();

      // FFTs
      CUFFT_CHECK(cufftExecR2C(planR2C, d_img, d_Fimg));

      // Multiply in frequency domain.
      cmul<<<blocks1, threads1>>>(d_Fimg, d_Fkx, d_Fgx, static_cast<int>(n_freq));
      cmul<<<blocks1, threads1>>>(d_Fimg, d_Fky, d_Fgy, static_cast<int>(n_freq));
      CUDA_KERNEL_CHECK();

      // Inverse FFTs to spatial gradients (note: cuFFT C2R scales by N).
      CUFFT_CHECK(cufftExecC2R(planC2R, d_Fgx, d_gx));
      CUFFT_CHECK(cufftExecC2R(planC2R, d_Fgy, d_gy));

      // Combine + clamp.
      const float invN = 1.0f / static_cast<float>(w * h);
      combine_gradients<<<grd2, blk2>>>(d_gx, d_gy, d_out, w, h, invN, scale);
      CUDA_KERNEL_CHECK();

      CUDA_CHECK(cudaMemcpy(h_out_pinned, d_out, n_real, cudaMemcpyDeviceToHost));

      timer.record_stop();
      total_ms += timer.elapsed_ms();
    }

    const float avg_ms = total_ms / static_cast<float>(runs);
    std::cerr << "sobel_fft avg_ms=" << avg_ms << " (runs=" << runs << ")\n";

    write_png_u8(output, w, h, /*channels=*/1, h_out_pinned);

    cufftDestroy(planR2C);
    cufftDestroy(planC2R);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_img);
    cudaFree(d_kx);
    cudaFree(d_ky);
    cudaFree(d_gx);
    cudaFree(d_gy);
    cudaFree(d_Fimg);
    cudaFree(d_Fkx);
    cudaFree(d_Fky);
    cudaFree(d_Fgx);
    cudaFree(d_Fgy);
    cudaFreeHost(h_in_pinned);
    cudaFreeHost(h_out_pinned);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

