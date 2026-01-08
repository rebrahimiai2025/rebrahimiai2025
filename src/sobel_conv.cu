#include "cuda_utils.h"
#include "image_io.h"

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

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ std::uint8_t rgb_to_luma_u8(std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  // Rec.601 luma approximation: 0.299R + 0.587G + 0.114B
  const int y = (77 * r + 150 * g + 29 * b + 128) >> 8;
  return static_cast<std::uint8_t>(y);
}

__global__ void sobel_shared_u8(const std::uint8_t* __restrict__ rgb,
                                int width,
                                int height,
                                int channels,
                                std::uint8_t* __restrict__ out_gray,
                                int y0,
                                int y1,
                                float edge_scale) {
  extern __shared__ std::uint8_t sh[];

  const int bx = blockDim.x;
  const int by = blockDim.y;
  const int sh_w = bx + 2;
  const int sh_h = by + 2;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int sx = tx + 1;
  const int sy = ty + 1;

  const int x = static_cast<int>(blockIdx.x) * bx + tx;
  const int y = y0 + static_cast<int>(blockIdx.y) * by + ty;

  auto load_luma = [&](int gx, int gy) -> std::uint8_t {
    gx = clampi(gx, 0, width - 1);
    gy = clampi(gy, 0, height - 1);
    const int idx = (gy * width + gx) * channels;
    const std::uint8_t r = rgb[idx + 0];
    const std::uint8_t g = rgb[idx + 1];
    const std::uint8_t b = rgb[idx + 2];
    return rgb_to_luma_u8(r, g, b);
  };

  // center
  if (x < width && y < height) {
    sh[sy * sh_w + sx] = load_luma(x, y);
  } else {
    // if outside, clamp will pick edge; still safe
    sh[sy * sh_w + sx] = load_luma(x, y);
  }

  // halos
  if (tx == 0) sh[sy * sh_w + (sx - 1)] = load_luma(x - 1, y);
  if (tx == bx - 1) sh[sy * sh_w + (sx + 1)] = load_luma(x + 1, y);
  if (ty == 0) sh[(sy - 1) * sh_w + sx] = load_luma(x, y - 1);
  if (ty == by - 1) sh[(sy + 1) * sh_w + sx] = load_luma(x, y + 1);

  // corners
  if (tx == 0 && ty == 0) sh[(sy - 1) * sh_w + (sx - 1)] = load_luma(x - 1, y - 1);
  if (tx == bx - 1 && ty == 0) sh[(sy - 1) * sh_w + (sx + 1)] = load_luma(x + 1, y - 1);
  if (tx == 0 && ty == by - 1) sh[(sy + 1) * sh_w + (sx - 1)] = load_luma(x - 1, y + 1);
  if (tx == bx - 1 && ty == by - 1) sh[(sy + 1) * sh_w + (sx + 1)] = load_luma(x + 1, y + 1);

  __syncthreads();

  if (x >= width || y >= height) return;
  if (y < y0 || y >= y1) return;

  // Sobel masks:
  // Gx = [-1 0 1; -2 0 2; -1 0 1]
  // Gy = [ 1 2 1;  0 0 0; -1 -2 -1]
  const int tl = sh[(sy - 1) * sh_w + (sx - 1)];
  const int tc = sh[(sy - 1) * sh_w + (sx + 0)];
  const int tr = sh[(sy - 1) * sh_w + (sx + 1)];
  const int ml = sh[(sy + 0) * sh_w + (sx - 1)];
  const int mr = sh[(sy + 0) * sh_w + (sx + 1)];
  const int bl = sh[(sy + 1) * sh_w + (sx - 1)];
  const int bc = sh[(sy + 1) * sh_w + (sx + 0)];
  const int br = sh[(sy + 1) * sh_w + (sx + 1)];

  const int gx = (-tl + tr) + (-2 * ml + 2 * mr) + (-bl + br);
  const int gy = (tl + 2 * tc + tr) + (-bl - 2 * bc - br);

  float mag = static_cast<float>(abs(gx) + abs(gy));
  mag *= edge_scale;
  mag = mag < 0.0f ? 0.0f : mag;
  mag = mag > 255.0f ? 255.0f : mag;

  out_gray[y * width + x] = static_cast<std::uint8_t>(mag);
}

int main(int argc, char** argv) {
  try {
    const std::string input = get_arg_str(argc, argv, "--input", "");
    const std::string output = get_arg_str(argc, argv, "--output", "out_conv.png");
    if (input.empty()) {
      std::cerr << "Usage: sobel_conv --input <path> [--output <path>] [--runs N] [--streams N] [--block B] [--scale S]\n";
      return 2;
    }

    const int runs = std::max(1, get_arg_int(argc, argv, "--runs", 30));
    const int nstreams = std::clamp(get_arg_int(argc, argv, "--streams", 4), 1, 32);
    const int block = std::clamp(get_arg_int(argc, argv, "--block", 16), 8, 32);
    const float scale = get_arg_float(argc, argv, "--scale", 1.0f);

    ImageU8 img = load_image_u8(input, /*force_channels=*/3);
    if (img.width <= 0 || img.height <= 0) throw std::runtime_error("invalid image size");

    const std::size_t in_bytes = static_cast<std::size_t>(img.width) * img.height * img.channels;
    const std::size_t out_bytes = static_cast<std::size_t>(img.width) * img.height; // 1-channel

    // Pinned host buffers (DMA-friendly).
    std::uint8_t* h_in_pinned = nullptr;
    std::uint8_t* h_out_pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_in_pinned, in_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_out_pinned, out_bytes, cudaHostAllocDefault));
    std::memcpy(h_in_pinned, img.pixels.data(), in_bytes);

    std::uint8_t* d_in = nullptr;
    std::uint8_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

    std::vector<cudaStream_t> streams(nstreams);
    for (int i = 0; i < nstreams; ++i) CUDA_CHECK(cudaStreamCreate(&streams[i]));

    // Warm-up H2D once (async, pinned => DMA).
    CUDA_CHECK(cudaMemcpyAsync(d_in, h_in_pinned, in_bytes, cudaMemcpyHostToDevice, streams[0]));
    CUDA_CHECK(cudaMemsetAsync(d_out, 0, out_bytes, streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(streams[0]));

    const dim3 block_dim(block, block);
    const int shmem_bytes = (block + 2) * (block + 2) * static_cast<int>(sizeof(std::uint8_t));

    // Chunk the image by rows across streams.
    const int rows_per_stream = (img.height + nstreams - 1) / nstreams;

    float total_ms = 0.0f;
    for (int r = 0; r < runs; ++r) {
      CudaEventTimer timer;
      timer.record_start();

      for (int s = 0; s < nstreams; ++s) {
        const int y0 = s * rows_per_stream;
        const int y1 = std::min(img.height, (s + 1) * rows_per_stream);
        if (y0 >= y1) continue;

        const int chunk_h = y1 - y0;
        const dim3 grid_dim((img.width + block - 1) / block, (chunk_h + block - 1) / block);

        sobel_shared_u8<<<grid_dim, block_dim, shmem_bytes, streams[s]>>>(
            d_in, img.width, img.height, img.channels, d_out, y0, y1, scale);
        CUDA_KERNEL_CHECK();

        // Async D2H copy of this chunk (overlaps with other streams).
        CUDA_CHECK(cudaMemcpyAsync(h_out_pinned + static_cast<std::size_t>(y0) * img.width,
                                  d_out + static_cast<std::size_t>(y0) * img.width,
                                  static_cast<std::size_t>(chunk_h) * img.width,
                                  cudaMemcpyDeviceToHost,
                                  streams[s]));
      }

      for (int s = 0; s < nstreams; ++s) CUDA_CHECK(cudaStreamSynchronize(streams[s]));

      timer.record_stop();
      total_ms += timer.elapsed_ms();
    }

    const float avg_ms = total_ms / static_cast<float>(runs);
    std::cerr << "sobel_conv avg_ms=" << avg_ms << " (runs=" << runs << ", streams=" << nstreams
              << ", block=" << block << "x" << block << ")\n";

    write_png_u8(output, img.width, img.height, /*channels=*/1, h_out_pinned);

    for (int i = 0; i < nstreams; ++i) cudaStreamDestroy(streams[i]);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFreeHost(h_in_pinned);
    cudaFreeHost(h_out_pinned);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

