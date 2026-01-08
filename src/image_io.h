#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ImageU8 {
  int width = 0;
  int height = 0;
  int channels = 0; // e.g. 3 (RGB) or 4 (RGBA)
  std::vector<std::uint8_t> pixels; // size = width*height*channels
};

// Loads an image as 8-bit (keeps original channel count unless force_channels != 0).
// Throws std::runtime_error on failure.
ImageU8 load_image_u8(const std::string& path, int force_channels = 0);

// Writes an 8-bit PNG. channels must be 1, 3, or 4.
// Throws std::runtime_error on failure.
void write_png_u8(const std::string& path,
                  int width,
                  int height,
                  int channels,
                  const std::uint8_t* data);

