#include "image_io.h"

#include <stdexcept>

#include "stb_image.h"
#include "stb_image_write.h"

ImageU8 load_image_u8(const std::string& path, int force_channels) {
  int w = 0, h = 0, c = 0;
  stbi_uc* data = stbi_load(path.c_str(), &w, &h, &c, force_channels);
  if (!data) {
    throw std::runtime_error("stbi_load failed for: " + path);
  }

  ImageU8 img;
  img.width = w;
  img.height = h;
  img.channels = (force_channels != 0) ? force_channels : c;
  img.pixels.assign(data, data + (static_cast<std::size_t>(w) * h * img.channels));
  stbi_image_free(data);
  return img;
}

void write_png_u8(const std::string& path,
                  int width,
                  int height,
                  int channels,
                  const std::uint8_t* data) {
  const int stride = width * channels;
  const int ok = stbi_write_png(path.c_str(), width, height, channels, data, stride);
  if (ok == 0) {
    throw std::runtime_error("stbi_write_png failed for: " + path);
  }
}

