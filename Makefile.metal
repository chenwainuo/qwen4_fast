# Zero-Python native Apple Silicon (arm64) Metal 3.1 build for qwen4_fast_metal
CXX      := clang++
CXXFLAGS := -arch arm64 -O3 -std=c++17 -fobjc-arc -Wall -Wno-unused-function
LDFLAGS  := -arch arm64 -framework Metal -framework Foundation

TARGET   := qwen4_fast_metal
EMBED_H  := csrc/metal/shaders_embedded.hpp
SHADERS  := csrc/metal/ggml_iq_tables_metal.h csrc/metal/kernels_iq.metal

.PHONY: all clean

all: $(TARGET)

$(EMBED_H): $(SHADERS)
	@echo "[GEN] $@"
	@{ \
	  printf '#pragma once\nstatic const char* QWEN4_METAL_SHADER_SRC = R"METAL_SRC(\n'; \
	  cat csrc/metal/kernels_iq.metal | awk '/^#include "ggml_iq_tables_metal.h"$$/{system("cat csrc/metal/ggml_iq_tables_metal.h"); next} {print}'; \
	  printf ')METAL_SRC";\n'; \
	} > $@

$(TARGET): csrc/metal/engine_metal.mm csrc/metal/nvme_store.hpp csrc/model_format_iq.hpp csrc/cli_prompts.hpp csrc/ple_table_iq.hpp $(EMBED_H)
	@echo "[CXX] $@"
	$(CXX) $(CXXFLAGS) csrc/metal/engine_metal.mm $(LDFLAGS) -o $@

clean:
	rm -f $(TARGET) $(EMBED_H)
