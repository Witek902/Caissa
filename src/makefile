.DELETE_ON_ERROR:
.DEFAULT_GOAL := ob

EXE                = caissa
VERSION            := $(strip $(file < ../version.txt))
EXE_NAME           = $(EXE)-$(VERSION)
NET_VERSION        = eval-tipp-1-95B-permuted
DEFAULT_EVALFILE   = ../data/neuralNets/$(NET_VERSION).pnn
EVALFILE           = $(DEFAULT_EVALFILE)
NET_DOWNLOAD_URL   = https://github.com/Witek902/Caissa-Nets/releases/download/$(NET_VERSION)/$(NET_VERSION).pnn
NET_TMP            = $(DEFAULT_EVALFILE).tmp
# IPv4 + HTTP/1.1: a broken IPv6 route stalls the connect, and old HTTP/2 stacks
# hit "stream not closed cleanly (PROTOCOL_ERROR)" on the GitHub CDN
NET_CURL           = curl -fsS -L -4 --http1.1 --retry 3 --retry-delay 2 --connect-timeout 15 -o $(NET_TMP) $(NET_DOWNLOAD_URL)
NET_CURL_ANY       = curl -fsS -L --retry 3 --retry-delay 2 --connect-timeout 15 -o $(NET_TMP) $(NET_DOWNLOAD_URL)
NET_WGET           = wget -q -O $(NET_TMP) $(NET_DOWNLOAD_URL)
CC                 = g++
SRC                = $(wildcard backend/*.cpp) $(wildcard frontend/*.cpp) backend/syzygy/tbprobe.cpp
OBJ                = $(SRC:.cpp=.o)

ifeq ($(OS), Windows_NT)
	EXT = .exe
else
	EXT = 
endif

WFLAGS = -Wall -Wno-unused-function -Wno-switch -Wno-attributes -Wno-missing-field-initializers -Wno-multichar
FLAGS = $(WFLAGS) -g1 -flto -flto-partition=one -std=c++20 -O3 -fno-rtti -fno-exceptions -fomit-frame-pointer -fno-math-errno -fno-trapping-math -fno-stack-protector
LIBS =

ifeq ($(EXT), .exe)
	FLAGS += -static -static-libgcc -static-libstdc++
	LIBS += -pthread
else
	LIBS += -lpthread
endif

# NUMA-aware thread pinning and allocation on Linux, needs libnuma-dev: make <target> NUMA=1
ifeq ($(NUMA),1)
	FLAGS += -DUSE_LIBNUMA
	LIBS += -lnuma
endif

ifneq ($(findstring g++, $(CC)),)
	# no loop peeling (and no tracer with a profile): the code they duplicate slows the build down
	FLAGS += -fno-peel-loops
	# without a profile, the blocks GCC guesses as cold (and moves to a separate section) still run often
	FLAGS += -fno-reorder-blocks-and-partition
	# small loops stay inline instead of becoming memset/memcpy calls
	FLAGS += -fno-tree-loop-distribute-patterns
	PGO_DIR = "pgo"
	# the counters are inserted when each file is compiled, so the instrumented link may use parallel partitions;
	# the profile run is single-threaded, so plain counter increments (not the atomic ones -pthread implies) are exact
	PGO_GENERATE = -fprofile-generate=$(PGO_DIR) -fprofile-update=single -flto=auto -flto-partition=balanced
	PGO_USE      = -fprofile-use=$(PGO_DIR) -fno-tracer -freorder-blocks-and-partition
else ifneq ($(findstring clang++, $(CC)),)
	PGO_MERGE    = llvm-profdata merge -output=caissa.profdata *.profraw
	PGO_GENERATE = -fprofile-instr-generate
	PGO_USE      = -fprofile-instr-use=caissa.profdata
endif

# set by the pgo targets for their two sub-builds
ifeq ($(PGO_STEP),generate)
	PGOFLAGS = $(PGO_GENERATE)
else ifeq ($(PGO_STEP),use)
	PGOFLAGS = $(PGO_USE)
endif

# the pgo sub-builds compile the objects in parallel even when make was started without -j
ifdef NUMBER_OF_PROCESSORS
	NPROC = $(NUMBER_OF_PROCESSORS)
else
	NPROC = $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
endif
PGO_JOBS = $(if $(filter -j%,$(MAKEFLAGS)),,-j$(NPROC))

# Try to detect windows environment by seeing
# whether the shell filters out " or not.
ifeq ($(shell echo "test"), "test")
	BENCH = $(EXE)$(EXT) bench 16 > nul 2>&1
	CLEAN = rmdir /s /q $(PGO_DIR)
	CLEAN_OBJS = del /s /q $(subst /,\,$(OBJ))
	MKDIR_NET_DIR = if not exist $(subst /,\,$(dir $(DEFAULT_EVALFILE))) mkdir $(subst /,\,$(dir $(DEFAULT_EVALFILE)))
	MOVE_NET = move /y $(subst /,\,$(NET_TMP)) $(subst /,\,$(DEFAULT_EVALFILE)) > nul
else
	BENCH = ./$(EXE) bench 16 > /dev/null 2>&1
	CLEAN = $(RM) -rf $(PGO_DIR)
	CLEAN_OBJS = $(RM) -f $(OBJ)
	MKDIR_NET_DIR = mkdir -p $(dir $(DEFAULT_EVALFILE))
	MOVE_NET = mv -f $(NET_TMP) $(DEFAULT_EVALFILE)
endif

COMMONFLAGS   = $(FLAGS) $(LIBS) -DCONFIGURATION_FINAL -DNDEBUG -DCAISSA_VERSION=\"$(VERSION)\" -DCAISSA_EVALFILE=\"$(EVALFILE)\"

SSE2FLAGS     = $(COMMONFLAGS) -DUSE_SSE -DUSE_SSE2
SSE4FLAGS     = $(SSE2FLAGS) -DUSE_SSE4 -DUSE_POPCNT
AVX2FLAGS     = $(SSE4FLAGS) -DUSE_AVX2
AVX2VNNIFLAGS = $(AVX2FLAGS) -mavxvnni -DUSE_VNNI
BMI2FLAGS     = $(AVX2FLAGS) -DUSE_BMI2
AVX512FLAGS   = $(BMI2FLAGS) -mavx512f -mavx512bw -mavx512dq -DUSE_AVX512
AVX512ICLFLAGS = $(AVX512FLAGS) -DUSE_VNNI -DUSE_VBMI2
NEONFLAGS     = $(COMMONFLAGS) -DUSE_ARM_NEON

# Native build: ask the compiler which ISA extensions -march=native enables on this host,
# so the feature defines match the CPU instead of being pinned to a fixed baseline.
ifeq ($(shell echo "test"), "test")
	NATIVE_MACROS := $(shell echo. | $(CC) -march=native -dM -E -x c++ - 2>nul)
else
	NATIVE_MACROS := $(shell $(CC) -march=native -dM -E -x c++ /dev/null 2>/dev/null)
endif

has-native = $(if $(findstring $(1),$(NATIVE_MACROS)),$(2))

ifeq ($(strip $(NATIVE_MACROS)),)
	# probe failed - fall back to the portable AVX2 baseline
	NATIVEFLAGS = $(AVX2FLAGS) -march=native -mtune=native
else ifneq ($(findstring __aarch64__,$(NATIVE_MACROS)),)
	NATIVEFLAGS = $(COMMONFLAGS) -march=native -mtune=native \
	              $(call has-native,__ARM_NEON,-DUSE_ARM_NEON)
else
	NATIVE_AVX512 := $(call has-native,__AVX512DQ__,$(call has-native,__AVX512BW__,yes))
	# AVX-512 builds use the EVEX forms of VNNI and VBMI2, which also need AVX512VL
	NATIVE_AVX512FLAGS = -DUSE_AVX512 \
	              $(call has-native,__AVX512VL__,$(call has-native,__AVX512VNNI__,-DUSE_VNNI)) \
	              $(call has-native,__AVX512VL__,$(call has-native,__AVX512VBMI2__,-DUSE_VBMI2))
	NATIVEFLAGS = $(COMMONFLAGS) -march=native -mtune=native -DUSE_SSE -DUSE_SSE2 \
	              $(call has-native,__SSE4_1__,-DUSE_SSE4) \
	              $(call has-native,__POPCNT__,-DUSE_POPCNT) \
	              $(call has-native,__AVX__,-DUSE_AVX) \
	              $(call has-native,__AVX2__,-DUSE_AVX2) \
	              $(call has-native,__BMI2__,-DUSE_BMI2) \
	              $(if $(NATIVE_AVX512),$(NATIVE_AVX512FLAGS),$(call has-native,__AVXVNNI__,-DUSE_VNNI))
endif

# ARCH (set by the fixed-target pgo builds) selects the flags of the object builds, native by default
ARCHFLAGS_bmi2      = -march=core-avx2 $(BMI2FLAGS)
ARCHFLAGS_avx2      = -march=core-avx2 $(AVX2FLAGS)
ARCHFLAGS_avx512    = -march=skylake-avx512 $(AVX512FLAGS)
ARCHFLAGS_avx512icl = -march=icelake-client $(AVX512ICLFLAGS)
ifdef ARCH
	BUILDFLAGS = $(ARCHFLAGS_$(ARCH))
else
	BUILDFLAGS = $(NATIVEFLAGS)
endif

%.o: %.cpp
	$(CC) $(BUILDFLAGS) $(PGOFLAGS) -c $< -o $@
%.o: %.c
	$(CC) $(BUILDFLAGS) $(PGOFLAGS) -c $< -o $@

# Evaluate.cpp embeds the net via INCBIN, so it must not be compiled before the download completes
backend/Evaluate.o: $(EVALFILE)

# for OpenBench
ob: $(EVALFILE) $(OBJ)
	$(CC) $(OBJ) $(BUILDFLAGS) $(PGOFLAGS) -o $(EXE)$(EXT)
	$(CLEAN_OBJS)

# download the default net file if not present (needed for embedding via INCBIN)
# pass EVALFILE=<path> to build against a local net instead, with no network access
# written via a temporary file, so an interrupted transfer never looks like a complete net
$(DEFAULT_EVALFILE):
	@echo Downloading neural network $(notdir $@) from $(NET_DOWNLOAD_URL)...
	@$(MKDIR_NET_DIR)
	@$(NET_CURL) || $(NET_CURL_ANY) || $(NET_WGET)
	@$(MOVE_NET)
	@echo Download complete: $@

bmi2: $(EVALFILE)
	$(CC) $(SRC) -march=core-avx2 $(BMI2FLAGS) -o $(EXE_NAME)-x64-bmi2$(EXT)
avx2: $(EVALFILE)
	$(CC) $(SRC) -march=core-avx2 $(AVX2FLAGS) -o $(EXE_NAME)-x64-avx2$(EXT)
avx2-vnni: $(EVALFILE)
	$(CC) $(SRC) -march=core-avx2 $(AVX2VNNIFLAGS) -o $(EXE_NAME)-x64-avx2-vnni$(EXT)
sse4: $(EVALFILE)
	$(CC) $(SRC) -march=core2 $(SSE4FLAGS) -o $(EXE_NAME)-x64-sse4-popcnt$(EXT)
sse2: $(EVALFILE)
	$(CC) $(SRC) -march=core2 $(SSE2FLAGS) -o $(EXE_NAME)-x64-sse2$(EXT)
avx512: $(EVALFILE)
	$(CC) $(SRC) -march=skylake-avx512 $(AVX512FLAGS) -o $(EXE_NAME)-x64-avx512$(EXT)
avx512icl: $(EVALFILE)
	$(CC) $(SRC) -march=icelake-client $(AVX512ICLFLAGS) -o $(EXE_NAME)-x64-avx512icl$(EXT)
legacy: $(EVALFILE)
	$(CC) $(SRC) -march=core2 $(SSE2FLAGS) -o $(EXE_NAME)-x64-legacy$(EXT)
neon: $(EVALFILE)
	$(CC) $(SRC) -march=armv8-a+simd $(NEONFLAGS) -o $(EXE_NAME)-aarch64-neon$(EXT)

# Profile-guided optimization builds
# native build like ob; phony because the profile directory has the same name
.PHONY: pgo
pgo: $(EVALFILE)
	$(MAKE) $(PGO_JOBS) ob PGO_STEP=generate
	$(BENCH)
	$(PGO_MERGE)
	$(MAKE) $(PGO_JOBS) ob PGO_STEP=use
	$(CLEAN)
.PHONY: bmi2_pgo avx2_pgo avx512_pgo avx512icl_pgo
bmi2_pgo avx2_pgo avx512_pgo avx512icl_pgo: $(EVALFILE)
	$(MAKE) $(PGO_JOBS) ob ARCH=$(@:_pgo=) PGO_STEP=generate
	$(BENCH)
	$(PGO_MERGE)
	$(MAKE) $(PGO_JOBS) ob ARCH=$(@:_pgo=) PGO_STEP=use
	$(CLEAN)

release:
	make -j sse2 sse4 avx2 bmi2 avx512 avx512icl
