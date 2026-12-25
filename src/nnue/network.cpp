/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "network.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <new>
#include <optional>
#include <string>
#include <tuple>
#include <vector>
#include <filesystem>

#define INCBIN_SILENCE_BITCODE_WARNING
#include "../incbin/incbin.h"

#include "../evaluate.h"
#include "../misc.h"
#include "../position.h"
#include "../types.h"
#include "nnue_architecture.h"
#include "nnue_common.h"
#include "nnue_misc.h"
#include "nnz_helper.h"

// Macro to embed the default efficiently updatable neural network (NNUE) file
// data in the engine binary (using incbin.h, by Dale Weiler).
// This macro invocation will declare the following three variables
//     const unsigned char        gEmbeddedNNUEData[];  // a pointer to the embedded data
//     const unsigned char *const gEmbeddedNNUEEnd;     // a marker to the end
//     const unsigned int         gEmbeddedNNUESize;    // the size of the embedded file
// and the others the same with NNUE2 to NNUE4. The first one has to stay the first in the file:
// universal/patch_x86_slice.sh looks for its first bytes, which are the same in most of the others.
// Note that this does not work in Microsoft Visual Studio.
#if !defined(UNIVERSAL_BINARY) && !defined(_MSC_VER) && !defined(NNUE_EMBEDDING_OFF)
INCBIN(EmbeddedNNUE, EvalFileDefaultName);
INCBIN(EmbeddedNNUE2, EvalFileDefaultName2);
INCBIN(EmbeddedNNUE3, EvalFileDefaultName3);
INCBIN(EmbeddedNNUE4, EvalFileDefaultName4);
#elif defined(UNIVERSAL_BINARY_MACOS_X86_SLICE)
// Determined at runtime, see universal/nnue_embed.cpp
extern const unsigned char* const gEmbeddedNNUEData;
extern const unsigned int         gEmbeddedNNUESize;
const unsigned char               gEmbeddedNNUE2Data[1] = {0x0};
const unsigned int                gEmbeddedNNUE2Size    = 0;
const unsigned char               gEmbeddedNNUE3Data[1] = {0x0};
const unsigned int                gEmbeddedNNUE3Size    = 0;
const unsigned char               gEmbeddedNNUE4Data[1] = {0x0};
const unsigned int                gEmbeddedNNUE4Size    = 0;
#elif defined(UNIVERSAL_BINARY)
extern const unsigned char gEmbeddedNNUEData[];
extern const unsigned int  gEmbeddedNNUESize;
extern const unsigned char gEmbeddedNNUE2Data[];
extern const unsigned int  gEmbeddedNNUE2Size;
extern const unsigned char gEmbeddedNNUE3Data[];
extern const unsigned int  gEmbeddedNNUE3Size;
extern const unsigned char gEmbeddedNNUE4Data[];
extern const unsigned int  gEmbeddedNNUE4Size;
#else
const unsigned char gEmbeddedNNUEData[1]  = {0x0};
const unsigned int  gEmbeddedNNUESize     = 1;
const unsigned char gEmbeddedNNUE2Data[1] = {0x0};
const unsigned int  gEmbeddedNNUE2Size    = 1;
const unsigned char gEmbeddedNNUE3Data[1] = {0x0};
const unsigned int  gEmbeddedNNUE3Size    = 1;
const unsigned char gEmbeddedNNUE4Data[1] = {0x0};
const unsigned int  gEmbeddedNNUE4Size    = 1;
#endif


namespace Stockfish::Eval::NNUE {

namespace fs = std::filesystem;

namespace Detail {

// Read evaluation function parameters
template<typename T>
bool read_parameters(std::istream& stream, T& reference) {

    u32 header;
    header = read_little_endian<u32>(stream);
    if (!stream || header != T::get_hash_value())
        return false;
    return reference.read_parameters(stream);
}

}  // namespace Detail

void Network::export_embedded(const std::optional<fs::path>& filename) {
    if (has_embedded() && gEmbeddedNNUESize)
    {
        const auto    actualFilename = filename.value_or(EvalFileDefaultName);
        std::ofstream stream(actualFilename, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(gEmbeddedNNUEData),
                     std::streamsize(gEmbeddedNNUESize));
        stream.close();

        sync_cout << (stream ? "Network saved successfully to " + actualFilename.string()
                             : "Failed to export a net")
                  << sync_endl;
        return;
    }

    sync_cout << "No embedded network to export" << sync_endl;
}

void Network::load(const fs::path& rootDirectory, fs::path evalfilePath, EvalFile& evalFile) {
#if defined(DEFAULT_NNUE_DIRECTORY)
    std::vector<fs::path> dirs = {fs::path{}, rootDirectory,
                                  fs::path(stringify(DEFAULT_NNUE_DIRECTORY))};
#else
    std::vector<fs::path> dirs = {fs::path{}, rootDirectory};
#endif

    if (evalfilePath.empty())
        evalfilePath = evalFile.defaultName;

    if (evalFile.current != evalfilePath)
        load_internal(evalfilePath, evalFile);

    for (const auto& directory : dirs)
        if (evalFile.current != evalfilePath)
            load_external(directory, evalfilePath, evalFile);
}

int Network::layer_stack(const Position& pos) const { return layerStackIndex[pos.net_stack()]; }

Value Network::evaluate(const Position&    pos,
                        AccumulatorStack&  accumulatorStack,
                        AccumulatorCaches& cache) const {

    auto& [features, nnzInfo] = accumulatorStack.transformed;

    static_assert(sizeof(features) == FeatureTransformer::BufferSize);
    new (&nnzInfo) NNZInfo<L1>;

    const int bucket = layer_stack(pos);

    featureTransformer.transform(pos, accumulatorStack, cache, features, nnzInfo);
    const auto positional = network[bucket].propagate(features, nnzInfo);
    return static_cast<Value>(positional);
}


void Network::verify(const std::function<void(std::string_view)>& f,
                     const EvalFile&                              evalFile,
                     fs::path                                     evalfilePath) const {
    if (evalfilePath.empty())
        evalfilePath = evalFile.defaultName;

    if (evalFile.current != evalfilePath)
    {
        if (f)
        {
            std::string msg1 =
              "Network evaluation parameters compatible with the engine must be available.";
            std::string msg2 =
              "The network file " + evalfilePath.string() + " was not loaded successfully.";
            std::string msg3 = "The UCI option " + evalFile.option
                             + " might need to specify the full path, "
                               "including the directory name, to the network file.";
            std::string msg4 = "The default net can be downloaded from: "
                               "https://tests.stockfishchess.org/api/nn/"
                             + std::string(evalFile.defaultName);
            std::string msg5 = "The engine will be terminated now.";

            std::string msg = "ERROR: " + msg1 + '\n' + "ERROR: " + msg2 + '\n' + "ERROR: " + msg3
                            + '\n' + "ERROR: " + msg4 + '\n' + "ERROR: " + msg5 + '\n';

            f(msg);
        }

        exit(EXIT_FAILURE);
    }

    if (f)
    {
        usize size = sizeof(featureTransformer) + sizeof(NetworkArchitecture) * storedLayerStacks;
        f("NNUE evaluation using " + evalfilePath.string() + " ("
          + std::to_string(size / (1024 * 1024)) + "MiB, ("
          + std::to_string(featureTransformer.InputDimensions) + ", "
          + std::to_string(network[0].TransformedFeatureDimensions) + ", "
          + std::to_string(network[0].FC_0_OUTPUTS) + ", " + std::to_string(network[0].FC_1_OUTPUTS)
          + ", 1))");
    }
}


NnueEvalTrace Network::trace_evaluate(const Position&    pos,
                                      AccumulatorStack&  accumulatorStack,
                                      AccumulatorCaches& cache) const {

    constexpr u64 alignment = CacheLineSize;

    alignas(alignment) TransformedFeatureType transformedFeatures[FeatureTransformer::BufferSize];

    ASSERT_ALIGNED(transformedFeatures, alignment);

    const int bucket = layer_stack(pos);

    NnueEvalTrace t{};
    t.correctBucket = bucket;
    t.layerStacks   = storedLayerStacks;

    NNZInfo<L1> nnzInfo;
    featureTransformer.transform(pos, accumulatorStack, cache, transformedFeatures, nnzInfo);

    for (IndexType b = 0; b < storedLayerStacks; ++b)
    {
        const auto positional = network[b].propagate(transformedFeatures, nnzInfo);
        t.positional[b]       = static_cast<Value>(positional);
    }

    return t;
}


void Network::load_external(const fs::path& dir, const fs::path& evalfilePath, EvalFile& evalFile) {
    std::ifstream stream(dir / evalfilePath, std::ios::binary);

    if (load(stream))
        evalFile.current = evalfilePath;
}


// Loads one of the embedded networks if evalfilePath is the name of one
void Network::load_internal(const fs::path& evalfilePath, EvalFile& evalFile) {
    // C++ way to prepare a buffer for a memory stream
    class MemoryBuffer: public std::basic_streambuf<char> {
       public:
        MemoryBuffer(char* p, usize n) {
            setg(p, p, p + n);
            setp(p, p + n);
        }
    };

#ifdef UNIVERSAL_BINARY_MACOS_X86_SLICE
    if (gEmbeddedNNUEData == nullptr)  // failed embedded load
        return;
#endif

    const std::tuple<const char*, const unsigned char*, unsigned int> embedded[] = {
      {EvalFileDefaultName, gEmbeddedNNUEData, gEmbeddedNNUESize},
      {EvalFileDefaultName2, gEmbeddedNNUE2Data, gEmbeddedNNUE2Size},
      {EvalFileDefaultName3, gEmbeddedNNUE3Data, gEmbeddedNNUE3Size},
      {EvalFileDefaultName4, gEmbeddedNNUE4Data, gEmbeddedNNUE4Size}};

    for (const auto& [name, data, size] : embedded)
        if (evalfilePath == name)
        {
            MemoryBuffer buffer(const_cast<char*>(reinterpret_cast<const char*>(data)),
                                usize(size));
            std::istream stream(&buffer);

            if (load(stream))
                evalFile.current = evalfilePath;
            return;
        }
}


void Network::initialize() { initialized = true; }


bool Network::load(std::istream& stream) {
    initialize();

    return read_parameters(stream);
}


usize Network::get_content_hash() const {
    if (!initialized)
        return 0;

    usize h = 0;
    hash_combine(h, featureTransformer);
    for (const u16 f : layerStackFallback)
        hash_combine(h, f);
    for (usize i = 0; i < storedLayerStacks; ++i)
        hash_combine(h, network[i]);
    return h;
}

usize Network::get_layout_hash() {
    usize h = FeatureTransformer::get_layout_hash();
    hash_combine(h, NetworkArchitecture::get_layout_hash());
    hash_combine(h, sizeof(Network));
    return h;
}

// Read network header. It also holds a text description of the net, which the
// engine does not use, so the description is skipped.
bool Network::read_header(std::istream& stream, u32* hashValue) const {
    u32 version, size;

    version    = read_little_endian<u32>(stream);
    *hashValue = read_little_endian<u32>(stream);
    size       = read_little_endian<u32>(stream);
    if (!stream || version != Version)
        return false;

    // Skip the net description
    stream.ignore(size);
    return stream.good();
}


bool Network::read_parameters(std::istream& stream) {
    u32 hashValue;
    if (!read_header(stream, &hashValue))
        return false;
    if (hashValue != Network::hash)
        return false;
    if (read_little_endian<u32>(stream) != LayerStackTableHash
        || read_little_endian<u32>(stream) != RawLayerStacks)
        return false;
    storedLayerStacks = read_little_endian<u32>(stream);
    if (storedLayerStacks == 0 || storedLayerStacks > LayerStacks)
        return false;
    for (u16& f : layerStackFallback)
        if ((f = read_little_endian<u16>(stream)) >= RawLayerStacks)
            return false;
    IndexType stored = 0;
    for (IndexType s = 0; s < RawLayerStacks; ++s)
        if (layerStackFallback[s] == s)
            layerStackIndex[s] = u16(stored++);
    if (stored != storedLayerStacks)
        return false;
    for (IndexType s = 0; s < RawLayerStacks; ++s)
    {
        const u16 f = layerStackFallback[s];
        if (layerStackFallback[f] != f)
            return false;
        layerStackIndex[s] = layerStackIndex[f];
    }
    if (!Detail::read_parameters(stream, featureTransformer))
        return false;
    for (usize i = 0; i < storedLayerStacks; ++i)
        if (!Detail::read_parameters(stream, network[i]))
            return false;
    return stream && stream.peek() == std::ios::traits_type::eof();
}

}  // namespace Stockfish::Eval::NNUE
