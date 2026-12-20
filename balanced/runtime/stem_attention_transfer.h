// Four stem projections and one source attention step per frequency band.
// Keep both state banks available until the current output has been emitted.
#pragma once

#include "hop_transfer.h"

namespace stemgenrt {
namespace stem_attention {

class Transfer : private live::Transfer {
  using Core = live::Transfer;
  static constexpr int stems=4, key=4, value=8, token=2*key+value, width=24, bands=32;
  static constexpr int extra = (2*(192+160+192)+3)*token
                               + stems*(width+4+1)*token + (stems*value+1)*width;
  std::array<float,extra> weights_;
  bool local_;

 public:
  using Core::step;
  using Core::added_delay;
  using Core::inputs;
  using Core::outputs;
  using Core::state_size;
  using Core::State;
  using Core::state;
  using Core::restore;
  using Core::clear;
  using Core::inline_alignment;
  using Core::inline_delay;
  using Core::emit_inline;
  static constexpr int parameter_count = Core::parameter_count + extra;
  static constexpr int blob_size = Core::blob_size + extra;
  using Blob = std::array<float,blob_size>;
  using Triplet = std::array<const float*,3>;

  // Load off the audio thread and check the export receipt separately.
  static Blob read(std::istream& source) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr char tag[] = "SGRT-STEM-ATTENTION-1\n";
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
      throw std::runtime_error("A little-endian host is required");
    char header[sizeof(tag)-1];
    Blob data;
    if (!source.read(header, sizeof(header)) || std::memcmp(header, tag, sizeof(header)) ||
        !source.read(reinterpret_cast<char*>(data.data()), blob_size * sizeof(float)) ||
        source.peek() != std::char_traits<char>::eof() || source.bad())
      throw std::runtime_error("Invalid stem attention transfer file");
    return data;
  }

 private:
  static Core::Blob core(const Blob& data) {
    Core::Blob base;
    std::copy_n(data.data()+extra, Core::blob_size, base.begin());
    if (base.back()!=0.f && base.back()!=1.f && base.back()!=2.f)
      throw std::invalid_argument("Unknown attention mode");
    // Only Strict tightens the power bound. All three use the pending tails.
    base.back() = base.back()==2.f ? 0.f : 1.f;
    return base;
  }

  // Each source contributes its own projections. The fourth source is
  // the residual already available in the shared spectral analysis.
  template<int in, int out>
  static const float* affine(const float* weight, const float* features, float* result) noexcept {
    std::copy_n(weight+in*out, out, result);
    for (int i=0; i<in; ++i,weight+=out) {
      const float x = features[i];
      for (int j=0; j<out; ++j) result[j] += x * weight[j];
    }
    return weight+out;
  }

  template<int size>
  static const float* worker(const float* weight, const float* previous,
                             const float* current, float* result) noexcept {
    alignas(64) float input[2*size];
    for (int i=0; i<size; ++i) {
      input[i] = current[i];
      input[i+size] = current[i]-previous[i];
    }
    return affine<2*size,token>(weight,input,result);
  }

  static void normalize(float* x) noexcept {
    float norm = 0.f;
    for (int j=0; j<key; ++j) norm += x[j]*x[j];
    const float scale = 1.f / std::sqrt(1.f+norm/key);
    for (int j=0; j<key; ++j) x[j] *= scale;
  }

  // Normalize only across sources in the same band at the current call.
  // exp(0) in the denominator represents a separate zero-valued option.
  void compare(const float rows[][token], float* result) const noexcept {
    for (int i=0; i<stems; ++i) {
      float mass[stems],sum=1.f;
      for (int j=0; j<stems; ++j) {
        float score = 0.f;
        for (int d=0; d<key; ++d) score += rows[i][d]*rows[j][key+d];
        // The norms bound the scaled logits by two in magnitude.
        mass[j] = local_ && i!=j ? 0.f : std::exp(.5f*score);
        sum += mass[j];
      }
      for (int v=0; v<value; ++v) {
        float mixed = 0.f;
        for (int j=0; j<stems; ++j) mixed += mass[j]*rows[j][2*key+v];
        result[i*value+v] = rows[i][2*key+v]+mixed/sum;
      }
    }
  }

  void attend(const Triplet& previous, const Triplet& current,
              const float* features, float* hidden, const float* local_cues) const noexcept {
    alignas(64) float summary[3][token];
    const float* weights = weights_.data();
    weights = worker<192>(weights,previous[0],current[0],summary[0]);
    weights = worker<160>(weights,previous[1],current[1],summary[1]);
    weights = worker<192>(weights,previous[2],current[2],summary[2]);
    for (int band=0; band<bands; ++band,features+=32,hidden+=width) {
      alignas(64) float rows[stems][token],input[width+4];
      std::copy_n(hidden,width,input);
      const float* head = weights;
      for (int i=0; i<stems; ++i) {
        input[width+0] = features[i];
        input[width+1] = features[4+i];
        input[width+2] = features[8+i];
        input[width+3] = features[24+i];
        head = affine<width+4,token>(head,input,rows[i]);
        if (i<3) {
          for (int j=0; j<token; ++j) {
            const float x = summary[i][j];
            rows[i][j] += local_cues ? x+local_cues[(i*bands+band)*token+j] : x;
          }
        }
        normalize(rows[i]);
        normalize(rows[i]+key);
        for (int j=2*key; j<token; ++j) rows[i][j] = std::tanh(rows[i][j]);
      }
      alignas(64) float messages[stems*value],change[width];
      compare(rows,messages);
      affine<stems*value,width>(head,messages,change);
      for (int j=0; j<width; ++j) hidden[j] += std::tanh(change[j]);
    }
  }

 public:
  explicit Transfer(const Blob& data) : Core(core(data)), local_(data.back()==0.f) {
    std::copy_n(data.begin(), extra, weights_.begin());
    for (float v : weights_)
      if (!std::isfinite(v)) throw std::invalid_argument("Invalid attention projection");
  }

  // Synthesis coordinates for reference comparisons. Use process_inline for playback.
  // Optional local cues use worker, band and message order with shape 3 by 32 by 16.
  void process_reference(const float* dry, const float* audio, const Triplet& stems_in, const Triplet& tails,
                         const Triplet& previous, const Triplet& current, float* output,
                         const float* local_cues=nullptr) noexcept {
    with_updates(dry,audio,stems_in,tails,output,nullptr,
                 [](const auto&, const auto&, const auto&, float, const auto&) noexcept
                     -> const float* { return nullptr; },
                 [this,&previous,&current,local_cues](const float* f, float* h) noexcept {
                   attend(previous,current,f,h,local_cues);
                 });
  }

  // Each pointer triple is ordered Drums, Bass, Vocals. Read states 2,
  // 7, 11 at their final layers in both banks. Do not shift the result.
  void process_inline(const float* dry, const float* audio, const Triplet& stems_in, const Triplet& tails,
                      const float* drum_wave, const Triplet& previous, const Triplet& current,
                      float* output) noexcept {
    process_reference(dry,audio,stems_in,tails,previous,current,output);
    emit_inline(audio,tails,drum_wave,output);
  }
};

}  // namespace stem_attention
}  // namespace stemgenrt
