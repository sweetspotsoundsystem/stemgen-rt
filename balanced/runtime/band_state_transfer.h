// Reuse the final local states already produced on each live call.
#pragma once
#include "stem_attention_transfer.h"

namespace stemgenrt {
namespace band_state {

class Transfer : private stem_attention::Transfer {
  using Core = stem_attention::Transfer;
  static constexpr int groups=32, channels=16;
  static constexpr int extra=(96+80+96)*channels;
  std::array<float,extra> local_weights_;
  int shift_;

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
  using Core::Triplet;
  static constexpr int parameter_count = Core::parameter_count + extra;
  static constexpr int blob_size = Core::blob_size + extra;
  using Blob = std::array<float,blob_size>;

  static Blob read(std::istream& source) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    constexpr char tag[] = "SGRT-BAND-STATE-1\n";
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
      throw std::runtime_error("A little-endian host is required");
    char header[sizeof(tag)-1];
    Blob data;
    if (!source.read(header,sizeof(header)) || std::memcmp(header,tag,sizeof(header)) ||
        !source.read(reinterpret_cast<char*>(data.data()),blob_size*sizeof(float)) ||
        source.peek() != std::char_traits<char>::eof() || source.bad())
      throw std::runtime_error("Invalid band state transfer file");
    return data;
  }

 private:
  static Core::Blob core(const Blob& data) {
    Core::Blob result;
    std::copy_n(data.data()+extra,Core::blob_size,result.begin());
    if (result.back()==0.f) result.back()=1.f;  // Full source attention in all arms.
    return result;
  }

  template<int N>
  using Matrix = std::array<std::array<float,N>,groups>;
  template<int N>
  static constexpr Matrix<N> mapping(const std::array<int,N+1>& edges) {
    Matrix<N> rows{};
    int k=0;
    for (int i=0; i<groups; ++i) {
      const int count=i<8 ? 1 : i<16 ? 3 : i<24 ? 8 : 20;
      int mass=0;
      for (int q=0; q<count; ++q,++k) {
        for (int f=2*k-1; f<=2*k+1; ++f) {
          if (f<0) continue;
          int j=0;
          while (j+1<N && f>=edges[j+1]) ++j;
          int weight=f==2*k ? 2 : 1;
          rows[i][j]+=float(weight);
          mass+=weight;
        }
      }
      for (int j=0; j<N; ++j) rows[i][j]/=float(mass);
    }
    return rows;
  }

  template<int N,int W>
  const float* project(const float* w, const float* x, const Matrix<N>& route, float* out) const noexcept {
    alignas(64) float projected[N][channels]{};
    for (int j=0; j<N; ++j)
      for (int i=0; i<W; ++i) {
        const float v=x[j*W+i];
        for (int c=0; c<channels; ++c) projected[j][c]+=v*w[i*channels+c];
      }
    for (int i=0; i<groups; ++i,out+=channels) {
      const auto& row=route[(i+shift_)%groups];
      std::fill_n(out,channels,0.f);
      for (int j=0; j<N; ++j) {
        const float gain=row[j];
        if (gain>0.f)
          for (int c=0; c<channels; ++c) out[c]+=gain*projected[j][c];
      }
    }
    return w+W*channels;
  }

 public:
  explicit Transfer(const Blob& data) : Core(core(data)), shift_(data.back()==0.f ? 16 : 0) {
    std::copy_n(data.begin(),extra,local_weights_.begin());
    for (float x : local_weights_)
      if (!std::isfinite(x)) throw std::invalid_argument("Invalid local projection weight");
  }

  void process_reference(const float* dry, const float* audio, const Triplet& stems_in, const Triplet& tails,
                         const Triplet& previous, const Triplet& current, const Triplet& local,
                         float* output) noexcept {
    static constexpr auto regular=mapping<20>({0,4,8,12,16,20,24,32,40,48,64,80,96,128,160,192,
                                              240,288,352,416,513});
    static constexpr auto narrow=mapping<17>({0,1,2,3,4,6,8,12,16,24,32,48,64,96,160,256,384,513});
    alignas(64) float cues[3*groups*channels];
    const float* w=project<20,96>(local_weights_.data(),local[0],regular,cues);
    w=project<17,80>(w,local[1],narrow,cues+groups*channels);
    project<20,96>(w,local[2],regular,cues+2*groups*channels);
    Core::process_reference(dry,audio,stems_in,tails,previous,current,output,cues);
  }

  // Previous and current are global states 2, 7, 11. Local is the last
  // layer of current states 1, 6 and 10 in band-major order.
  void process_inline(const float* dry, const float* audio, const Triplet& stems_in, const Triplet& tails,
                      const float* drum_wave, const Triplet& previous, const Triplet& current,
                      const Triplet& local, float* output) noexcept {
    process_reference(dry,audio,stems_in,tails,previous,current,local,output);
    emit_inline(audio,tails,drum_wave,output);
  }
};

}  // namespace band_state
}  // namespace stemgenrt
