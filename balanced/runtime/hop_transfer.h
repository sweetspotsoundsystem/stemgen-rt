// In-call refinement for the three independent 128-sample workers.
// The state stores past data only. No queue, extra hop or second pass.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <istream>
#include <limits>
#include <stdexcept>

namespace stemgenrt {
namespace live {

class Transfer {
 public:
  static constexpr int step = 128;
  static constexpr int added_delay = 0;
  static constexpr int inputs = 2 * step;
  static constexpr int outputs = 4 * inputs;
  static constexpr int state_size = 6656;
  static constexpr int parameter_count = 11280;
  static constexpr int blob_size = parameter_count + 512 + 32 * 3 + 2 * step + 1;

  // The last two state tensors of the single-hop ONNX graph, flattened in order.
  using State = std::array<float, state_size>;
  using Blob = std::array<float, blob_size>;

  // Load the exact file written by hop_remix_export.py off the audio
  // thread. Verify the file's SHA-256 against the export receipt separately.
  static Blob read(std::istream& source) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr char tag[] = "SGRT-LIVE-HOP-1\n";
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
      throw std::runtime_error("A little-endian host is required");
    char header[sizeof(tag) - 1];
    Blob data;
    if (!source.read(header, sizeof(header)) || std::memcmp(header, tag, sizeof(header)) ||
        !source.read(reinterpret_cast<char*>(data.data()), blob_size * sizeof(float)) ||
        source.peek() != std::char_traits<char>::eof() || source.bad())
      throw std::runtime_error("Invalid live transfer file");
    return data;
  }

 private:
  static constexpr int n = 512, bins = n / 2, bands = 32, channels = 24;
  static constexpr int prior_samples = 2 * step;
  static constexpr int history = 8 * prior_samples;
  static_assert(history + 6 * bands * channels == state_size);
  static_assert((33+73+169+49+121+25)*channels == parameter_count);

  // Store the matrices input-major so each input scales a consecutive row.
  Blob blob_;
  State state_{};
  struct Pair {
    double re, im;
  };
  std::array<int, n> reverse_{};
  std::array<Pair, bins> roots_{};
  std::array<Pair, n> work_{};
  std::array<float, bins * 16> spectrum_{};
  std::array<float, bins * 12> change_{};
  std::array<float, bands * 32> features_{};
  std::array<float, bands * channels> first_{}, current_{}, merged_{};
  std::array<float, bands * 24> filter_{};
  std::array<float, inputs> original_{}, proposal_{}, protected_{};
  std::array<float, 3> gate_{};
  std::array<float, outputs> emitted_{}, pending_{};

  const float* window() const noexcept { return blob_.data() + parameter_count; }
  const float* positions() const noexcept { return window() + n; }
  const float* taper() const noexcept { return positions() + bands * 3; }

  static int width(int band) noexcept {
    constexpr int widths[] = {1, 3, 8, 20};
    return widths[band / 8];
  }

  static void slide(float* ptr, int length, const float* newest, int hop) noexcept {
    std::memmove(ptr, ptr + hop, sizeof(float) * (length - hop));
    std::copy_n(newest, hop, ptr + length - hop);
  }

  // Inputs go directly into bit-reversed slots. Pack left and right into the
  // real and imaginary parts so one complex transform covers a stereo pair.
  void transform(bool inverse) noexcept {
    for (int span = 2; span <= n; span *= 2) {
      const int half = span / 2;
      for (int block = 0; block < n; block += span) {
        for (int j = 0; j < half; ++j) {
          const auto w = roots_[j * (n / span)];
          const double s = inverse ? -w.im : w.im;
          const auto x = work_[block + j];
          const auto y = work_[block + j + half];
          const double a = w.re * y.re - s * y.im;
          const double b = w.re * y.im + s * y.re;
          work_[block + j] = {x.re + a, x.im + b};
          work_[block + j + half] = {x.re - a, x.im - b};
        }
      }
    }
  }

  int mode() const noexcept { return static_cast<int>(blob_.back()); }
  const float* divisor() const noexcept { return taper() + step; }

  float spectra() noexcept {
    double p = 0, q = 0;
    for (int i = 0; i < outputs; ++i) {
      p += static_cast<double>(emitted_[i]) * emitted_[i];
      q += static_cast<double>(pending_[i]) * pending_[i];
    }
    const float gain = mode() == 2 ? 0.f :
        static_cast<float>(std::min(1., std::sqrt(p / std::max(q, 1.e-12))));
    for (int source = 0; source < 4; ++source) {
      const float* previous = state_.data() + source * 2 * prior_samples;
      const float* now = emitted_.data() + source * inputs;
      const float* rest = pending_.data() + source * inputs;
      for (int i = 0; i < prior_samples; ++i) {
        const float w = window()[i];
        work_[reverse_[i]] = {previous[i] * w, previous[i + prior_samples] * w};
      }
      for (int i = 0; i < step; ++i) {
        work_[reverse_[2 * step + i]] = {now[i], now[i + step]};
        const float w = window()[3 * step + i];
        work_[reverse_[3 * step + i]] = {(rest[i] * gain) * w, (rest[i + step] * gain) * w};
      }
      transform(false);
      for (int k = 0; k < bins; ++k) {
        const auto x = work_[k], y = work_[(n - k) % n];
        float* p = spectrum_.data() + 16 * k + source * 4;
        p[0] = static_cast<float>(.5 * (x.re + y.re));
        p[1] = static_cast<float>(.5 * (x.im - y.im));
        p[2] = static_cast<float>(.5 * (x.im + y.im));
        p[3] = static_cast<float>(.5 * (y.re - x.re));
      }
    }
    return gain;
  }

  void analyze() noexcept {
    constexpr float eps = 1.e-7f;
    std::array<double, 4> sums{};
    // Each bin contributes four powers, four side powers and six complex
    // pair products. Preserve the channel order of the reference filter.
    int bin = 0;
    for (int g = 0; g < bands; ++g) {
      float* u = features_.data() + 32 * g;
      std::fill_n(u, 20, 0.f);
      const int count = width(g);
      for (int t = 0; t < count; ++t, ++bin) {
        const float* s = spectrum_.data() + 16 * bin;
        int pair = 0;
        for (int i = 0; i < 4; ++i) {
          const float* p = s + 4 * i;
          const float power = p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + p[3]*p[3];
          u[i] += power;
          sums[i] += power;
          const float l = p[0]-p[2], r = p[1]-p[3];
          u[4+i] += .5f * (l*l + r*r);
          for (int j = i+1; j < 4; ++j, ++pair) {
            const float* q = s + 4 * j;
            u[8+pair] += p[0]*q[0] + p[1]*q[1] + p[2]*q[2] + p[3]*q[3];
            u[14+pair] += (p[1]*q[0] - p[0]*q[1]) + (p[3]*q[2] - p[2]*q[3]);
          }
        }
      }
      for (int j = 0; j < 20; ++j) u[j] /= count;
    }
    float level[4], rel[4];
    float all = 0.f;
    for (int j = 0; j < 4; ++j) {
      level[j] = static_cast<float>(sums[j] / bins);
      all += level[j];
    }
    for (int j = 0; j < 4; ++j) {
      rel[j] = std::sqrt(level[j] / (all + eps));
      if (j >= 3) continue;
      const float other = std::max(0.f, all - level[j]);
      const float receive = level[j] / (level[j] + .004f * all + eps);
      const float mixed = other / (other + .06f * all + eps);
      gate_[j] = std::sqrt(receive * mixed);
    }
    const float floor = all * 1.e-3f + eps;
    for (int g = 0; g < bands; ++g) {
      float* u = features_.data() + 32 * g;
      // Copy the raw products before reusing those slots for the inputs.
      float raw[20], amplitude[4];
      std::copy_n(u, 20, raw);
      const float energy = raw[0] + raw[1] + raw[2] + raw[3];
      for (int j = 0; j < 4; ++j) {
        amplitude[j] = std::sqrt(raw[j] + floor);
        u[j] = std::sqrt(raw[j] / (energy + floor));
        u[4+j] = .25f * std::log1p(32.f * raw[j] / (floor + all));
        u[8+j] = raw[4+j] / (raw[j] + floor);
        u[24+j] = rel[j];
      }
      int pair = 0;
      for (int i = 0; i < 4; ++i) {
        for (int j = i+1; j < 4; ++j, ++pair) {
          const float scale = amplitude[i] * amplitude[j];
          u[12+pair] = raw[8+pair] / scale;
          u[18+pair] = raw[14+pair] / scale;
        }
      }
      u[28] = .25f * std::log1p(energy / (all + eps));
      std::copy_n(positions() + 3 * g, 3, u + 29);
    }
  }

  template<int groups, int stride_in = channels, bool output = false>
  static void dense(const float* matrix, const std::array<const float*, groups>& src,
                    float* dst, const float* skip = nullptr) noexcept {
    alignas(64) float acc[channels];
    std::copy_n(matrix + groups * stride_in * channels, channels, acc);
    for (int g = 0; g < groups; ++g) {
      if (!src[g]) continue;
      const float* row = matrix + g * stride_in * channels;
      for (int i = 0; i < stride_in; ++i, row += channels)
        for (int j = 0; j < channels; ++j)
          acc[j] += src[g][i] * row[j];
    }
    for (int j = 0; j < channels; ++j) {
      const float x = acc[j];
      if constexpr (output) {
        dst[j] = .60f * std::tanh(x);
      } else {
        dst[j] = (skip ? skip[j] : 0.f) + x / (1.f + std::exp(-x));
      }
    }
  }

  // Optional per-call gains and biases, first before neighboring bands
  // and again between temporal mixing and the wider frequency layer.
  template<class Refine>
  void weights(const float* mod, Refine refine) noexcept {
    const float* first = blob_.data();
    const float* adjacent = first + 33 * channels;
    const float* temporal = adjacent + 73 * channels;
    const float* merge = temporal + 169 * channels;
    const float* wide = merge + 49 * channels;
    const float* out = wide + 121 * channels;
    constexpr int stride = bands * channels;
    float* past = state_.data() + history;
    for (int g = 0; g < bands; ++g)
      dense<1,32>(first, {features_.data()+g*32}, first_.data()+g*channels);
    if (mod) modulate(first_.data(), mod);
    for (int i = 0; i < stride; i += channels) {
      const float* middle = first_.data()+i;
      dense<3>(adjacent, {i ? middle-channels : nullptr, middle, i+channels < stride ? middle+channels : nullptr},
               current_.data()+i, middle);
      const float* start = past + i;
      const float* center = current_.data()+i;
      alignas(64) float joint[channels];
      dense<7>(temporal, {start, start+stride, start+2*stride, start+3*stride,
                          start+4*stride, start+5*stride, center}, joint);
      dense<2>(merge, {center, joint}, merged_.data()+i, center);
    }
    if (mod) modulate(merged_.data(), mod + 2*channels);
    refine(features_.data(), merged_.data());
    slide(past, 6*stride, current_.data(), stride);
    for (int g = 0; g < bands; ++g) {
      auto read = [this](int i) -> const float* {
        return i < 0 || i >= bands ? nullptr : merged_.data() + channels*i;
      };
      alignas(64) float v[channels];
      dense<5>(wide, {read(g-5), read(g-2), read(g), read(g+2), read(g+5)}, v, read(g));
      dense<1,channels,true>(out, {v}, filter_.data() + 24*g);
    }
  }

  static void modulate(float* hidden, const float* mod) noexcept {
    for (int g = 0; g < bands; ++g)
      for (int i = 0; i < channels; ++i) {
        float& x = hidden[g*channels+i];
        x = x * mod[i] + mod[channels+i];
      }
  }

  void transfer() noexcept {
    const float* gate = gate_.data();
    int bin = 0;
    for (int g = 0; g < bands; ++g) {
      for (int t = 0; t < width(g); ++t, ++bin) {
        const float* z = spectrum_.data() + bin*16;
        for (int k = 0; k < 3; ++k) {
          const float* w = filter_.data() + g*24 + 8*k;
          float* y = change_.data() + (k*bins + bin)*4;
          for (int ch = 0; ch < 2; ++ch) {
            float aa = 0, bb = 0, ab = 0, ba = 0;
            for (int j = 0; j < 4; ++j) {
              const float* v = z + 4*j + 2*ch;
              aa += w[2*j] * v[0];
              bb += w[2*j+1] * v[1];
              ab += w[2*j] * v[1];
              ba += w[2*j+1] * v[0];
            }
            y[2*ch] = (aa-bb) * gate[k];
            y[2*ch+1] = (ab+ba) * gate[k];
          }
        }
      }
    }
  }

  void synthesize(int k) noexcept {
    // Reassemble a complex spectrum whose inverse is left + i * right.
    const float* s = change_.data() + k*bins*4;
    work_[0] = {s[0], s[2]};
    work_[reverse_[bins]] = {0, 0};
    for (int j = 1; j < bins; ++j) {
      const double a = s[j*4], b = s[j*4+1], c = s[j*4+2], d = s[j*4+3];
      work_[reverse_[j]] = {a-d, b+c};
      work_[reverse_[n-j]] = {a+d, c-b};
    }
    transform(true);
    for (int i = 0; i < step; ++i) {
      const auto& pair = work_[i + 2 * step];
      for (int ch = 0; ch < 2; ++ch) {
        const int j = ch * step + i;
        original_[j] = emitted_[k * inputs + j];
        proposal_[j] = original_[j] + static_cast<float>((ch ? pair.im : pair.re) / n);
      }
    }
  }

  // Project each completed stereo proposal into the intersection of the
  // two balls used in training. Accumulate distances in double precision.
  void protect(const float* dry, float* out) noexcept {
    const auto& p = original_;
    const auto& q = proposal_;
    double quiet=0, solo=0, energy=0, proposed=0, residual=0, px=0, qx=0;
    for (int i = 0; i < inputs; ++i) {
      const double x = dry[i], a = p[i], b = q[i], w = taper()[i%step];
      quiet += w*a*a;
      solo += w*(a-x)*(a-x);
      energy += w*x*x;
      proposed += w*b*b;
      residual += w*(b-x)*(b-x);
      px += w*a*x;
      qx += w*b*x;
    }
    const double extra = mode() == 0 ? 0. : quiet;
    double factor = radius(proposed, quiet + extra);
    double budget = 0;
    for (int i = 0; i < inputs; ++i) {
      const double d = factor*q[i]-dry[i];
      budget += taper()[i%step]*d*d;
    }
    if (budget <= solo) {
      for (int i = 0; i < inputs; ++i) protected_[i] = static_cast<float>(factor*q[i]);
    } else {
      factor = radius(residual, solo);
      double sum = 0;
      for (int i = 0; i < inputs; ++i) {
        const double v = dry[i]+factor*(static_cast<double>(q[i])-dry[i]);
        protected_[i] = static_cast<float>(v);
        sum += taper()[i%step]*v*v;
      }
      if (sum > quiet + extra) {
        const double proj = (px + .5 * extra)/std::max(1.e-18, energy);
        const double request = qx/std::max(1.e-18, energy);
        double limit = 0, actual = 0;
        for (int i = 0; i < inputs; ++i) {
          const double a = p[i]-proj*dry[i], b = q[i]-request*dry[i], w = taper()[i%step];
          limit += w*a*a;
          actual += w*b*b;
        }
        factor = radius(actual, std::max(0., limit + extra * (1. - proj)));
        for (int i = 0; i < inputs; ++i)
          protected_[i] = static_cast<float>(proj*dry[i] + factor*(q[i]-request*dry[i]));
      }
    }
    double u=0,v=0,s=0,t=0;
    for (int i = 0; i < inputs; ++i) {
      out[i] = p[i] + taper()[i%step]*(protected_[i]-p[i]);
      const double a = p[i], b = out[i], x = dry[i];
      u += a*a;
      v += b*b;
      s += (a-x)*(a-x);
      t += (b-x)*(b-x);
    }
    constexpr double tolerance = 1.001151955538169;  // 0.005 dB
    if (!(v <= tolerance*u*(mode() == 0 ? 1. : 2.) && t <= tolerance*s)) std::copy_n(p.data(), inputs, out);
  }

  static double radius(double request, double budget) noexcept {
    return request <= budget ? 1. : std::sqrt(std::max(budget, 1.e-18) / std::max(request, 1.e-18));
  }

 public:
  explicit Transfer(const Blob& data) : blob_(data) {
    for (float x : blob_) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite transfer weights");
    if (blob_.back() != 0.f && blob_.back() != 1.f && blob_.back() != 2.f)
      throw std::invalid_argument("Unknown live transfer mode");
    for (int i = 0; i < step; ++i)
      if (!(divisor()[i] > 0.f)) throw std::invalid_argument("Invalid synthesis denominator");
    if (divisor()[0] != 1.f || taper()[0] != 0.f)
      throw std::invalid_argument("First output must be final at the previous call");
    const double pi = std::acos(-1.);
    for (int k = 0; k < bins; ++k) {
      const double angle = -2.*pi*k/n;
      roots_[k] = {std::cos(angle), std::sin(angle)};
    }
    for (int i = 1; i < n; ++i) reverse_[i] = (reverse_[i/2] >> 1) + (i%2)*bins;
  }

  void clear() noexcept { state_.fill(0.f); }
  const State& state() const noexcept { return state_; }
  bool restore(const State& previous) noexcept {
    for (float v : previous) if (!std::isfinite(v)) return false;
    state_ = previous;
    return true;
  }

  static constexpr int inline_alignment = step - 1;
  static constexpr int inline_delay = step + inline_alignment;

  // Call once after process(), or on the assembled release block. For
  // these exact workers the current waveform and spectral windows start
  // at zero, normalization starts at one and the correction starts at zero.
  // Use the newly returned states (spectral 3/8/12, waveform 4).
  static void emit_inline(const float* audio, const std::array<const float*,3>& tails,
                          const float* drum_wave, float* output) noexcept {
    for (int i = 0; i < 8; ++i) {
      float* channel = output + step*i;
      std::memmove(channel, channel+1, inline_alignment*sizeof(float));
    }
    for (int c = 0; c < 2; ++c) {
      const int j = c*step;
      const float d = tails[0][j]+drum_wave[j];
      const float b = tails[1][j], v = tails[2][j];
      float* last = output + j+inline_alignment;
      last[0] = d;
      last[inputs] = b;
      last[2*inputs] = v;
      last[3*inputs] = audio[j]-((d+b)+v);
    }
  }

  // All inputs are channel-major stereo arrays [2,128]. The aligned dry
  // block is the previous input. The new audio and numerator tails belong
  // to this same call. Output is [4,2,128] and must not overlap any input.
  void process(const float* dry, const float* audio,
               const std::array<const float*,3>& stems, const std::array<const float*,3>& tails,
               float* output) noexcept {
    apply(dry, audio, stems, tails, output, nullptr);
  }

 protected:
  void apply(const float* dry, const float* audio, const std::array<const float*,3>& stems,
             const std::array<const float*,3>& tails, float* output, const float* mod) noexcept {
    with_waveform(dry, audio, stems, tails, output, mod,
                  [](const auto&, const auto&, const auto&, float, const auto&) noexcept
                      -> const float* { return nullptr; });
  }

  // Optional time-domain change, with no access to any later worker result.
  template<class Function>
  void with_waveform(const float* dry, const float* audio, const std::array<const float*,3>& stems,
                     const std::array<const float*,3>& tails, float* output, const float* mod,
                     Function waveform) noexcept {
    with_updates(dry, audio, stems, tails, output, mod, waveform,
                 [](const float*, float*) noexcept {});
  }

  // Optional same-band refinement between the temporal and frequency layers.
  // The callback sees only the current features and the causal hidden vectors.
  template<class Function, class Refine>
  void with_updates(const float* dry, const float* audio, const std::array<const float*,3>& stems,
                    const std::array<const float*,3>& tails, float* output, const float* mod,
                    Function waveform, Refine refine) noexcept {
    for (int i = 0; i < inputs; ++i) {
      for (int k = 0; k < 3; ++k) {
        emitted_[k*inputs+i] = stems[k][i];
        pending_[k*inputs+i] = tails[k][i] / divisor()[i%step];
      }
      emitted_[3*inputs+i] = dry[i] - ((stems[0][i]+stems[1][i])+stems[2][i]);
      pending_[3*inputs+i] = audio[i] - ((pending_[i]+pending_[inputs+i])+pending_[2*inputs+i]);
    }
    const float gain = spectra();
    analyze();
    weights(mod, refine);
    transfer();
    const float* detail = waveform(state_, emitted_, pending_, gain, gate_);
    for (int k = 0; k < 3; ++k) {
      synthesize(k);
      if (detail)
        for (int i = 0; i < inputs; ++i) proposal_[i] += detail[k*inputs+i];
      protect(dry, output + k*inputs);
    }
    for (int i = 0; i < inputs; ++i)
      output[3*inputs+i] = dry[i] - ((output[i]+output[inputs+i])+output[2*inputs+i]);
    for (int c = 0; c < 8; ++c)
      slide(state_.data()+c*prior_samples, prior_samples, emitted_.data()+c*step, step);
  }
};

}  // namespace live
}  // namespace stemgenrt
