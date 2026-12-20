// Experimental three-worker host for the fixed HS-TasNet band models.
// Repack FP32 checkpoint weights once. No allocation or locking in process().
// Compile with contraction disabled. Only the explicit FMA operations contract.
#pragma once
#ifndef STEMGENRT_FOURIER_STANDALONE
#define STEMGENRT_FOURIER_STANDALONE
#define STEMGENRT_FUSED_UNDEFINE_STANDALONE
#endif
#include "fixed_fourier.h"
#ifdef STEMGENRT_FUSED_UNDEFINE_STANDALONE
#undef STEMGENRT_FOURIER_STANDALONE
#undef STEMGENRT_FUSED_UNDEFINE_STANDALONE
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <istream>
#include <limits>
#include <memory>
#include <utility>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

// MSVC's /arch:AVX2 defines __AVX2__ without defining the GCC feature
// macros for FMA and F16C. Select the same intrinsics for native x64 MSVC.
// As with GCC and Clang, deploy this build only on compatible processors.
#if defined(__AVX2__) && ((defined(__FMA__) && defined(__F16C__)) || \
    (defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)))
#define STEMGENRT_WORKER_AVX 1
#include <immintrin.h>
#endif

namespace stemgenrt::fused {
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native==std::endian::little);
using Vec=std::vector<float>;
using State=std::vector<Vec>;
inline void check(bool v,const char* msg){
    if(!v)throw std::runtime_error(msg);
}

// Only constants and the three known sets of matrix shapes are accepted.
struct Read {
    std::istream& src;
    int bits;
    int count=0;
    std::size_t weights=0;
    std::size_t resident=0;
    void bytes(void* ptr,std::size_t n) {
        src.read(static_cast<char*>(ptr),static_cast<std::streamsize>(n));
        check(src.good(),"Truncated worker stream");
    }
    void require(std::uint32_t value){
        std::uint32_t word;
        bytes(&word,4);
        check(word==value,"Incorrect worker stream field");
    }
    Vec values(int length){
        Vec v(length);
        bytes(v.data(),length*sizeof(float));
        for(float f:v)check(std::isfinite(f),"Invalid numeric coefficient");
        return v;
    }
    explicit Read(std::istream& stream,int precision):src(stream),bits(precision){
        char magic[8];
        bytes(magic,sizeof magic);
        check(std::string_view(magic,8)=="STEM128F","Incorrect worker magic");
        require(1);
#ifdef STEMGENRT_WORKER_AVX
        check(bits==32||bits==16||bits==8,"Expected 32, 16 or 8 bit matrix storage");
#else
        check(bits==32,"Packed mode requires AVX2, F16C and FMA");
#endif
    }
    void finish(){
        require(0x58f158f1);
        check(src.peek()==std::char_traits<char>::eof()&&src.eof()&&!src.bad(),"Trailing worker data");
        check(count==227 && weights==7821376,"Incomplete worker network");
    }
};


struct Affine {
    int k=0,n=0;
    Vec bias;
#ifdef STEMGENRT_WORKER_AVX
    int columns=0;
    int panel=0;
    int bits=32;
    Vec scales;
    std::vector<std::uint16_t> half;
    std::vector<std::int8_t> byte;
#else
    static constexpr int tile_size=32;
#endif
    Vec full;
    void read(Read& r,int inputs,int outputs,bool shared=false){
        check(!k && inputs>0 && outputs>0,"Invalid matrix initialization");
        k=inputs;n=outputs;
        r.require(k);r.require(n);
        Vec row=r.values(k*n);
        bias=r.values(n);
        r.weights+=row.size();
        ++r.count;
#ifdef STEMGENRT_WORKER_AVX
        // Reused time GRUs touch 17 or 20 bands at a time. Keep those small
        // matrices in float and reuse each vector across multiple bands.
        panel=shared?16:64;
        columns=(n+7)/8*8;
        bits=shared?32:r.bits;
        scales.assign(columns,1.f);
        bias.resize(columns);
        if(bits==8) {
            for(int j=0;j<n;++j){
                float peak=0.f;
                for(int i=0;i<k;++i)peak=std::max(peak,std::abs(row[j*k+i]));
                scales[j]=peak>0.f?peak/127.f:1.f;
                check(std::isfinite(scales[j])&&scales[j]>0.f,"Weight range underflow");
            }
        }
        int length=k*columns;
        if(bits==32)full.resize(length);
        else if(bits==16)half.resize(length);
        else byte.resize(length);
        for(int c=0;c<columns;c+=panel){
            const int tile=std::min(panel,columns-c);
            for(int i=0;i<k;++i)for(int p=0;p<tile;++p){
                const int j=c+p,offset=c*k+i*tile+p;
                const float a=j<n?row[j*k+i]:0.f;
                if(bits==32)full[offset]=a;
                else if(bits==16){
                    check(std::abs(a)<=65504.f,"Weight exceeds binary16");
                    const auto packed=_mm_cvtps_ph(_mm_set_ss(a),
                        _MM_FROUND_TO_NEAREST_INT);
                    half[offset]=static_cast<std::uint16_t>(_mm_extract_epi16(packed,0));
                }else{
                    const float z=std::round(a/scales[j]);
                    check(std::abs(z)<=127.f,"Weight exceeds scale");
                    byte[offset]=static_cast<std::int8_t>(z);
                }
            }
        }
        r.resident+=length*(bits/8)+scales.size()*sizeof(float);
#else
        (void)shared;
        // Keep independent accumulators adjacent so a compiler can vectorize
        // across outputs without reassociating each floating point dot product.
        const int padded=(n+tile_size-1)/tile_size*tile_size;
        full.assign(padded*k,0.f);
        for(int j=0;j<n;++j){
            const int base=j/tile_size*tile_size*k+j%tile_size;
            for(int i=0;i<k;++i)full[base+i*tile_size]=row[j*k+i];
        }
        r.resident+=full.size()*sizeof(float);
#endif
        r.resident+=bias.size()*sizeof(float);
    }

#ifdef STEMGENRT_WORKER_AVX
    static inline __m256 get(const float* p) noexcept {return _mm256_loadu_ps(p);}
    static inline __m256 get(const std::uint16_t* p) noexcept {
        return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    }
    static inline __m256 get(const std::int8_t* p) noexcept {
        const auto v=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
    }
    template<int V,typename T>
    inline void block(const float* x,float* out,const T* w,int c) const noexcept{
        // Each scalar input advances eight independent output accumulators.
        __m256 a[V];
        for(int j=0;j<V;++j)a[j]=_mm256_setzero_ps();
        for(int i=0;i<k;++i){
            const auto s=_mm256_broadcast_ss(x+i);
            for(int j=0;j<V;++j)a[j]=_mm256_fmadd_ps(s,get(w+8*j),a[j]);
            w+=8*V;
        }
        for(int j=0;j<V;++j){
            int z=c+8*j;
            auto y=a[j];
            if constexpr(std::is_same_v<T,std::int8_t>)
                y=_mm256_mul_ps(y,_mm256_loadu_ps(scales.data()+z));
            y=_mm256_add_ps(y,_mm256_loadu_ps(bias.data()+z));
            if(z+8<=n)_mm256_storeu_ps(out+z,y);
            else{
                alignas(32) float spare[8];
                _mm256_store_ps(spare,y);
                std::copy_n(spare,n-z,out+z);
            }
        }
    }
    template<typename T>
    inline void one(const float* x,float* out,const T* w) const noexcept{
        for(int j=0;j<columns;j+=panel){
            const T* p=w+k*j;
            switch(std::min(panel,columns-j)/8){
                case 8:block<8>(x,out,p,j);break;
                case 7:block<7>(x,out,p,j);break;
                case 6:block<6>(x,out,p,j);break;
                case 5:block<5>(x,out,p,j);break;
                case 4:block<4>(x,out,p,j);break;
                case 3:block<3>(x,out,p,j);break;
                case 2:block<2>(x,out,p,j);break;
                default:block<1>(x,out,p,j);break;
            }
        }
    }
    template<int M>
    inline void local(const float* x,float* y) const noexcept{
        // Packed time-GRU matrices are exactly divisible by 16.
        for(int j=0;j<n;j+=16){
            const float* w=full.data()+k*j;
            __m256 a[M],b[M];
            for(int z=0;z<M;++z)a[z]=b[z]=_mm256_setzero_ps();
            for(int i=0;i<k;++i){
                const auto u=get(w),v=get(w+8);
                for(int z=0;z<M;++z){
                    const auto q=_mm256_broadcast_ss(x+z*k+i);
                    a[z]=_mm256_fmadd_ps(q,u,a[z]);
                    b[z]=_mm256_fmadd_ps(q,v,b[z]);
                }
                w+=16;
            }
            const auto u=get(bias.data()+j),v=get(bias.data()+j+8);
            for(int z=0;z<M;++z){
                _mm256_storeu_ps(y+z*n+j,_mm256_add_ps(u,a[z]));
                _mm256_storeu_ps(y+z*n+j+8,_mm256_add_ps(v,b[z]));
            }
        }
    }
#endif
    void operator()(const float* x,float* out,int rows=1) const noexcept{
#ifdef STEMGENRT_WORKER_AVX
        int i=0;
        if(rows>1 && panel==16 && bits==32 && n%16==0){
            for(;i+5<=rows;i+=5)local<5>(x+i*k,out+i*n);
            if(i+2==rows){local<2>(x+i*k,out+i*n);return;}
        }
        for(;i<rows;++i){
            if(bits==32)one(x+i*k,out+i*n,full.data());
            else if(bits==16)one(x+i*k,out+i*n,half.data());
            else one(x+i*k,out+i*n,byte.data());
        }
#else
        for(int row=0;row<rows;++row){
            for(int col=0;col<n;col+=tile_size){
                alignas(64) float sum[tile_size]{};
                const auto* w=full.data()+col*k;
                for(int i=0;i<k;++i,w+=tile_size){
                    const float v=x[row*k+i];
                    for(int j=0;j<tile_size;++j)sum[j]+=w[j]*v;
                }
                for(int j=0;j<std::min(tile_size,n-col);++j)
                    out[row*n+col+j]=sum[j]+bias[col+j];
            }
        }
#endif
    }
};


#if defined(STEMGENRT_WORKER_AVX) && defined(STEMGENRT_GNU_MATH) && defined(__GLIBC__)
// Optional GNU vector math on Linux. One sigmoid and tanh per value,
// no input saturation table and no approximation for the state update.
extern "C" __m256 _ZGVdN8v_expf(__m256);
extern "C" __m256 _ZGVdN8v_tanhf(__m256);
extern "C" __m256 _ZGVdN8v_log1pf(__m256);
#define STEMGENRT_WORKER_PACKED_MATH 1
inline __m256 packed_exp(__m256 x) noexcept {return _ZGVdN8v_expf(x);}
inline __m256 packed_tanh(__m256 x) noexcept {return _ZGVdN8v_tanhf(x);}
inline __m256 packed_log1p(__m256 x) noexcept {return _ZGVdN8v_log1pf(x);}
#elif defined(STEMGENRT_WORKER_AVX) && defined(STEMGENRT_MSVC_MATH) && \
      defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
// Optional x64 MSVC vector math. No change to the FP32 state or weight format.
#define STEMGENRT_WORKER_PACKED_MATH 1
inline __m256 packed_exp(__m256 x) noexcept {return _mm256_exp_ps(x);}
inline __m256 packed_tanh(__m256 x) noexcept {return _mm256_tanh_ps(x);}
inline __m256 packed_log1p(__m256 x) noexcept {return _mm256_log1p_ps(x);}
#endif
#ifdef STEMGENRT_WORKER_PACKED_MATH
inline __m256 gate8(__m256 x) noexcept {
    auto one=_mm256_set1_ps(1.f);
    const auto neg=_mm256_sub_ps(_mm256_setzero_ps(),x);
    return _mm256_div_ps(one,_mm256_add_ps(one,packed_exp(neg)));
}
#endif

inline float logistic(float x) noexcept {return 1.f/(1.f+std::exp(-x));}
inline void silu(float* data,int n) noexcept {
#ifdef STEMGENRT_WORKER_PACKED_MATH
    for(int j=0;j<n;j+=8){
        const auto x=_mm256_loadu_ps(data+j);
        _mm256_storeu_ps(data+j,_mm256_mul_ps(x,gate8(x)));
    }
#else
    for(int i=0;i<n;++i)data[i]*=logistic(data[i]);
#endif
}
inline void normalize(float* data,int n,const Vec& scale) noexcept {
    // Parallel partial sums avoid one long chain through the entire band.
    float sums[8]{};
    for(int i=0;i<n;i+=8)for(int j=0;j<8;++j)sums[j]+=data[i+j]*data[i+j];
    float p=0.f;
    for(float a:sums)p+=a;
    const float inv=1.f/std::sqrt(p/float(n)+1.e-6f);
    for(int i=0;i<n;++i)data[i]=(data[i]*inv)*scale[i];
}
struct Recurrence {
    Affine input,history;
    Vec ai,ah;
    int width=0,rows=0;
    void read(Read& r,int w,int count){
        width=w;
        rows=count;
        input.read(r,w,w*3,rows>1);
        history.read(r,w,w*3,rows>1);
        ai.resize(rows*w*3);ah.resize(rows*w*3);
    }
    void process(const float* x,const float* old,float* result) noexcept {
        input(x,ai.data(),rows);history(old,ah.data(),rows);
        for(int row=0;row<rows;++row){
            const float* a=ai.data()+3*width*row;
            const float* b=ah.data()+3*width*row;
#ifdef STEMGENRT_WORKER_PACKED_MATH
            for(int i=0;i<width;i+=8){
                const auto load=[](const float* f){return _mm256_loadu_ps(f);};
                const auto r=gate8(_mm256_add_ps(load(a+i),load(b+i)));
                const auto z=gate8(_mm256_add_ps(load(a+width+i),load(b+width+i)));
                const auto v=packed_tanh(_mm256_add_ps(load(a+2*width+i),_mm256_mul_ps(r,load(b+2*width+i))));
                const int j=row*width+i;
                _mm256_storeu_ps(result+j,_mm256_add_ps(v,_mm256_mul_ps(z,_mm256_sub_ps(load(old+j),v))));
            }
#else
            for(int i=0;i<width;++i){
                const float r=logistic(a[i]+b[i]);
                const float z=logistic(a[width+i]+b[width+i]);
                const float v=std::tanh(a[2*width+i]+r*b[2*width+i]);
                const int j=row*width+i;
                result[j]=v+z*(old[j]-v);
            }
#endif
        }
    }
};
struct Layer {
    Recurrence local,global;
    Affine to_global,to_bands;
    Vec ln,gn;
    void read(Read& r,int count,int width,int depth){
        local.read(r,width,count);
        ln=r.values(width);
        to_global.read(r,count*width,depth);
        global.read(r,depth,1);
        gn=r.values(depth);
        to_bands.read(r,depth,count*width);
    }
};

struct Transforms {
    fourier::Kernel<1024,false> analysis;
    fourier::Kernel<1024,true> synthesis;
    fourier::Kernel<4096,false> bass;
    explicit Transforms(Read& r):analysis(r.values(2048)),synthesis(r.values(2048)),bass(r.values(8192)){}
};

struct Worker {
    int role,nb,width,depth,hist;
    bool bass,drums;
    std::vector<int> edges;
    const Transforms& fft;
    Vec analysis,long_window,window,den,identity,norm,drum_window;
    std::vector<Affine> encode,extra,hidden,mask;
    Affine wave_encode,wave_gate,wave_decode;
    std::array<Layer,2> layers;
    // Work arrays are allocated once per worker and never shared.
    Vec frame,spectrum,long_freq,features,level,tile,bands,scratch,shared,decoded;
    Vec reconstructed,time,wave_input,basis,gates,wave;

    static std::vector<int> ranges(bool low){
        if(low)return {0,1,2,3,4,6,8,12,16,24,32,48,64,96,160,256,384,513};
        return {0,4,8,12,16,20,24,32,40,48,64,80,96,128,160,192,240,288,352,416,513};
    }
    int extended(int i)const noexcept{return std::min(2049,edges[i]*4);}
    Worker(Read& r,int who,const Transforms& plan)
        :role(who),nb(who==1?17:20),width(who==1?80:96),depth(2*width),
         hist(who==1?3968:896),bass(who==1),drums(who==0),edges(ranges(bass)),fft(plan),
         encode(nb),extra(bass?nb:0),hidden(nb),mask(nb),
         frame(8192),spectrum(4*513),long_freq(bass?4*2049:0),features(6*513),
         level(bass?2*2049:0),tile(2*2049),bands(width*nb),scratch(width*nb),shared(depth),decoded(4*513),
         reconstructed(4*1024),time(4*1024),wave_input(512),basis(256),gates(256),wave(512) {
        r.require(role);
        analysis=r.values(1024);
        if(bass)long_window=r.values(4096);
        window=r.values(256);
        den=r.values(128);
        for(float v:den)check(v>0.f,"Invalid synthesis denominator");
        check(den[0]==1.f && window[0]==0.f,"Incompatible inline window endpoint");
        identity=r.values(width*nb);
        norm=r.values(width);
        for(int i=0;i<nb;++i)encode[i].read(r,(edges[i+1]-edges[i])*6,width);
        if(bass)for(int i=0;i<nb;++i)extra[i].read(r,(extended(i+1)-extended(i))*2,width);
        for(auto& layer:layers)layer.read(r,nb,width,depth);
        for(auto& op:hidden)op.read(r,width,width);
        for(int i=0;i<nb;++i)mask[i].read(r,width,(edges[i+1]-edges[i])*4);
        if(drums){
            drum_window=r.values(256);
            check(drum_window[0]==0.f,"Incompatible waveform endpoint");
            wave_encode.read(r,512,256);
            wave_gate.read(r,depth,256);
            wave_decode.read(r,256,512);
        }
        r.require(0xface0000+role);
    }
    State make_state()const{
        State q{Vec(2*hist),Vec(2*nb*width),Vec(2*depth),Vec(256)};
        if(drums)q.emplace_back(256);
        return q;
    }
    bool valid(const State& s)const noexcept{
        return s.size()==(drums?5u:4u) && int(s[0].size())==2*hist && int(s[1].size())==2*nb*width
            && int(s[2].size())==2*depth && s[3].size()==256 && (!drums||s[4].size()==256);
    }
    void fill(const Vec& past,const float* stereo,int length,const Vec& w) noexcept {
        for(int s=0;s<2;++s){
            float* out=frame.data()+length*s;
            const float* history=past.data()+hist*(s+1)-(length-128);
            for(int i=0;i<length-128;++i)out[i]=history[i]*w[i];
            for(int i=0;i<128;++i)out[length-128+i]=stereo[128*s+i]*w[length-128+i];
        }
    }
    static float rms(const Vec& data) noexcept {
        double p=0.;
        for(int i=0;i<int(data.size());i+=2)
            p+=data[i]*data[i]+data[i+1]*data[i+1];
        return std::sqrt(std::max(float(p/(data.size()/2)),1.e-8f));
    }
    static float amplitude(const float* pair,float scale) noexcept {
        return std::log1p(std::sqrt(pair[0]*pair[0]+pair[1]*pair[1]+1.e-12f)/scale);
    }
    void analyze(const Vec& past,const float* stereo) noexcept {
        fill(past,stereo,1024,analysis);
        fft.analysis.process(frame.data(),spectrum.data());
        const float scale=rms(spectrum);
        for(int j=0;j<2*513;++j){
            const float* pair=spectrum.data()+j*2;
            features[3*j]=pair[0]/scale;
            features[3*j+1]=pair[1]/scale;
            features[3*j+2]=amplitude(pair,scale);
        }
        if(bass){
            fill(past,stereo,4096,long_window);
            fft.bass.process(frame.data(),long_freq.data());
            const float norm0=rms(long_freq);
#ifdef STEMGENRT_WORKER_PACKED_MATH
            const auto tiny=_mm256_set1_ps(1.e-12f);
            const auto den0=_mm256_set1_ps(norm0);
            const auto perm=_mm256_setr_epi32(0,1,4,5,2,3,6,7);
            for(int j=0;j<4096;j+=8){
                const auto u=_mm256_loadu_ps(long_freq.data()+j*2);
                const auto v=_mm256_loadu_ps(long_freq.data()+j*2+8);
                const auto pairs=_mm256_hadd_ps(_mm256_mul_ps(u,u),_mm256_mul_ps(v,v));
                const auto power=_mm256_permutevar8x32_ps(pairs,perm);
                auto z=_mm256_div_ps(_mm256_sqrt_ps(_mm256_add_ps(power,tiny)),den0);
                _mm256_storeu_ps(level.data()+j,packed_log1p(z));
            }
            for(int j=4096;j<4098;++j)level[j]=amplitude(long_freq.data()+j*2,norm0);
#else
            for(int j=0;j<2*2049;++j)level[j]=amplitude(long_freq.data()+j*2,norm0);
#endif
        }
        for(int i=0;i<nb;++i){
            const int count=3*(edges[i+1]-edges[i]);
            for(int s=0;s<2;++s)
                std::copy_n(features.data()+3*(s*513+edges[i]),count,tile.data()+s*count);
            float* z=bands.data()+width*i;
            encode[i](tile.data(),z);
            if(bass){
                const int n=extended(i+1)-extended(i);
                for(int s=0;s<2;++s)std::copy_n(level.data()+s*2049+extended(i),n,tile.data()+s*n);
                extra[i](tile.data(),scratch.data());
                for(int j=0;j<width;++j)z[j]+=scratch[j];
            }
            silu(z,width);
            for(int j=0;j<width;++j)z[j]+=identity[width*i+j];
            normalize(z,width,norm);
        }
    }
    void advance(const State& before,State& after) noexcept {
        auto local=[]() noexcept {return false;};
        advance_until(before,after,local);
    }
    template<class Claim>
    bool advance_until(const State& before,State& after,Claim& claimed) noexcept {
        for(int j=0;j<2;++j){
            auto& layer=layers[j];
            const int size=width*nb;
            float* local=after[1].data()+size*j;
            layer.local.process(bands.data(),before[1].data()+size*j,local);
            for(int i=0;i<size;++i)bands[i]+=local[i];
            for(int i=0;i<nb;++i)normalize(bands.data()+i*width,width,layer.ln);
            if(claimed())return true;
            layer.to_global(bands.data(),shared.data());
            if(claimed())return true;
            float* global=after[2].data()+depth*j;
            layer.global.process(shared.data(),before[2].data()+depth*j,global);
            for(int i=0;i<depth;++i)shared[i]+=global[i];
            normalize(shared.data(),depth,layer.gn);
            if(claimed())return true;
            layer.to_bands(shared.data(),scratch.data());
            for(int i=0;i<size;++i)bands[i]+=scratch[i];
            if(claimed())return true;
        }
        return false;
    }
    void decode(const float* stereo,const State& before,State& after,float* emitted) noexcept {
        for(int band=0;band<nb;++band){
            hidden[band](bands.data()+width*band,scratch.data());
            silu(scratch.data(),width);
            mask[band](scratch.data(),tile.data());
            const int n=edges[band+1]-edges[band];
            for(int s=0;s<2;++s){
                const int first=s*513+edges[band];
                for(int k=0;k<n;++k){
                    const float* z=tile.data()+2*(s*n+k);
                    const float* x=spectrum.data()+2*(first+k);
                    float* y=decoded.data()+2*(first+k);
                    y[0]=x[0]*z[0]-x[1]*z[1];
                    y[1]=x[0]*z[1]+x[1]*z[0];
                }
            }
        }
        for(int s=0;s<2;++s){
            const float* pos=decoded.data()+s*1026;
            float* dest=reconstructed.data()+s*2048;
            std::copy_n(pos,1026,dest);
            dest[1]=dest[1025]=0.f;
            for(int i=1;i<=511;++i){
                dest[2048-2*i]=pos[2*i];
                dest[2049-2*i]=-pos[2*i+1];
            }
        }
        fft.synthesis.process(reconstructed.data(),time.data());
        for(int s=0;s<2;++s){
            const float* t=time.data()+2048*s+1536;
            for(int i=0;i<128;++i){
                int j=s*128+i;
                emitted[j]=(t[2*i]*window[i]+before[3][j])/den[i];
                after[3][j]=t[256+i*2]*window[i+128];
            }
        }
        if(drums){
            for(int s=0;s<2;++s){
                std::copy_n(before[0].data()+hist*(s+1)-128,128,wave_input.data()+s*256);
                std::copy_n(stereo+s*128,128,wave_input.data()+s*256+128);
            }
            wave_encode(wave_input.data(),basis.data());
            wave_gate(shared.data(),gates.data());
#ifdef STEMGENRT_WORKER_PACKED_MATH
            for(int i=0;i<256;i+=8){
                const auto u=packed_tanh(_mm256_loadu_ps(basis.data()+i));
                const auto v=gate8(_mm256_loadu_ps(gates.data()+i));
                _mm256_storeu_ps(basis.data()+i,_mm256_mul_ps(u,v));
            }
#else
            for(int i=0;i<256;++i)basis[i]=std::tanh(basis[i])*logistic(gates[i]);
#endif
            wave_decode(basis.data(),wave.data());
            for(int s=0;s<2;++s)for(int i=0;i<128;++i){
                const int j=s*128+i;
                emitted[j]+=wave[s*256+i]*drum_window[i]+before[4][j];
                after[4][j]=wave[s*256+i+128]*drum_window[i+128];
            }
        }
    }
    // All three workers must be given the same 2 x 128 stereo hop. Input,
    // output and the two state banks must be distinct. No future samples.
    void process(const float* stereo,const State& before,State& after,float* emitted){
        process_until(stereo,before,after,emitted,[]() noexcept {return false;});
    }
    // The owner may replace all destination state and samples with the
    // finished result for this same hop. Never use a partial local result.
    template<class Claim>
    void process_until(const float* stereo,const State& before,State& after,float* emitted,Claim claimed){
        static_assert(std::is_nothrow_invocable_r_v<bool,Claim&>);
        if(claimed())return;
        check(stereo && emitted && stereo!=emitted && &before!=&after && valid(before) && valid(after),
              "Incorrect worker buffers");
        analyze(before[0],stereo);
        if(claimed() || advance_until(before,after,claimed))return;
        decode(stereo,before,after,emitted);
        for(int s=0;s<2;++s){
            const int start=s*hist;
            std::copy_n(before[0].data()+start+128,hist-128,after[0].data()+start);
            std::copy_n(stereo+s*128,128,after[0].data()+start+hist-128);
        }
    }
};

class Workers {
    Transforms fft;
    std::array<std::unique_ptr<Worker>,3> data;
    explicit Workers(Read& r):fft(r) {
        for(int j=0;j<3;++j)data[j]=std::make_unique<Worker>(r,j,fft);
        r.finish();
        matrix_resident_bytes=r.resident;
    }
public:
    std::size_t matrix_resident_bytes=0;
    Workers(const Workers&)=delete;
    Workers& operator=(const Workers&)=delete;
    static std::unique_ptr<Workers> read(std::istream& stream,int precision=32){
        Read r(stream,precision);
        return std::unique_ptr<Workers>(new Workers(r));
    }
    Worker& operator[](std::size_t j){return *data.at(j);}
};
} // namespace stemgenrt::fused
#ifdef STEMGENRT_WORKER_AVX
#undef STEMGENRT_WORKER_AVX
#ifdef STEMGENRT_WORKER_PACKED_MATH
#undef STEMGENRT_WORKER_PACKED_MATH
#endif
#endif
