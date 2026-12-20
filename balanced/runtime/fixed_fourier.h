#pragma once
// Fixed FP32 transforms for the three independent, 128-sample workers.
// Keep floating point contraction disabled. The negative half is measured
// separately to reproduce the runtime's original rounding at every stage.
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "Use strict FP32 math with floating point contraction disabled"
#endif
#ifndef STEMGENRT_FOURIER_STANDALONE
#include <onnxruntime_cxx_api.h>
#endif
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace stemgenrt::fourier {
template<int N, bool Inverse> struct Kernel {
    static_assert((N==1024 || N==4096) && (!Inverse || N==1024));
    static constexpr int parts=Inverse ? 2 : 1;
    static constexpr int bins=Inverse ? N : N/2+1;
    static constexpr int length=2*N-2;
    std::array<unsigned short,N> permutation{};
    alignas(64) std::array<float,length> wr{},wi{};
    explicit Kernel(const std::vector<float>& roots){
        if(roots.size()!=2*N)throw std::runtime_error("Wrong phase table");
        for(int i=0;i<N;++i){
            unsigned int k=0;
            for(int j=N/2,mask=1;j;j/=2,mask*=2)if(i&mask)k|=j;
            permutation[i]=static_cast<unsigned short>(k);
            const float a=roots[2*i], b=roots[2*i+1];
            const double angle=(Inverse?1.:-1.)*6.2831853071795864769*i/N;
            if(!std::isfinite(a) || !std::isfinite(b) ||
               std::abs(a-std::cos(angle))>2.e-6 || std::abs(b-std::sin(angle))>2.e-6)
                throw std::runtime_error("Invalid phase value");
        }
        for(int width=2;width<=N;width*=2){
            for(int i=0;i<width;i++){
                const int j=i*N/width;
                wr[width-2+i]=roots[2*j];
                // The positive impulse adds +0 to the phase at DC. Restore
                // the negative sign of sin(-0) for real forward analysis.
                wi[width-2+i]=(!Inverse && j==0)?-0.f:roots[2*j+1];
            }
        }
    }
    struct Scratch {
        alignas(64) std::array<float,N> x;
        alignas(64) std::array<float,N> y;
    };
    template<int H> void stages(Scratch& z) const noexcept {
        const float* r=wr.data()+2*H-2;
        const float* s=wi.data()+2*H-2;
        for(int start=0;start<N;start+=2*H){
            for(int i=0;i<H;i++){
                const auto j=start+i, k=j+H;
                const float a=z.x[j], b=z.y[j], c=z.x[k], d=z.y[k];
                z.x[j]=a+(c*r[i]-d*s[i]);
                z.y[j]=b+(d*r[i]+c*s[i]);
                z.x[k]=a+(c*r[i+H]-d*s[i+H]);
                z.y[k]=b+(d*r[i+H]+c*s[i+H]);
            }
        }
        if constexpr (H<N/2) stages<2*H>(z);
    }
    // Two disjoint channels in contiguous channel-major storage.
    // Analysis reads 2*N floats. Synthesis reads 4*N interleaved floats.
    // Both write 4*bins interleaved floats. Scratch belongs to this call.
    void process(const float* src,float* dest) const noexcept {
        Scratch z;
        for(int k=0;k<2;k++){
            for(int i=0;i<N;i++){
                const int j=parts*permutation[i];
                z.x[i]=src[j];
                z.y[i]=Inverse?src[j+1]:0.f;
            }
            stages<1>(z);
            constexpr float scale=Inverse?1.f/N:1.f;
            for(int i=0;i<bins;i++){
                dest[2*i]=z.x[i]*scale;
                dest[2*i+1]=z.y[i]*scale;
            }
            src+=N*parts;
            dest+=bins*2;
        }
    }
#ifndef STEMGENRT_FOURIER_STANDALONE
    explicit Kernel(const OrtKernelInfo* info)
        : Kernel(Ort::ConstKernelInfo{info}.GetAttributes<float>("roots")) {}
    void Compute(OrtKernelContext* raw) const {
        Ort::KernelContext ctx(raw);
        auto x=ctx.GetInput(0);
        if(x.GetTensorSizeInBytes()!=2*N*parts*sizeof(float))
            throw std::runtime_error("Wrong input count");
        constexpr int64_t shape[]={2,bins,2};
        auto y=ctx.GetOutput(0,shape,3);
        process(x.GetTensorData<float>(),y.GetTensorMutableData<float>());
    }
#endif
};

#ifndef STEMGENRT_FOURIER_STANDALONE
template<int N,bool Inverse> struct Transform final :
    Ort::CustomOpBase<Transform<N,Inverse>,Kernel<N,Inverse>> {
    const char* GetName() const noexcept {
        if constexpr(Inverse) return "Synthesis1024";
        return N==4096?"Analysis4096":"Analysis1024";
    }
    std::size_t GetInputTypeCount() const noexcept {return 1;}
    std::size_t GetOutputTypeCount() const noexcept {return 1;}
    ONNXTensorElementDataType GetInputType(std::size_t) const noexcept {return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    ONNXTensorElementDataType GetOutputType(std::size_t) const noexcept {return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;}
    void* CreateKernel(const OrtApi&,const OrtKernelInfo* info) const {return new Kernel<N,Inverse>(info);}
};

struct Bank {
    Transform<1024,false> short_ort;
    Transform<4096,false> bass_ort;
    Transform<1024,true> synthesis;
    Ort::CustomOpDomain domain{"local.stemgenrt.inline"};
    Bank(){
        domain.Add(&short_ort);
        domain.Add(&bass_ort);
        domain.Add(&synthesis);
    }
    Bank(const Bank&)=delete;
    Bank& operator=(const Bank&)=delete;
};
#endif
}  // namespace stemgenrt::fourier
