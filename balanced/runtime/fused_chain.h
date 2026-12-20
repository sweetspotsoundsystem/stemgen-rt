#pragma once
#include "fused_specialists.h"
#include "band_state_transfer.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>

namespace stemgenrt::fused {
using Head=band_state::Transfer;
static_assert(Head::inline_alignment==127 && Head::inline_delay==255);

// Each worker advances from one bank to the next. The join reads both the
// old and new global state. The next hop may start only after join completes.
class Chain {
    std::unique_ptr<Workers> workers_;
    std::unique_ptr<Head> head_;
    std::array<std::array<State,2>,3> banks_;
    alignas(64) std::array<std::array<float,256>,3> stems_{};
    alignas(64) std::array<float,256> prior_{};
    unsigned bank_=0;
    std::uint64_t generation_=0;
    static void buffers(const float* x,const float* y){
        check(x && y,"Null audio buffer");
        const auto a=reinterpret_cast<std::uintptr_t>(x);
        const auto b=reinterpret_cast<std::uintptr_t>(y);
        check(a<b ? b-a>=256*sizeof(float) : a-b>=1024*sizeof(float),"Overlapping audio buffers");
    }
public:
    // Construct off the audio thread after verifying both files against
    // the same trusted manifest. Reduced storage changes the estimates.
    static constexpr int input_values=256,output_values=1024;
    static constexpr int frames=128,sample_rate=44100,delay=255;
    Chain(std::istream& weights,std::istream& correction,int bits=32){
        workers_=Workers::read(weights,bits);
        head_=std::make_unique<Head>(Head::read(correction));
        for(int j=0;j<3;++j)for(auto& b:banks_[j])b=(*workers_)[j].make_state();
        reset();
    }
    void reset(){
        ++generation_;
        for(auto& both:banks_)for(auto& b:both)
            for(auto& v:b)std::fill(v.begin(),v.end(),0.f);
        head_->clear();
        bank_=0;
        prior_.fill(0.f);
        for(auto& s:stems_)s.fill(0.f);
    }
    // Optional nonblocking helper interface. A job owns all mutable buffers
    // and references only the immutable FFT tables of its parent. Construct
    // it outside playback and stop all helpers before destroying the Chain.
    // The host must grant exclusive ownership of the job to one thread at a
    // time. The helper only calls compute(). Neither reset nor join touches
    // any outstanding job.
    class Job {
        friend class Chain;
        const Chain* owner_;
        int index_;
        Worker worker_;
        State before_,after_;
        std::array<float,256> input_{},samples_{};
        std::uint64_t generation_=0;
        bool staged_=false,complete_=false;
    public:
        Job(Chain& owner,int index):owner_(&owner),index_(index),
            worker_((*owner.workers_)[index]),before_(worker_.make_state()),
            after_(worker_.make_state()){}
        Job(const Job&)=delete;
        Job& operator=(const Job&)=delete;
        void compute() noexcept {
            if(!staged_)return;
            staged_=false;
            try{
                worker_.process(input_.data(),before_,after_,samples_.data());
                complete_=true;
            }catch(...){complete_=false;}
        }
    };
    void stage(Job& job,const float* x) const {
        check(job.owner_==this && x,"Wrong worker job or input");
        const auto& state=banks_[job.index_][bank_];
        for(std::size_t j=0;j<state.size();++j)
            std::copy(state[j].begin(),state[j].end(),job.before_[j].begin());
        std::copy_n(x,256,job.input_.data());
        job.generation_=generation_;
        job.complete_=false;
        job.staged_=true;
    }
    // If the host has no result or accept returns false, run the same branch
    // locally. The live state only advances once, when all branches join.
    bool accept(Job& job,const float* x) noexcept {
        if(job.owner_!=this || !job.complete_ || generation_!=job.generation_
           || !x || std::memcmp(job.input_.data(),x,256*sizeof(float)))return false;
        job.complete_=false;
        banks_[job.index_][1-bank_].swap(job.after_);
        stems_[job.index_]=job.samples_;
        return true;
    }
    // Complete a branch without waiting. If the helper is still busy,
    // begin the same work locally. At fixed computation boundaries a
    // completed same-generation job can replace all local outputs at once.
    // ready() must return true only after reacquiring exclusive ownership.
    template<class Ready>
    void resolve(Job& job,const float* x,Ready ready){
        static_assert(std::is_nothrow_invocable_r_v<bool,Ready&>);
        check(job.owner_==this && x,"Wrong worker job or input");
        const int j=job.index_;
        auto& v=banks_[j];
        (*workers_)[j].process_until(x,v[bank_],v[1-bank_],stems_[j].data(),
            [&]() noexcept {return ready() && accept(job,x);});
    }
    // Optional parallel interface. Submit each index 0, 1, 2 exactly once
    // with the SAME immutable stereo block. Wait for all three completions
    // before join(). No branch of the next hop may start until join() returns.
    void branch(int j,const float* x){
        auto& v=banks_.at(j);
        (*workers_)[j].process(x,v[bank_],v[1-bank_],stems_[j].data());
    }
    void join(const float* x,float* y){
        buffers(x,y);
        Head::Triplet stems{},tails{},old{},current{},local{};
        for(int j=0;j<3;++j){
            const State& a=banks_[j][bank_];
            const State& b=banks_[j][1-bank_];
            const int depth=j==1?160:192;
            stems[j]=stems_[j].data();
            tails[j]=b[3].data();
            local[j]=b[1].data()+(j==1?1360:1920);
            old[j]=a[2].data()+depth;
            current[j]=b[2].data()+depth;
        }
        const float* wave=banks_[0][1-bank_][4].data();
        head_->process_inline(prior_.data(),x,stems,tails,wave,old,current,local,y);
        std::copy_n(x,256,prior_.data());
        bank_=1-bank_;
        ++generation_;
    }
    std::size_t matrix_bytes()const{return workers_->matrix_resident_bytes;}
    // Outside the callback. Lay out the state exactly as the 15 graph tensors.
    Vec snapshot() const {
        Vec result;
        result.reserve(30688);
        for(const auto& pair:banks_)for(const auto& v:pair[bank_])
            result.insert(result.end(),v.begin(),v.end());
        const auto& q=head_->state();
        result.insert(result.end(),q.begin(),q.end());
        check(result.size()==30688,"Different state size");
        return result;
    }
    // Single-thread interface. One planar stereo hop in, four planar stereo
    // hops out in drums, bass, vocals, other order. No device buffering.
    void process(const float* x,float* y){
        buffers(x,y);
        for(int j=0;j<3;++j)branch(j,x);
        join(x,y);
    }
};
} // namespace stemgenrt::fused
